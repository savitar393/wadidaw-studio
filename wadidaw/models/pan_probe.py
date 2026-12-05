"""Stage 3A spatial controls and observable-state supervision for four stereo stems."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from wadidaw.data.features import HOP_LENGTH, N_FFT
from wadidaw.dsp_pan import (DEFAULT_AUTO_SPATIAL_GAMMA, N_SPATIAL_FEATS, apply_mid_side_width_torch,
                             apply_stereo_pan_torch, compute_pan_target_torch, compute_spatial_state_torch,
                             compute_stereo_spatial_features)
from wadidaw.models.encoder_probe import DEFAULT_TEXT_MODEL, _resolve_hf_source
from wadidaw.models.eq_probe import SpectralCNNEQEncoder

PROTOCOL = "stereo_pan_width_v1"


class StereoCNNSpatialEncoder(SpectralCNNEQEncoder):
    """Reuse the EQ CNN trunk and token projection with a four-plane stereo frontend."""
    def __init__(self):
        super().__init__(embed_dim=256)
        self.conv[0] = nn.Conv2d(4, 32, 3, padding=1, bias=False)

    def forward(self, waveform):
        batch, stems, channels, frames = waveform.shape
        if channels != 2:
            raise ValueError("Stereo encoder expects two original channels")
        with torch.autocast(waveform.device.type, enabled=False):
            x = waveform.float().reshape(-1, frames)
            spec = torch.stft(x, N_FFT, HOP_LENGTH, window=self.hann_win, pad_mode="constant",
                              return_complex=True)
            left, right = spec.reshape(batch * stems, 2, *spec.shape[1:]).unbind(1)
            def mel(spectrum):
                return self.mel_basis.T @ spectrum
            l_power = mel(left.abs().square()).clamp_min(1e-12)
            r_power = mel(right.abs().square()).clamp_min(1e-12)
            icc = mel((left * right.conj()).real) / (l_power * r_power).sqrt()
            l_db, r_db = 10 * l_power.log10(), 10 * r_power.log10()
            planes = torch.stack(((l_db + 30) / 50, (r_db + 30) / 50,
                                  ((r_db - l_db) / 24).clamp(-1, 1), icc.clamp(-1, 1)), dim=1)
            if planes.shape[-1] < 32:
                planes = F.pad(planes, (0, 32 - planes.shape[-1]))
        feat = self.freq_time_pool(self.conv(planes))
        tokens = feat.permute(0, 3, 1, 2).reshape(batch, stems, 8, -1)
        return self.dropout(self.proj(tokens))


class TrainableIndoBertSpatialTextBranch(nn.Module):
    def __init__(self, config, hf_assets_dir, pretrained):
        super().__init__()
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        source = _resolve_hf_source(config["text_model"], hf_assets_dir, "indobert")
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModel.from_pretrained(source) if pretrained else AutoModel.from_config(
            AutoConfig.from_pretrained(source))
        self.project = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256), nn.LayerNorm(256),
                                     nn.GELU(), nn.Dropout(config["dropout"]))
        self.pan_head = nn.Linear(256, 4)
        self.width_delta_head = nn.Linear(256, 4)

    def forward(self, prompts, device):
        tokens = self.tokenizer(list(prompts), padding=True, truncation=True, max_length=96,
                                return_tensors="pt").to(device)
        hidden = self.model(**tokens).last_hidden_state
        weights = tokens.attention_mask.unsqueeze(-1).to(hidden.dtype)
        text = self.project((hidden * weights).sum(1) / weights.sum(1).clamp_min(1))
        return torch.stack((self.pan_head(text), self.width_delta_head(text)), -1).float().tanh()


class PanProbeModel(nn.Module):
    def __init__(self, encoder="stereo_cnn", *, config=None, hf_assets_dir=None, load_pretrained_weights=True):
        super().__init__()
        if encoder not in ("stereo_cnn", "text_only"):
            raise ValueError(f"Unknown spatial encoder {encoder}")
        self.encoder_name = encoder
        self.config = {"text_model": DEFAULT_TEXT_MODEL, "dropout": .15, **(config or {})}
        self.text = TrainableIndoBertSpatialTextBranch(self.config, hf_assets_dir, load_pretrained_weights)
        self.encoder = StereoCNNSpatialEncoder() if encoder == "stereo_cnn" else None
        if self.encoder is not None:
            self.spatial_mlp = nn.Sequential(nn.Linear(N_SPATIAL_FEATS, 48), nn.GELU())
            self.stem_embedding = nn.Embedding(4, 16)
            self.state_head = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, 2))
        for quantity in ("pan", "width"):
            self.register_buffer(f"ref_{quantity}_mean", torch.zeros(4))
            self.register_buffer(f"ref_{quantity}_std", torch.ones(4))

    @property
    def reference(self):
        return torch.stack((self.ref_pan_mean, self.ref_width_mean), -1)

    def set_reference_stats(self, mean, std):
        for i, key in enumerate(("pan", "width")):
            getattr(self, f"ref_{key}_mean").copy_(mean[:, i])
            getattr(self, f"ref_{key}_std").copy_(std[:, i])

    def predict_stereo_state(self, waveform):
        if self.encoder is None:
            return self.reference.expand(waveform.shape[0], -1, -1)
        feats = self.spatial_mlp(compute_stereo_spatial_features(waveform))
        tokens = self.encoder(waveform).mean(2)
        stems = self.stem_embedding.weight.expand(waveform.shape[0], -1, -1)
        raw = self.state_head(torch.cat((tokens, feats, stems), -1)).float()
        return torch.stack((raw[..., 0].tanh(), raw[..., 1].sigmoid()), -1)

    def forward(self, waveform, prompts, active_mask, gamma=DEFAULT_AUTO_SPATIAL_GAMMA):
        intent = self.text(prompts, active_mask.device)
        state = self.reference.expand_as(intent) if self.encoder is None else self.predict_stereo_state(waveform)
        controls = compute_pan_target_torch(intent, state, self.reference, active_mask, gamma)
        return {"intent": intent, "state": state, "controls": controls,
                "pans_pred": controls[..., 0], "widths_pred": controls[..., 1]}

    def build_param_groups(self):
        pretrained = {id(p) for p in self.text.model.parameters()}
        return [{"params": list(self.text.model.parameters()), "lr": 4e-5, "weight_decay": .01},
                {"params": [p for p in self.parameters() if id(p) not in pretrained],
                 "lr": .001, "weight_decay": .001}]

    def payload(self):
        return {"task": PROTOCOL, "encoder": self.encoder_name, "config": self.config,
                "state_dict": self.state_dict()}


def render_controls(audio, controls):
    return apply_stereo_pan_torch(apply_mid_side_width_torch(audio, controls[..., 1]), controls[..., 0])


def compute_pan_loss(pred, audio, intent, mask, ref_mean, neutral, gamma=DEFAULT_AUTO_SPATIAL_GAMMA):
    state = compute_spatial_state_torch(audio)
    target = compute_pan_target_torch(intent, state, ref_mean, mask, gamma)
    weight = mask.float() * (1 + .5 * neutral.float().unsqueeze(-1))
    def huber(a, b):
        loss = F.smooth_l1_loss(a, b, reduction="none", beta=.1).mean(-1)
        return (loss * weight).sum() / weight.sum().clamp_min(1)
    rendered = render_controls(audio, pred["controls"])
    with torch.no_grad():
        reference_audio = render_controls(audio, target)
    relative_error = (rendered - reference_audio).square().mean((-1, -2)) / audio.square().mean(
        (-1, -2)).clamp_min(1e-10)
    return (huber(pred["controls"], target) + huber(pred["intent"], intent)
            + .5 * huber(pred["state"], state) * int(pred["state"].requires_grad)
            + .15 * (relative_error * weight).sum() / weight.sum().clamp_min(1))


def export_pan_hf_assets(model, directory):
    dest = Path(directory) / "indobert"
    dest.mkdir(parents=True, exist_ok=True)
    model.text.model.config.save_pretrained(dest)
    model.text.tokenizer.save_pretrained(dest)
    return dest.parent


def is_pan_probe_payload(payload):
    return payload.get("task") == PROTOCOL and {"encoder", "config", "state_dict"} <= payload.keys()


def load_pan_probe_checkpoint(checkpoint, device="cpu", *, hf_assets_dir=None):
    path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not is_pan_probe_payload(payload):
        raise ValueError("Invalid Stage 3 spatial checkpoint")
    assets = Path(hf_assets_dir) if hf_assets_dir else path.parent / "hf_assets"
    if not (assets / "indobert/config.json").is_file():
        raise FileNotFoundError(f"Missing offline assets in {assets}")
    model = PanProbeModel(payload["encoder"], config=payload["config"], hf_assets_dir=assets,
                          load_pretrained_weights=False)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload
