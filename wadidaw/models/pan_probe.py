"""Stage 3 spatial controls and observable-state supervision for four stereo stems.

Supports both:
- `stereo_pan_width_v2` (default): Native per-control spatial request gate (`control_gate`,
  8 binary gates for 4 stems x 2 axes) suppressing neutral leakage and unrequested drift to
  exact 0.0 at inference while keeping smooth differentiable gradients during training.
- `stereo_pan_width_v1` (legacy): Backward-compatible loading of existing ungated checkpoints.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from wadidaw.data.features import HOP_LENGTH, N_FFT
from wadidaw.dsp_pan import (
    DEFAULT_AUTO_SPATIAL_GAMMA,
    N_SPATIAL_FEATS,
    apply_mid_side_width_torch,
    apply_stereo_pan_torch,
    compute_pan_target_torch,
    compute_spatial_state_torch,
    compute_stereo_spatial_features,
)
from wadidaw.models.encoder_probe import DEFAULT_TEXT_MODEL, _resolve_hf_source
from wadidaw.models.eq_probe import SpectralCNNEQEncoder

PROTOCOL_V1 = "stereo_pan_width_v1"
PROTOCOL = "stereo_pan_width_v2"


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
            spec = torch.stft(
                x, N_FFT, HOP_LENGTH, window=self.hann_win, pad_mode="constant", return_complex=True
            )
            left, right = spec.reshape(batch * stems, 2, *spec.shape[1:]).unbind(1)

            def mel(spectrum):
                return self.mel_basis.T @ spectrum

            l_power = mel(left.abs().square()).clamp_min(1e-12)
            r_power = mel(right.abs().square()).clamp_min(1e-12)
            icc = mel((left * right.conj()).real) / (l_power * r_power).sqrt()
            l_db, r_db = 10 * l_power.log10(), 10 * r_power.log10()
            planes = torch.stack(
                (
                    (l_db + 30) / 50,
                    (r_db + 30) / 50,
                    ((r_db - l_db) / 24).clamp(-1, 1),
                    icc.clamp(-1, 1),
                ),
                dim=1,
            )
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
        self.model = (
            AutoModel.from_pretrained(source)
            if pretrained
            else AutoModel.from_config(AutoConfig.from_pretrained(source))
        )
        self.project = nn.Sequential(
            nn.Linear(self.model.config.hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
        )
        self.pan_head = nn.Linear(256, 4)
        self.width_delta_head = nn.Linear(256, 4)
        self.use_gate = bool(config.get("use_gate", True))
        self.gate_threshold = float(config.get("gate_threshold", 0.5))
        self.control_gate = nn.Linear(256, 8) if self.use_gate else None
        freeze_layers = int(config.get("freeze_bert_layers", 0) or 0)
        if freeze_layers > 0:
            self._freeze_bottom_bert_layers(freeze_layers)

    def _freeze_bottom_bert_layers(self, n_layers: int) -> None:
        """Freeze embeddings and bottom transformer layers while keeping at least one top layer trainable."""
        encoder = getattr(self.model, "encoder", None)
        layers = getattr(encoder, "layer", None)
        if layers is None or len(layers) <= 1:
            return
        n_freeze = min(int(n_layers), len(layers) - 1)
        if n_freeze <= 0:
            return
        embeddings = getattr(self.model, "embeddings", None)
        if embeddings is not None:
            embeddings.requires_grad_(False)
        for layer in layers[:n_freeze]:
            layer.requires_grad_(False)

    def forward_with_gate(self, prompts, device):
        prompt_list = list(prompts)
        tokens = self.tokenizer(
            prompt_list, padding=True, truncation=True, max_length=96, return_tensors="pt"
        ).to(device)
        hidden = self.model(**tokens).last_hidden_state
        weights = tokens.attention_mask.unsqueeze(-1).to(hidden.dtype)
        text = self.project((hidden * weights).sum(1) / weights.sum(1).clamp_min(1))
        raw_intent = torch.stack((self.pan_head(text), self.width_delta_head(text)), -1).float().tanh()

        if self.control_gate is None:
            return raw_intent, raw_intent, None

        gate_logits = self.control_gate(text).view(-1, 4, 2).float()
        nonempty = torch.tensor([bool(p.strip()) for p in prompt_list], device=device).view(-1, 1, 1)
        if self.training:
            intent = raw_intent * gate_logits.sigmoid() * nonempty.float()
        else:
            opened = (gate_logits.sigmoid() >= self.gate_threshold) & nonempty
            intent = torch.where(opened, raw_intent, torch.zeros_like(raw_intent))
        return intent, raw_intent, gate_logits

    def forward(self, prompts, device):
        intent, _, _ = self.forward_with_gate(prompts, device)
        return intent


class PanProbeModel(nn.Module):
    def __init__(
        self,
        encoder="stereo_cnn",
        *,
        config=None,
        hf_assets_dir=None,
        load_pretrained_weights=True,
    ):
        super().__init__()
        if encoder not in ("stereo_cnn", "text_only"):
            raise ValueError(f"Unknown spatial encoder {encoder}")
        self.encoder_name = encoder
        self.config = {
            "text_model": DEFAULT_TEXT_MODEL,
            "dropout": 0.30,
            "freeze_bert_layers": 6,
            "use_gate": True,
            "gate_threshold": 0.5,
            **(config or {}),
        }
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

    @property
    def gate_threshold(self) -> float:
        return float(self.text.gate_threshold)

    def set_gate_threshold(self, threshold: float) -> None:
        val = float(threshold)
        self.text.gate_threshold = val
        self.config["gate_threshold"] = val

    def set_reference_stats(self, mean, std):
        for i, key in enumerate(("pan", "width")):
            getattr(self, f"ref_{key}_mean").copy_(mean[:, i])
            getattr(self, f"ref_{key}_std").copy_(std[:, i])

    def load_audio_branch_from(self, checkpoint_path: Path | str) -> None:
        """Warm-start the stereo audio branch & reference buffers from a trained checkpoint."""
        if self.encoder is None:
            return
        payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        src_sd = payload["state_dict"]
        own_sd = self.state_dict()
        audio_prefixes = ("encoder.", "spatial_mlp.", "stem_embedding.", "state_head.", "ref_pan_", "ref_width_")
        matched = {k: v for k, v in src_sd.items() if k.startswith(audio_prefixes) and k in own_sd}
        if not matched:
            raise ValueError(f"No matching audio branch weights found in {checkpoint_path}")
        own_sd.update(matched)
        self.load_state_dict(own_sd, strict=True)

    def predict_stereo_state(self, waveform):
        if self.encoder is None:
            return self.reference.expand(waveform.shape[0], -1, -1)
        feats = self.spatial_mlp(compute_stereo_spatial_features(waveform))
        tokens = self.encoder(waveform).mean(2)
        stems = self.stem_embedding.weight.expand(waveform.shape[0], -1, -1)
        raw = self.state_head(torch.cat((tokens, feats, stems), -1)).float()
        return torch.stack((raw[..., 0].tanh(), raw[..., 1].sigmoid()), -1)

    def forward(self, waveform, prompts, active_mask, gamma=DEFAULT_AUTO_SPATIAL_GAMMA):
        intent, raw_intent, gate_logits = self.text.forward_with_gate(prompts, active_mask.device)
        state = self.reference.expand_as(intent) if self.encoder is None else self.predict_stereo_state(waveform)
        controls = compute_pan_target_torch(intent, state, self.reference, active_mask, gamma)
        out = {
            "intent": intent,
            "raw_intent": raw_intent,
            "gate_logits": gate_logits,
            "state": state,
            "controls": controls,
            "pans_pred": controls[..., 0],
            "widths_pred": controls[..., 1],
        }
        return out

    def build_param_groups(self):
        pretrained = {id(p) for p in self.text.model.parameters()}
        text_all = {id(p) for p in self.text.parameters()}
        bert_params = [p for p in self.text.model.parameters() if p.requires_grad]
        text_head_params = [p for p in self.text.parameters() if p.requires_grad and id(p) not in pretrained]
        audio_params = [p for p in self.parameters() if p.requires_grad and id(p) not in text_all]
        groups = []
        if bert_params:
            groups.append({"params": bert_params, "lr": 2.5e-5, "weight_decay": 0.03})
        if text_head_params:
            groups.append({"params": text_head_params, "lr": 6e-4, "weight_decay": 0.01})
        if audio_params:
            groups.append({"params": audio_params, "lr": 1e-3, "weight_decay": 1e-3})
        return groups

    def payload(self):
        task = PROTOCOL if self.text.use_gate else PROTOCOL_V1
        return {
            "task": task,
            "encoder": self.encoder_name,
            "config": dict(self.config),
            "state_dict": self.state_dict(),
        }


def render_controls(audio, controls):
    return apply_stereo_pan_torch(apply_mid_side_width_torch(audio, controls[..., 1]), controls[..., 0])


def compute_pan_loss(pred, audio, intent, mask, ref_mean, neutral, gamma=DEFAULT_AUTO_SPATIAL_GAMMA):
    state = compute_spatial_state_torch(audio)
    target = compute_pan_target_torch(intent, state, ref_mean, mask, gamma)
    weight = mask.float() * (1.0 + 0.5 * neutral.float().unsqueeze(-1))

    def huber(a, b):
        loss = F.smooth_l1_loss(a, b, reduction="none", beta=0.1).mean(-1)
        return (loss * weight).sum() / weight.sum().clamp_min(1)

    rendered = render_controls(audio, pred["controls"])
    with torch.no_grad():
        reference_audio = render_controls(audio, target)
    relative_error = (rendered - reference_audio).square().mean((-1, -2)) / audio.square().mean((-1, -2)).clamp_min(
        1e-10
    )

    total = (
        huber(pred["controls"], target)
        + huber(pred["intent"], intent)
        + 0.5 * huber(pred["state"], state) * int(pred["state"].requires_grad)
        + 0.15 * (relative_error * weight).sum() / weight.sum().clamp_min(1)
    )

    gate_logits = pred.get("gate_logits")
    raw_intent = pred.get("raw_intent")
    if gate_logits is not None and raw_intent is not None:
        m3 = mask.float().unsqueeze(-1)  # (B, 4, 1)
        requested = (intent.abs() > 1e-4).float()  # (B, 4, 2)
        # Label smoothing prevents extreme logit saturation on unseen phrasings.
        eps = 0.05
        smooth_requested = requested * (1.0 - 2.0 * eps) + eps
        # Balance sparse positive axes (~19%) against negative/neutral axes without shifting 0.05/0.95 optima.
        axis_w = torch.where(requested > 0.5, 2.0, 1.0 + 0.25 * neutral.float().view(-1, 1, 1))
        gate_w = m3 * axis_w  # (B, 4, 2)
        bce = F.binary_cross_entropy_with_logits(gate_logits, smooth_requested, reduction="none")
        loss_gate = (bce * gate_w).sum() / gate_w.sum().clamp_min(1.0)

        req_mask = m3 * requested
        if req_mask.sum() > 0:
            raw_err = F.smooth_l1_loss(raw_intent, intent, reduction="none", beta=0.1)
            loss_raw = (raw_err * req_mask).sum() / req_mask.sum().clamp_min(1.0)
        else:
            loss_raw = gate_logits.new_zeros(())

        total = total + 0.6 * loss_gate + 0.75 * loss_raw

    return total


def export_pan_hf_assets(model, directory):
    dest = Path(directory) / "indobert"
    dest.mkdir(parents=True, exist_ok=True)
    model.text.model.config.save_pretrained(dest)
    model.text.tokenizer.save_pretrained(dest)
    return dest.parent


def is_pan_probe_payload(payload):
    return payload.get("task") in (PROTOCOL_V1, PROTOCOL) and {"encoder", "config", "state_dict"} <= payload.keys()


def load_pan_probe_checkpoint(checkpoint, device="cpu", *, hf_assets_dir=None):
    path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not is_pan_probe_payload(payload):
        raise ValueError("Invalid Stage 3 spatial checkpoint")
    assets = Path(hf_assets_dir) if hf_assets_dir else path.parent / "hf_assets"
    if not (assets / "indobert/config.json").is_file():
        raise FileNotFoundError(f"Missing offline assets in {assets}")
    cfg = dict(payload["config"])
    # Preserve exact v1 (ungated) compatibility when loading older checkpoints.
    if payload.get("task") == PROTOCOL_V1:
        cfg.setdefault("use_gate", False)
    else:
        cfg.setdefault("use_gate", True)
    model = PanProbeModel(
        payload["encoder"],
        config=cfg,
        hf_assets_dir=assets,
        load_pretrained_weights=False,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload
