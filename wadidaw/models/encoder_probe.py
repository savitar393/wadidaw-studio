"""Production EncoderProbeModel architecture extracted from the unified experiment notebook.

Implements the winning M3 Structured Two-Branch multimodal architecture:
    L_pred = AudioBranch(waveform_16k, level_features)
    r_pred = TrainableIndoBertTextBranch(prompt)   (mean-centered over active stems)
    g_pred = (L_ref + r_pred - L_pred) * active_mask

Maintains exact `state_dict` key parity with checkpoints produced by
`notebooks/1_audio_encoder_experiment_unified.ipynb` (e.g. `bimodal_final_ast_seed42.pt`)
and supports fast/offline checkpoint instantiation via `load_pretrained_weights=False`.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from wadidaw.data.features import ACTIVE_THRESHOLD_DB, GAIN_MAX_DB, GAIN_MIN_DB

N_LEVEL_FEATS: int = 7
DEFAULT_AST_MODEL: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_MERT_MODEL: str = "m-a-p/MERT-v1-95M"
DEFAULT_TEXT_MODEL: str = "indobenchmark/indobert-base-p1"
BEATS_URL: str = "https://huggingface.co/lpepino/beats_ckpts/resolve/main/BEATs_iter3_plus_AS2M.pt"

# Default architecture config matching `BEATs_iter3_plus_AS2M.pt` for offline fallback
# when loading older checkpoints that lack `beats_cfg` or `hf_assets/beats/config.json`.
DEFAULT_BEATS_CFG: dict[str, Any] = {
    "input_patch_size": 16,
    "embed_dim": 512,
    "conv_bias": False,
    "encoder_layers": 12,
    "encoder_embed_dim": 768,
    "encoder_ffn_embed_dim": 3072,
    "encoder_attention_heads": 12,
    "activation_fn": "gelu",
    "layer_wise_gradient_decay_ratio": 0.6,
    "layer_norm_first": False,
    "deep_norm": True,
    "dropout": 0.0,
    "attention_dropout": 0.0,
    "activation_dropout": 0.0,
    "encoder_layerdrop": 0.05,
    "dropout_input": 0.0,
    "conv_pos": 128,
    "conv_pos_groups": 16,
    "relative_position_embedding": True,
    "num_buckets": 320,
    "max_distance": 800,
    "gru_rel_pos": True,
    "finetuned_model": False,
    "predictor_dropout": 0.0,
    "predictor_class": 527,
}

AUX_LAMBDA: dict[str, tuple[float, float]] = {
    "bimodal": (0.1, 0.1),
    "audio_only": (0.1, 0.0),
    "text_only": (0.0, 0.1),
}

DEFAULT_PROBE_CONFIG: dict[str, Any] = {
    "d_model": 128,
    "text_model": DEFAULT_TEXT_MODEL,
    "text_hidden": 256,
    "dropout_audio": 0.1,
    "dropout_text": 0.15,
    "lr_audio": 1e-4,
    "lr_scratch": 2e-3,
    "wd_audio": 1e-4,
    "lr_text": 5e-5,
    "wd_text": 1e-2,
    "lr_head": 1e-3,
    "wd_head": 1e-4,
}


def compute_level_features(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    active_threshold_db: float = ACTIVE_THRESHOLD_DB,
) -> torch.Tensor:
    """Compute 7 FP32 explicit acoustic level features per stem from 16 kHz mono waveforms.

    Returns tensor shaped `(*waveform.shape[:-1], 7)` scaled by `1 / 30.0`:
    `[rms_db, low_band_db, mid_band_db, high_band_db, peak_db, crest_db, active_flag]`.
    """
    with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
        x = waveform.float()
        rms_db = 20.0 * torch.log10(x.pow(2).mean(dim=-1).clamp_min(1e-12).sqrt())
        peak_db = 20.0 * torch.log10(x.abs().amax(dim=-1).clamp_min(1e-12))
        spec = torch.fft.rfft(x, dim=-1)
        power = spec.real.pow(2) + spec.imag.pow(2)
        freqs = torch.fft.rfftfreq(x.shape[-1], d=1.0 / sample_rate).to(x.device)
        band_db = []
        for lo, hi in ((0, 250), (250, 2000), (2000, sample_rate // 2)):
            sel = (freqs >= lo) & (freqs < hi)
            band_db.append(10.0 * torch.log10(power[..., sel].mean(dim=-1).clamp_min(1e-12)))
        bands = torch.stack(band_db, dim=-1)
        crest = peak_db - rms_db
        active = (rms_db > active_threshold_db).to(rms_db.dtype)
        stacked = torch.stack(
            [rms_db, bands[..., 0], bands[..., 1], bands[..., 2], peak_db, crest, active * 30.0],
            dim=-1,
        )
        return stacked / 30.0


def set_encoder_dropout(encoder: nn.Module | None, p: float) -> None:
    """Update dropout probability on all `nn.Dropout` submodules of `encoder`."""
    if encoder is None:
        return
    prob = float(p)
    for mod in encoder.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = prob


def _resolve_hf_source(model_name: str, hf_assets_dir: Path | None, subdir: str) -> str:
    if hf_assets_dir is not None:
        local = Path(hf_assets_dir) / subdir
        if local.is_dir():
            return str(local)
    return model_name


class TrainableIndoBertTextBranch(nn.Module):
    """End-to-end fine-tunable IndoBERT text encoder with MLP balance projection head."""

    is_pretrained = True

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        max_length: int = 64,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        source = _resolve_hf_source(model_name, hf_assets_dir, "indobert")
        is_local = Path(source).is_dir()
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=is_local)
        if load_pretrained_weights:
            self.model = AutoModel.from_pretrained(source, local_files_only=is_local)
        else:
            cfg = AutoConfig.from_pretrained(source, local_files_only=is_local)
            self.model = AutoModel.from_config(cfg)
        self.max_length = max_length
        embed_dim = int(self.model.config.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, prompts: Sequence[str], device: torch.device) -> torch.Tensor:
        encoded = self.tokenizer(
            list(prompts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        hidden = self.model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return 6.0 * torch.tanh(self.head(pooled) / 6.0)


class ScratchWaveformEncoder(nn.Module):
    """Lightweight 1D CNN waveform encoder trained from scratch."""

    input_key = "waveform"
    is_pretrained = False

    def __init__(self, embed_dim: int = 128, n_tokens: int = 25) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_tokens = n_tokens
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=4, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(0.0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        bsz, n_stems, n_samples = waveform.shape
        x = waveform.reshape(bsz * n_stems, 1, n_samples)
        h = F.adaptive_avg_pool1d(self.conv(x), self.n_tokens).transpose(1, 2)
        h = self.dropout(self.proj(h))
        return h.reshape(bsz, n_stems, self.n_tokens, self.embed_dim)


class _HFWaveformEncoder(nn.Module):
    input_key = "waveform"
    is_pretrained = True
    sample_rate = 16000

    def _encode_waveform(self, waveforms: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        bsz, n_stems, _ = waveform.shape
        flat = waveform.reshape(bsz * n_stems, waveform.shape[-1])
        hidden = self._encode_waveform(flat)
        return hidden.reshape(bsz, n_stems, hidden.shape[-2], hidden.shape[-1])


class ASTEncoder(_HFWaveformEncoder):
    """Audio Spectrogram Transformer (MIT/ast-finetuned-audioset-10-10-0.4593)."""

    def __init__(
        self,
        model_name: str = DEFAULT_AST_MODEL,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import ASTConfig, ASTFeatureExtractor, ASTModel

        source = _resolve_hf_source(model_name, hf_assets_dir, "ast")
        is_local = Path(source).is_dir()
        self.model_name = model_name
        self.extractor = ASTFeatureExtractor.from_pretrained(source, local_files_only=is_local)
        if load_pretrained_weights:
            self.model = ASTModel.from_pretrained(source, local_files_only=is_local)
        else:
            cfg = ASTConfig.from_pretrained(source, local_files_only=is_local)
            self.model = ASTModel(cfg)
        self.embed_dim = int(self.model.config.hidden_size)

    def _encode_waveform(self, waveforms: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(
            list(waveforms.detach().cpu().numpy()),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        return self.model(feats["input_values"].to(waveforms.device)).last_hidden_state


class MERTEncoder(_HFWaveformEncoder):
    """MERT-v1-95M music representation encoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_MERT_MODEL,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

        source = _resolve_hf_source(model_name, hf_assets_dir, "mert")
        is_local = Path(source).is_dir()
        self.model_name = model_name
        cfg = AutoConfig.from_pretrained(source, trust_remote_code=True, local_files_only=is_local)
        if not hasattr(cfg, "conv_pos_batch_norm"):
            cfg.conv_pos_batch_norm = False
        if load_pretrained_weights:
            self.model = AutoModel.from_pretrained(
                source, config=cfg, trust_remote_code=True, local_files_only=is_local
            )
        else:
            self.model = AutoModel.from_config(cfg, trust_remote_code=True)
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            source, trust_remote_code=True, local_files_only=is_local
        )
        self.embed_dim = int(self.model.config.hidden_size)

    def _encode_waveform(self, waveforms: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(
            list(waveforms.detach().cpu().numpy()),
            sampling_rate=self.extractor.sampling_rate,
            return_tensors="pt",
        )
        return self.model(feats["input_values"].to(waveforms.device)).last_hidden_state


def download_beats_checkpoint(path: Path | None = None) -> Path:
    path = Path(path) if path else Path.home() / "beats_data" / "BEATs_iter3_plus_AS2M.pt"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".pt.tmp.{os.getpid()}")
    from urllib.request import urlretrieve

    urlretrieve(BEATS_URL, tmp)
    os.replace(tmp, path)
    return path


def ensure_beats(repo_dir: Path | None = None) -> Path:
    """Return the vendored `wadidaw.models.beats` package path (no runtime git clone)."""
    del repo_dir
    import torchaudio  # noqa: F401

    return Path(__file__).resolve().parent / "beats"


class BEATsEncoder(_HFWaveformEncoder):
    """BEATs iter3+ audio encoder with FP32-locked preprocessing and offline checkpoint loading."""

    def __init__(
        self,
        repo_dir: Path | None = None,
        checkpoint: str | None = None,
        *,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
        beats_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        del repo_dir
        from wadidaw.models.beats import BEATs, BEATsConfig

        if load_pretrained_weights:
            ckpt = download_beats_checkpoint(Path(checkpoint) if checkpoint else None)
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            cfg_dict = dict(payload["cfg"])
            cfg = BEATsConfig(cfg_dict)
            self.model = BEATs(cfg)
            self.model.load_state_dict(payload["model"])
        else:
            cfg_dict = None
            if beats_cfg is not None:
                cfg_dict = dict(beats_cfg)
            elif hf_assets_dir is not None:
                local_cfg = Path(hf_assets_dir) / "beats" / "config.json"
                if local_cfg.is_file():
                    cfg_dict = json.loads(local_cfg.read_text(encoding="utf-8"))
            if cfg_dict is None:
                cfg_dict = dict(DEFAULT_BEATS_CFG)
            cfg = BEATsConfig(cfg_dict)
            self.model = BEATs(cfg)

        self.beats_cfg: dict[str, Any] = dict(cfg_dict)
        self.embed_dim = int(cfg.encoder_embed_dim)

        _orig_preprocess = self.model.preprocess

        def _fp32_preprocess(
            source: torch.Tensor, fbank_mean: float = 15.41663, fbank_std: float = 6.55582
        ) -> torch.Tensor:
            with torch.amp.autocast(device_type=source.device.type, enabled=False):
                return _orig_preprocess(source.float(), fbank_mean=fbank_mean, fbank_std=fbank_std)

        self.model.preprocess = _fp32_preprocess

    def _encode_waveform(self, waveforms: torch.Tensor) -> torch.Tensor:
        out = self.model.extract_features(waveforms)
        return out[0] if isinstance(out, tuple) else out


def build_encoder(
    name: str,
    repo_dir: Path | None = None,
    *,
    load_pretrained_weights: bool = True,
    hf_assets_dir: Path | None = None,
    beats_cfg: Mapping[str, Any] | None = None,
) -> nn.Module:
    if name == "cnn_scratch":
        return ScratchWaveformEncoder()
    if name == "ast":
        return ASTEncoder(
            load_pretrained_weights=load_pretrained_weights,
            hf_assets_dir=hf_assets_dir,
        )
    if name == "mert":
        return MERTEncoder(
            load_pretrained_weights=load_pretrained_weights,
            hf_assets_dir=hf_assets_dir,
        )
    if name == "beats":
        return BEATsEncoder(
            repo_dir=repo_dir,
            load_pretrained_weights=load_pretrained_weights,
            hf_assets_dir=hf_assets_dir,
            beats_cfg=beats_cfg,
        )
    raise ValueError(f"Unknown audio encoder: {name!r}")


class EncoderProbeModel(nn.Module):
    """M3 Structured Two-Branch (`g = L_ref + r - L`) supporting inference-time modality removal."""

    audio_input_key = "waveform"

    def __init__(
        self,
        encoder_name: str,
        mode: str,
        config: Mapping[str, Any],
        repo_dir: Path | None = None,
        *,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
        text_branch_override: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("bimodal", "audio_only", "text_only"):
            raise ValueError(f"Invalid mode: {mode!r}")
        self.mode = mode
        self.train_mode = mode
        self.encoder_name = "none" if mode == "text_only" else encoder_name
        merged_cfg = {**DEFAULT_PROBE_CONFIG, **dict(config)}
        self.config = merged_cfg
        d = int(merged_cfg["d_model"])

        if mode != "text_only":
            self.encoder = build_encoder(
                encoder_name,
                repo_dir=repo_dir,
                load_pretrained_weights=load_pretrained_weights,
                hf_assets_dir=hf_assets_dir,
                beats_cfg=merged_cfg.get("beats_cfg"),
            )
            if isinstance(self.encoder, BEATsEncoder):
                self.config["beats_cfg"] = dict(self.encoder.beats_cfg)
            self.enc_proj = nn.Linear(self.encoder.embed_dim, d)
            self.stem_embedding = nn.Parameter(torch.zeros(1, 4, 1, d))
            self.level_mlp = nn.Sequential(nn.Linear(N_LEVEL_FEATS, d), nn.GELU(), nn.Linear(d, d))
            self.stem_norm = nn.LayerNorm(d)
            self.loudness_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        else:
            self.encoder = None
            self.enc_proj = None
            self.stem_embedding = None
            self.level_mlp = None
            self.stem_norm = None
            self.loudness_head = None

        if mode != "audio_only":
            if text_branch_override is not None:
                self.text_branch = text_branch_override
            else:
                self.text_branch = TrainableIndoBertTextBranch(
                    model_name=str(merged_cfg["text_model"]),
                    hidden_dim=int(merged_cfg["text_hidden"]),
                    dropout=float(merged_cfg["dropout_text"]),
                    load_pretrained_weights=load_pretrained_weights,
                    hf_assets_dir=hf_assets_dir,
                )
        else:
            self.text_branch = None

    def forward(
        self,
        audio_input: torch.Tensor,
        prompts: Sequence[str],
        active_mask: torch.Tensor | None = None,
        clamp_output: bool = False,
    ) -> dict[str, torch.Tensor]:
        device = audio_input.device
        bsz = audio_input.shape[0]
        if active_mask is not None:
            mask = active_mask.to(device=device, dtype=torch.float32)
        else:
            mask = torch.ones((bsz, 4), device=device)
        count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)

        l_pred = torch.zeros((bsz, 4), device=device)
        if self.mode != "text_only" and self.encoder is not None:
            level = compute_level_features(audio_input)
            tokens = self.encoder(audio_input)
            h = self.enc_proj(tokens) + self.stem_embedding + self.level_mlp(level).unsqueeze(2)
            l_pred = self.loudness_head(self.stem_norm(h.mean(dim=2))).squeeze(-1)
        l_ref = (l_pred * mask).sum(dim=1, keepdim=True) / count

        r_pred = torch.zeros((bsz, 4), device=device)
        if self.mode != "audio_only" and self.text_branch is not None:
            raw_r = self.text_branch(prompts, device)
            r_pred = (raw_r - (raw_r * mask).sum(dim=1, keepdim=True) / count) * mask

        g_pred = (l_ref + r_pred - l_pred) * mask
        if clamp_output or not self.training:
            g_pred = g_pred.clamp(GAIN_MIN_DB, GAIN_MAX_DB)
        return {
            "gains_pred": g_pred.float(),
            "loudness_pred": l_pred.float(),
            "balance_pred": r_pred.float(),
            "l_ref_pred": l_ref.squeeze(-1).float(),
        }

    def build_param_groups(self, config: Mapping[str, Any]) -> list[dict[str, Any]]:
        cfg = {**DEFAULT_PROBE_CONFIG, **dict(config)}
        groups: list[dict[str, Any]] = []
        head_params: list[nn.Parameter] = []

        if self.encoder is not None:
            enc_lr = float(cfg["lr_audio"] if getattr(self.encoder, "is_pretrained", False) else cfg["lr_scratch"])
            groups.append(
                {
                    "params": list(self.encoder.parameters()),
                    "lr": enc_lr,
                    "weight_decay": float(cfg["wd_audio"]),
                }
            )
            for mod in (self.enc_proj, self.level_mlp, self.stem_norm, self.loudness_head):
                head_params.extend(mod.parameters())
            head_params.append(self.stem_embedding)

        if self.text_branch is not None:
            if hasattr(self.text_branch, "model"):
                groups.append(
                    {
                        "params": list(self.text_branch.model.parameters()),
                        "lr": float(cfg["lr_text"]),
                        "weight_decay": float(cfg["wd_text"]),
                    }
                )
            if hasattr(self.text_branch, "head"):
                head_params.extend(self.text_branch.head.parameters())

        if head_params:
            groups.append(
                {
                    "params": head_params,
                    "lr": float(cfg["lr_head"]),
                    "weight_decay": float(cfg["wd_head"]),
                }
            )
        return groups


def _export_remote_code_files(enc_dir: Path, objects: Sequence[Any]) -> None:
    """Copy custom HF remote-code `.py` files and strip repo prefixes from `auto_map`."""
    copied_names: set[str] = set()
    for obj in objects:
        try:
            src = Path(inspect.getfile(type(obj)))
        except (TypeError, OSError):
            continue
        if src.is_file() and src.suffix == ".py" and src.name not in copied_names:
            dst = enc_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied_names.add(src.name)

    cfg_path = enc_dir / "config.json"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        auto_map = cfg_data.get("auto_map")
        if isinstance(auto_map, dict):
            normalized = {}
            changed = False
            for k, v in auto_map.items():
                if isinstance(v, str) and "--" in v:
                    normalized[k] = v.split("--", 1)[1]
                    changed = True
                else:
                    normalized[k] = v
            if changed:
                cfg_data["auto_map"] = normalized
                cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_hf_assets(model: EncoderProbeModel, target_dir: Path | str) -> Path:
    """Save lightweight config, remote modeling code, feature extractor, and tokenizer files for offline loading."""
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    if model.encoder is not None and isinstance(model.encoder, (ASTEncoder, MERTEncoder)):
        sub = "ast" if isinstance(model.encoder, ASTEncoder) else "mert"
        enc_dir = out / sub
        enc_dir.mkdir(parents=True, exist_ok=True)
        model.encoder.model.config.save_pretrained(enc_dir)
        model.encoder.extractor.save_pretrained(enc_dir)
        if isinstance(model.encoder, MERTEncoder):
            _export_remote_code_files(enc_dir, (model.encoder.model.config, model.encoder.model))
    elif model.encoder is not None and isinstance(model.encoder, BEATsEncoder):
        beats_dir = out / "beats"
        beats_dir.mkdir(parents=True, exist_ok=True)
        (beats_dir / "config.json").write_text(
            json.dumps(model.encoder.beats_cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if model.text_branch is not None and isinstance(model.text_branch, TrainableIndoBertTextBranch):
        txt_dir = out / "indobert"
        txt_dir.mkdir(parents=True, exist_ok=True)
        model.text_branch.model.config.save_pretrained(txt_dir)
        model.text_branch.tokenizer.save_pretrained(txt_dir)
    return out


def is_encoder_probe_payload(payload: Mapping[str, Any]) -> bool:
    """Return True when a loaded `.pt` payload belongs to `EncoderProbeModel`."""
    return "state_dict" in payload and "encoder" in payload and "config" in payload


def load_encoder_probe_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    hf_assets_dir: Path | None = None,
) -> tuple[EncoderProbeModel, dict[str, Any]]:
    """Instantiate `EncoderProbeModel` from a saved checkpoint without re-downloading pretrained weights."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not is_encoder_probe_payload(payload):
        raise ValueError(f"Checkpoint {path} is not in EncoderProbeModel format.")

    resolved_assets = hf_assets_dir
    if resolved_assets is None:
        sibling = path.parent / "hf_assets"
        if sibling.is_dir():
            resolved_assets = sibling

    encoder_name = str(payload["encoder"])
    mode = str(payload.get("mode", "bimodal"))
    config = dict(payload["config"])

    model = EncoderProbeModel(
        encoder_name=encoder_name,
        mode=mode,
        config=config,
        load_pretrained_weights=False,
        hf_assets_dir=resolved_assets,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload
