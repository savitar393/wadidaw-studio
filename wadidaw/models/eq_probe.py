"""Pluggable Two-Branch 3-Band EQ model (`EQProbeModel` v2) for WadiDAW Studio Stage 2.

Implements the well-posed structured two-branch 3-band EQ architecture combining
Reference Spectral Balance (Solution 1) and Differentiable Spectral Guardrail (Solution 2):
    band_profile_pred = AudioEQBranch(waveform_16k, spectral_eq_features)  (observable 3-band profile)
    tau_pred          = TrainableIndoBertEQTextBranch(prompt)              (zero-mean prompt intent)
    eq_raw            = (tau_pred + gamma * (ref_mean - band_profile_pred)) * active_mask
    eq_pred           = apply_eq_guardrail_torch(eq_raw, band_profile_pred, ref_mean, ref_std)

Supported pluggable audio encoders:
- `spectral_cnn`: Lightweight frequency-aware 2D log-mel CNN (~1.3M params, fast baseline).
- `clap_htsat`:   Pretrained `laion/clap-htsat-unfused` audio tower (~27.5M params) with
                  GPU-vectorized 3x FIR upsampling (`16 kHz -> 48 kHz`) and exact
                  Slaney log-mel parity with `ClapFeatureExtractor(truncation="rand_trunc")`.
- `ast`:          Reuses `ASTEncoder` from `wadidaw.models.encoder_probe` for parity benchmarks.

Supports offline checkpoint instantiation (`load_pretrained_weights=False`) via exported
`hf_assets/` directories just like `EncoderProbeModel`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wadidaw.data.features import BAND_EDGES_HZ, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE_MODEL, build_mel_filterbank
from wadidaw.dsp_eq import (
    DEFAULT_AUTO_TONE_GAMMA,
    DEFAULT_GUARDRAIL_SIGMA,
    EQ_MAX_DB,
    EQ_MIN_DB,
    MIN_REF_STD_DB,
    N_EQ_BANDS,
    N_SPECTRAL_EQ_FEATS,
    apply_eq_guardrail_torch,
    center_eq_bands_torch,
    compute_3band_eq_transfer_torch,
    compute_spectral_eq_features,
)
from wadidaw.models.encoder_probe import (
    ASTEncoder,
    DEFAULT_TEXT_MODEL,
    _resolve_hf_source,
    set_encoder_dropout,
)


DEFAULT_CLAP_MODEL: str = "laion/clap-htsat-unfused"

DEFAULT_EQ_PROBE_CONFIG: dict[str, Any] = {
    "d_model": 128,
    "text_model": DEFAULT_TEXT_MODEL,
    "clap_model": DEFAULT_CLAP_MODEL,
    "text_hidden": 256,
    "dropout_audio": 0.1,
    "dropout_text": 0.2,
    "lr_audio": 1e-4,
    "lr_scratch": 1.5e-3,
    "wd_audio": 1e-4,
    "lr_text": 4e-5,
    "wd_text": 1e-2,
    "lr_head": 1e-3,
    "wd_head": 1e-4,
    "auto_tone_gamma": DEFAULT_AUTO_TONE_GAMMA,
    "guardrail_sigma": DEFAULT_GUARDRAIL_SIGMA,
    "lambda_band": 0.5,
    "lambda_tau": 1.0,
    "lambda_spec": 0.15,
    "neutral_tau_weight": 1.5,
}


def _design_3x_lowpass_fir(num_taps: int = 37, beta: float = 6.0) -> torch.Tensor:
    """Design a Kaiser-windowed sinc lowpass FIR kernel (cutoff = 1/3 Nyquist) for 3x upsampling."""
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    cutoff = 1.0 / 3.0
    h = np.sinc(n * cutoff) * np.kaiser(num_taps, beta)
    # Normalize DC gain to 3.0 to compensate for 3x zero-stuffing energy division
    h = h * (3.0 / np.sum(h))
    return torch.from_numpy(h.astype(np.float32)).view(1, 1, num_taps)


class SpectralCNNEQEncoder(nn.Module):
    """Lightweight frequency-aware 2D Log-Mel CNN (~1.3M params) for 3-band tonal deviation."""

    input_key = "waveform"
    is_pretrained = False

    def __init__(self, embed_dim: int = 256, sample_rate: int = SAMPLE_RATE_MODEL) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.sample_rate = int(sample_rate)

        mel_fb = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=N_FFT,
            n_mels=N_MELS,
        )  # (64, 513)
        self.register_buffer("mel_basis", torch.from_numpy(mel_fb.T.copy()), persistent=False)  # (513, 64)
        self.register_buffer("hann_win", torch.hann_window(N_FFT, periodic=True), persistent=False)

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 4)),  # (32, 32, 200)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 4)),  # (64, 16, 50)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 2)),  # (128, 8, 25)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        # Preserve 4 coarse frequency bands x 8 time tokens before projection
        self.freq_time_pool = nn.AdaptiveAvgPool2d((4, 8))
        self.proj = nn.Sequential(
            nn.Linear(256 * 4, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(0.1)

    def _compute_logmel_gpu(self, flat_waveforms: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=flat_waveforms.device.type, enabled=False):
            x = flat_waveforms.float()
            stft = torch.stft(
                x,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                win_length=N_FFT,
                window=self.hann_win,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            # Magnitude squared normalized consistently with dBFS scale
            power = stft.abs().pow(2)
            mel = torch.matmul(power.transpose(-1, -2), self.mel_basis)  # (N, T, 64)
            logmel = 10.0 * torch.log10(mel.clamp_min(1e-10))
            norm = (logmel + 30.0) / 50.0
            return norm.transpose(-1, -2).unsqueeze(1)  # (N, 1, 64, T)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        bsz, n_stems, n_samples = waveform.shape
        flat = waveform.reshape(bsz * n_stems, n_samples)
        spec = self._compute_logmel_gpu(flat).to(waveform.dtype)
        feat = self.freq_time_pool(self.conv(spec))  # (N, 256, 4, 8)
        # Reorder to (N, T=8, C*F=1024) so frequency bins remain explicitly distinguished
        tokens = feat.permute(0, 3, 1, 2).reshape(bsz * n_stems, 8, 256 * 4)
        tokens = self.dropout(self.proj(tokens))
        return tokens.reshape(bsz, n_stems, 8, self.embed_dim)


class CLAPHTSATAudioEncoder(nn.Module):
    """Pretrained `laion/clap-htsat-unfused` audio tower with GPU-vectorized mel extraction.

    Matches `ClapFeatureExtractor(truncation="rand_trunc")` log-mel output to float32 precision
    without CPU NumPy roundtrips, enabling fast bfloat16 training on Colab L4.
    """

    input_key = "waveform"
    is_pretrained = True
    sample_rate = SAMPLE_RATE_MODEL
    clap_sample_rate = 48000
    clap_max_samples = 480000  # 10 seconds at 48 kHz -> 1001 frames with hop=480

    def __init__(
        self,
        model_name: str = DEFAULT_CLAP_MODEL,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import ClapAudioConfig, ClapAudioModel, ClapFeatureExtractor

        source = _resolve_hf_source(model_name, hf_assets_dir, "clap")
        self.model_name = model_name

        if load_pretrained_weights:
            self.model = ClapAudioModel.from_pretrained(source)
            self.extractor = ClapFeatureExtractor.from_pretrained(source)
        else:
            cfg_path = Path(source) / "config.json"
            if cfg_path.is_file():
                cfg = ClapAudioConfig.from_pretrained(source)
            else:
                cfg = ClapAudioConfig(enable_fusion=False)
            self.model = ClapAudioModel(cfg)
            fe_path = Path(source) / "preprocessor_config.json"
            if fe_path.is_file():
                self.extractor = ClapFeatureExtractor.from_pretrained(source)
            else:
                self.extractor = ClapFeatureExtractor(truncation="rand_trunc")

        # Enforce unfused 1-channel input convention matching `laion/clap-htsat-unfused`
        self.extractor.truncation = "rand_trunc"
        self.embed_dim = int(self.model.config.hidden_size)

        mel_slaney = torch.from_numpy(np.asarray(self.extractor.mel_filters_slaney, dtype=np.float32))
        self.register_buffer("mel_filters_slaney", mel_slaney, persistent=False)  # (513, 64)
        self.register_buffer("clap_hann_win", torch.hann_window(1024, periodic=True), persistent=False)
        self.register_buffer("upsample_fir_3x", _design_3x_lowpass_fir(37, beta=6.0), persistent=False)

    def _upsample_16k_to_48k_gpu(self, flat_16k: torch.Tensor) -> torch.Tensor:
        """Zero-stuffed Kaiser-sinc 3x upsampling (`16 kHz -> 48 kHz`) fully on device."""
        n_batch, n_samples = flat_16k.shape
        up = flat_16k.new_zeros((n_batch, n_samples * 3))
        up[:, 0::3] = flat_16k
        pad = self.upsample_fir_3x.shape[-1] // 2
        filtered = F.conv1d(up.unsqueeze(1), self.upsample_fir_3x, padding=pad).squeeze(1)
        return filtered

    def extract_clap_mel_gpu(self, flat_waveforms: torch.Tensor, input_sr: int = SAMPLE_RATE_MODEL) -> torch.Tensor:
        """Compute `(N, 1, 1001, 64)` CLAP input_features directly on GPU in FP32."""
        with torch.amp.autocast(device_type=flat_waveforms.device.type, enabled=False):
            x = flat_waveforms.float()
            if int(input_sr) == self.sample_rate:
                x48 = self._upsample_16k_to_48k_gpu(x)
            elif int(input_sr) == self.clap_sample_rate:
                x48 = x
            else:
                target_len = int(round(x.shape[-1] * (float(self.clap_sample_rate) / float(input_sr))))
                x48 = F.interpolate(x.unsqueeze(1), size=target_len, mode="linear", align_corners=False).squeeze(1)

            # Match ClapFeatureExtractor repeatpad/truncation length (480,000 samples = 10s)
            cur_len = x48.shape[-1]
            if cur_len > self.clap_max_samples:
                x48 = x48[:, : self.clap_max_samples]
            elif cur_len < self.clap_max_samples:
                n_rep = self.clap_max_samples // max(cur_len, 1)
                if n_rep > 1:
                    x48 = x48.repeat(1, n_rep)
                pad_rem = self.clap_max_samples - x48.shape[-1]
                if pad_rem > 0:
                    x48 = F.pad(x48, (0, pad_rem), mode="constant", value=0.0)

            stft = torch.stft(
                x48,
                n_fft=1024,
                hop_length=480,
                win_length=1024,
                window=self.clap_hann_win,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            power = stft.abs().pow(2)  # (N, 513, 1001)
            mel = torch.matmul(power.transpose(-1, -2), self.mel_filters_slaney)  # (N, 1001, 64)
            db = 10.0 * torch.log10(mel.clamp_min(1e-10))
            return db.unsqueeze(1)  # (N, 1, 1001, 64)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        bsz, n_stems, n_samples = waveform.shape
        flat = waveform.reshape(bsz * n_stems, n_samples)
        input_features = self.extract_clap_mel_gpu(flat, input_sr=self.sample_rate)
        out = self.model(input_features=input_features)
        # `last_hidden_state` is (N, 768, 2, 32) -> flatten to (N, 64, 768) tokens
        hidden = out.last_hidden_state
        tokens = hidden.flatten(2).transpose(1, 2)
        return tokens.reshape(bsz, n_stems, tokens.shape[1], self.embed_dim)


class TrainableIndoBertEQTextBranch(nn.Module):
    """End-to-end fine-tunable IndoBERT text encoder predicting zero-mean `(B, 4, 3)` EQ intents."""

    is_pretrained = True

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        max_length: int = 96,
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        source = _resolve_hf_source(model_name, hf_assets_dir, "indobert")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        if load_pretrained_weights:
            self.model = AutoModel.from_pretrained(source)
        else:
            cfg = AutoConfig.from_pretrained(source)
            self.model = AutoModel.from_config(cfg)
        self.max_length = int(max_length)
        embed_dim = int(self.model.config.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4 * N_EQ_BANDS),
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
        raw = self.head(pooled).reshape(-1, 4, N_EQ_BANDS)
        bounded = 6.0 * torch.tanh(center_eq_bands_torch(raw) / 6.0)
        return center_eq_bands_torch(bounded)


def build_eq_encoder(
    name: str,
    *,
    clap_model: str = DEFAULT_CLAP_MODEL,
    load_pretrained_weights: bool = True,
    hf_assets_dir: Path | None = None,
) -> nn.Module:
    key = str(name).strip().lower()
    if key == "spectral_cnn":
        return SpectralCNNEQEncoder()
    if key == "clap_htsat":
        return CLAPHTSATAudioEncoder(
            model_name=clap_model,
            load_pretrained_weights=load_pretrained_weights,
            hf_assets_dir=hf_assets_dir,
        )
    if key == "ast":
        return ASTEncoder(
            load_pretrained_weights=load_pretrained_weights,
            hf_assets_dir=hf_assets_dir,
        )
    raise ValueError(f"Unknown EQ audio encoder: {name!r}. Choose from 'spectral_cnn', 'clap_htsat', 'ast'.")


class EQProbeModel(nn.Module):
    """Structured Two-Branch 3-Band EQ v2 (`eq = guardrail(tau + gamma * (mu - B))`)."""

    audio_input_key = "waveform"

    def __init__(
        self,
        encoder_name: str,
        config: Mapping[str, Any] | None = None,
        *,
        mode: str = "bimodal",
        load_pretrained_weights: bool = True,
        hf_assets_dir: Path | None = None,
        text_branch_override: nn.Module | None = None,
        ref_mean: torch.Tensor | np.ndarray | None = None,
        ref_std: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("bimodal", "audio_only", "text_only"):
            raise ValueError(f"Invalid mode: {mode!r}")
        self.mode = mode
        self.encoder_name = "none" if mode == "text_only" else str(encoder_name).strip().lower()
        merged_cfg = {**DEFAULT_EQ_PROBE_CONFIG, **(dict(config) if config else {})}
        self.config = merged_cfg
        d = int(merged_cfg["d_model"])

        # Train-only per-stem studio spectral reference statistics (saved inside state_dict)
        self.register_buffer("ref_mean", torch.zeros((4, N_EQ_BANDS), dtype=torch.float32))
        self.register_buffer("ref_std", torch.full((4, N_EQ_BANDS), 4.0, dtype=torch.float32))
        if ref_mean is not None or ref_std is not None:
            self.set_reference_stats(ref_mean, ref_std)

        if mode != "text_only":
            self.encoder = build_eq_encoder(
                self.encoder_name,
                clap_model=str(merged_cfg.get("clap_model", DEFAULT_CLAP_MODEL)),
                load_pretrained_weights=load_pretrained_weights,
                hf_assets_dir=hf_assets_dir,
            )
            set_encoder_dropout(self.encoder, float(merged_cfg["dropout_audio"]))
            self.enc_proj = nn.Linear(int(self.encoder.embed_dim), d)
            self.stem_embedding = nn.Parameter(torch.zeros(1, 4, 1, d))
            self.spectral_mlp = nn.Sequential(
                nn.Linear(N_SPECTRAL_EQ_FEATS, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.stem_norm = nn.LayerNorm(d)
            self.band_profile_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(float(merged_cfg["dropout_audio"])),
                nn.Linear(d, N_EQ_BANDS),
            )
        else:
            self.encoder = None
            self.enc_proj = None
            self.stem_embedding = None
            self.spectral_mlp = None
            self.stem_norm = None
            self.band_profile_head = None

        if mode != "audio_only":
            if text_branch_override is not None:
                self.text_branch = text_branch_override
            else:
                self.text_branch = TrainableIndoBertEQTextBranch(
                    model_name=str(merged_cfg["text_model"]),
                    hidden_dim=int(merged_cfg["text_hidden"]),
                    dropout=float(merged_cfg["dropout_text"]),
                    load_pretrained_weights=load_pretrained_weights,
                    hf_assets_dir=hf_assets_dir,
                )
        else:
            self.text_branch = None

    def set_reference_stats(
        self,
        ref_mean: torch.Tensor | np.ndarray | None = None,
        ref_std: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """Set train-split per-stem reference spectral mean/std buffers `(4, 3)`."""
        if ref_mean is not None:
            m = torch.as_tensor(ref_mean, dtype=torch.float32, device=self.ref_mean.device)
            if m.shape != (4, N_EQ_BANDS):
                raise ValueError(f"Expected ref_mean shape (4, {N_EQ_BANDS}), got {tuple(m.shape)}.")
            self.ref_mean.copy_(center_eq_bands_torch(m))
        if ref_std is not None:
            s = torch.as_tensor(ref_std, dtype=torch.float32, device=self.ref_std.device)
            if s.shape != (4, N_EQ_BANDS):
                raise ValueError(f"Expected ref_std shape (4, {N_EQ_BANDS}), got {tuple(s.shape)}.")
            self.ref_std.copy_(s.clamp_min(MIN_REF_STD_DB))

    def forward(
        self,
        audio_input: torch.Tensor,
        prompts: Sequence[str],
        active_mask: torch.Tensor | None = None,
        *,
        auto_tone_gamma: float | None = None,
        guardrail_sigma: float | None = None,
        clamp_output: bool = False,
    ) -> dict[str, torch.Tensor]:
        device = audio_input.device
        bsz = audio_input.shape[0]
        if active_mask is not None:
            mask = active_mask.to(device=device, dtype=torch.float32)
        else:
            mask = torch.ones((bsz, 4), device=device, dtype=torch.float32)
        mask_3d = mask.unsqueeze(-1)  # (B, 4, 1)

        ref_mean = self.ref_mean.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, 4, 3)
        ref_std = self.ref_std.to(device=device, dtype=torch.float32).unsqueeze(0)

        band_profile_pred = ref_mean.expand(bsz, -1, -1).clone() * mask_3d
        if self.mode != "text_only" and self.encoder is not None and self.band_profile_head is not None:
            spec_feats = compute_spectral_eq_features(audio_input).to(dtype=audio_input.dtype)
            tokens = self.encoder(audio_input)
            h = self.enc_proj(tokens) + self.stem_embedding + self.spectral_mlp(spec_feats).unsqueeze(2)
            raw_b = self.band_profile_head(self.stem_norm(h.mean(dim=2)))
            band_profile_pred = center_eq_bands_torch(raw_b).float() * mask_3d

        tau_pred = torch.zeros((bsz, 4, N_EQ_BANDS), device=device, dtype=torch.float32)
        if self.mode != "audio_only" and self.text_branch is not None:
            raw_tau = self.text_branch(prompts, device)
            tau_pred = center_eq_bands_torch(raw_tau.float()) * mask_3d

        gamma = float(
            self.config.get("auto_tone_gamma", DEFAULT_AUTO_TONE_GAMMA)
            if auto_tone_gamma is None
            else auto_tone_gamma
        )
        k_guard = float(
            self.config.get("guardrail_sigma", DEFAULT_GUARDRAIL_SIGMA)
            if guardrail_sigma is None
            else guardrail_sigma
        )

        eq_raw = (tau_pred + gamma * (ref_mean - band_profile_pred)) * mask_3d
        eq_pred = (
            apply_eq_guardrail_torch(
                eq_raw,
                band_profile_pred,
                ref_mean,
                ref_std,
                guardrail_sigma=k_guard,
            )
            * mask_3d
        )
        if clamp_output or not self.training:
            eq_pred = eq_pred.clamp(EQ_MIN_DB, EQ_MAX_DB)

        return {
            "eq_pred": eq_pred.float(),
            "eq_raw_pred": eq_raw.float(),
            "band_profile_pred": band_profile_pred.float(),
            "tau_pred": tau_pred.float(),
        }

    def build_param_groups(self, config: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        cfg = {**self.config, **(dict(config) if config else {})}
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
            for mod in (self.enc_proj, self.spectral_mlp, self.stem_norm, self.band_profile_head):
                if mod is not None:
                    head_params.extend(mod.parameters())
            if self.stem_embedding is not None:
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


def compute_eq_loss(
    outputs: Mapping[str, torch.Tensor],
    *,
    waveform: torch.Tensor,
    eq_target: torch.Tensor,
    band_profile_true: torch.Tensor,
    tau_target: torch.Tensor,
    active_mask: torch.Tensor,
    lambda_band: float = 0.5,
    lambda_tau: float = 1.0,
    lambda_spec: float = 0.15,
    neutral_tau_weight: float = 1.5,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> dict[str, torch.Tensor]:
    """Compute high-SNR EQ v2 multi-term loss with observable band profile and spectral matching."""
    eq_pred = outputs["eq_pred"].float()
    band_pred = outputs["band_profile_pred"].float()
    tau_pred = outputs["tau_pred"].float()
    tau_true_f = tau_target.float()

    m = active_mask.to(device=eq_pred.device, dtype=torch.float32).unsqueeze(-1)  # (B, 4, 1)
    denom_3 = (m.sum() * float(N_EQ_BANDS)).clamp_min(1.0)

    loss_eq = (F.smooth_l1_loss(eq_pred, eq_target.float(), beta=0.5, reduction="none") * m).sum() / denom_3
    loss_band = (F.smooth_l1_loss(band_pred, band_profile_true.float(), beta=0.5, reduction="none") * m).sum() / denom_3

    # Apply mild upweighting on neutral gain-only samples (`tau_target == 0`) to suppress tonal leakage
    is_neutral = (tau_true_f.abs().amax(dim=(1, 2)) < 1e-4).view(-1, 1, 1)
    tau_w = torch.where(is_neutral, torch.full_like(m, float(neutral_tau_weight)), torch.ones_like(m))
    tau_mask_w = m * tau_w
    tau_denom = (tau_mask_w.sum() * float(N_EQ_BANDS)).clamp_min(1.0)
    loss_tau = (F.smooth_l1_loss(tau_pred, tau_true_f, beta=0.5, reduction="none") * tau_mask_w).sum() / tau_denom

    if float(lambda_spec) > 0.0:
        n_samples = int(waveform.shape[-1])
        with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
            spec_in = torch.fft.rfft(waveform.float(), dim=-1)
            p_in = (spec_in.real.pow(2) + spec_in.imag.pow(2)).detach()  # (B, 4, F)
            h_pred = compute_3band_eq_transfer_torch(eq_pred, n_samples=n_samples, sample_rate=sample_rate)
            with torch.no_grad():
                h_true = compute_3band_eq_transfer_torch(eq_target.float(), n_samples=n_samples, sample_rate=sample_rate)
                mag2_true = h_true.real.pow(2) + h_true.imag.pow(2)
            mag2_pred = h_pred.real.pow(2) + h_pred.imag.pow(2)

            p_pred = p_in * mag2_pred
            p_true = p_in * mag2_true
            freqs = torch.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate), device=waveform.device)
            b_pred_list = []
            b_true_list = []
            for idx in range(len(BAND_EDGES_HZ) - 1):
                lo, hi = BAND_EDGES_HZ[idx], BAND_EDGES_HZ[idx + 1]
                sel = (freqs >= lo) & (freqs < hi)
                b_pred_list.append(10.0 * torch.log10(p_pred[..., sel].mean(dim=-1).clamp_min(1e-12)))
                b_true_list.append(10.0 * torch.log10(p_true[..., sel].mean(dim=-1).clamp_min(1e-12)))
            e_pred_8 = torch.stack(b_pred_list, dim=-1)  # (B, 4, 8)
            e_true_8 = torch.stack(b_true_list, dim=-1)
            denom_8 = (m.sum() * 8.0).clamp_min(1.0)
            loss_spec = (F.smooth_l1_loss(e_pred_8, e_true_8, beta=0.5, reduction="none") * m).sum() / denom_8
    else:
        loss_spec = torch.zeros((), device=eq_pred.device, dtype=torch.float32)

    total = loss_eq + float(lambda_band) * loss_band + float(lambda_tau) * loss_tau + float(lambda_spec) * loss_spec
    return {
        "loss": total,
        "loss_eq": loss_eq.detach(),
        "loss_band": loss_band.detach(),
        "loss_tau": loss_tau.detach(),
        "loss_spec": loss_spec.detach(),
    }


def export_eq_hf_assets(model: EQProbeModel, target_dir: Path | str) -> Path:
    """Save lightweight HF config, feature extractor, and tokenizer files for offline EQ loading."""
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    if model.encoder is not None:
        if isinstance(model.encoder, CLAPHTSATAudioEncoder):
            clap_dir = out / "clap"
            clap_dir.mkdir(parents=True, exist_ok=True)
            model.encoder.model.config.save_pretrained(clap_dir)
            model.encoder.extractor.save_pretrained(clap_dir)
        elif isinstance(model.encoder, ASTEncoder):
            ast_dir = out / "ast"
            ast_dir.mkdir(parents=True, exist_ok=True)
            model.encoder.model.config.save_pretrained(ast_dir)
            model.encoder.extractor.save_pretrained(ast_dir)
    if model.text_branch is not None and isinstance(model.text_branch, TrainableIndoBertEQTextBranch):
        txt_dir = out / "indobert"
        txt_dir.mkdir(parents=True, exist_ok=True)
        model.text_branch.model.config.save_pretrained(txt_dir)
        model.text_branch.tokenizer.save_pretrained(txt_dir)
    return out


def is_eq_probe_payload(payload: Mapping[str, Any]) -> bool:
    """Return True when a loaded `.pt` checkpoint belongs to `EQProbeModel`."""
    return (
        payload.get("task") == "eq_3band"
        and "state_dict" in payload
        and "encoder" in payload
        and "config" in payload
    )


def load_eq_probe_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    hf_assets_dir: Path | None = None,
) -> tuple[EQProbeModel, dict[str, Any]]:
    """Instantiate `EQProbeModel` from a saved checkpoint offline without re-downloading weights."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"EQ checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not is_eq_probe_payload(payload):
        raise ValueError(f"Checkpoint {path} is not in EQProbeModel format.")

    resolved_assets = hf_assets_dir
    if resolved_assets is None:
        sibling = path.parent / "hf_assets"
        if sibling.is_dir():
            resolved_assets = sibling

    model = EQProbeModel(
        encoder_name=str(payload["encoder"]),
        config=dict(payload["config"]),
        mode=str(payload.get("mode", "bimodal")),
        load_pretrained_weights=False,
        hf_assets_dir=resolved_assets,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload
