"""Differentiable and causal RBJ 3-Band Biquad EQ engine and explicit spectral features.

Implements a studio-standard 3-band equalizer per stem (`low`, `mid`, `high`)
using exact Robert Bristow-Johnson (RBJ) Audio EQ Cookbook biquad filters:
- Band 0 (`low`):  Low-Shelf at 200 Hz (Q = 0.7071)
- Band 1 (`mid`):  Peaking Bell at 1000 Hz (Q = 0.80)
- Band 2 (`high`): High-Shelf at 3500 Hz (Q = 0.7071)

Provides two mathematically matched execution paths:
1. `apply_3band_eq_sos`: Causal minimum-phase `scipy.signal.sosfilt` for
   production 44.1 kHz / 48 kHz mono or stereo rendering of arbitrary length.
2. `apply_3band_eq_fft_torch`: Vectorized, differentiable PyTorch complex
   transfer-function filtering in the `rfft` domain for fast on-the-fly
   training perturbations and 8-band spectral consistency loss.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from scipy.signal import sosfilt

from wadidaw.data.features import ACTIVE_THRESHOLD_DB, BAND_EDGES_HZ, SAMPLE_RATE_MODEL


EQ_BAND_NAMES: tuple[str, str, str] = ("low", "mid", "high")
N_EQ_BANDS: int = 3
N_SPECTRAL_EQ_FEATS: int = 15

EQ_LOW_FREQ_HZ: float = 200.0
EQ_LOW_Q: float = 1.0 / math.sqrt(2.0)

EQ_MID_FREQ_HZ: float = 1000.0
EQ_MID_Q: float = 0.80

EQ_HIGH_FREQ_HZ: float = 3500.0
EQ_HIGH_Q: float = 1.0 / math.sqrt(2.0)

EQ_MIN_DB: float = -9.0
EQ_MAX_DB: float = 9.0
EQ_ZERO_EPS_DB: float = 1e-5

# 3-band measurement edges (Hz) aligned with RBJ crossover filters (200 / 1000 / 3500 Hz)
# and excluding sub-20 Hz DC rumble.
EQ_PROFILE_BAND_EDGES_HZ: tuple[tuple[float, float], ...] = (
    (20.0, 350.0),
    (350.0, 2200.0),
    (2200.0, 8001.0),
)

DEFAULT_AUTO_TONE_GAMMA: float = 0.4
DEFAULT_GUARDRAIL_SIGMA: float = 2.5
MIN_REF_STD_DB: float = 1.5


def center_eq_bands_np(eq_db: np.ndarray | Sequence[float]) -> np.ndarray:
    """Zero-mean center EQ dB values along the last (3-band) axis."""
    arr = np.asarray(eq_db, dtype=np.float32)
    if arr.shape[-1] != N_EQ_BANDS:
        raise ValueError(f"Expected last dimension {N_EQ_BANDS} for 3-band EQ, got shape {arr.shape}.")
    return (arr - np.mean(arr, axis=-1, keepdims=True)).astype(np.float32)


def center_eq_bands_torch(eq_db: torch.Tensor) -> torch.Tensor:
    """Zero-mean center EQ dB tensor along the last (3-band) axis."""
    if eq_db.shape[-1] != N_EQ_BANDS:
        raise ValueError(f"Expected last dimension {N_EQ_BANDS} for 3-band EQ, got shape {tuple(eq_db.shape)}.")
    return eq_db - eq_db.mean(dim=-1, keepdim=True)


def _rbj_low_shelf_np(gain_db: float, freq_hz: float, q: float, sr: float) -> np.ndarray:
    if abs(gain_db) < EQ_ZERO_EPS_DB:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha

    b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _rbj_peaking_np(gain_db: float, freq_hz: float, q: float, sr: float) -> np.ndarray:
    if abs(gain_db) < EQ_ZERO_EPS_DB:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def _rbj_high_shelf_np(gain_db: float, freq_hz: float, q: float, sr: float) -> np.ndarray:
    if abs(gain_db) < EQ_ZERO_EPS_DB:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha

    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0], dtype=np.float64)


def design_3band_eq_sos(
    eq_db: Sequence[float] | np.ndarray,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Design a cascaded `(3, 6)` second-order-sections matrix for 3-band RBJ EQ.

    Args:
        eq_db: 3-element `(low_db, mid_db, high_db)` gains in dB.
        sample_rate: Audio sampling rate in Hz (must exceed `2 * EQ_HIGH_FREQ_HZ`).

    Returns:
        `(3, 6)` float64 SOS matrix compatible with `scipy.signal.sosfilt`.
    """
    gains = np.asarray(eq_db, dtype=np.float64)
    if gains.shape != (N_EQ_BANDS,) or not np.isfinite(gains).all():
        raise ValueError(f"Expected 3 finite EQ dB gains (low, mid, high), got {eq_db!r}.")
    sr = float(sample_rate)
    if sr <= 2.0 * EQ_HIGH_FREQ_HZ:
        raise ValueError(f"Sample rate {sr} Hz is too low for high-shelf at {EQ_HIGH_FREQ_HZ} Hz.")

    gains = np.clip(gains, EQ_MIN_DB, EQ_MAX_DB)
    return np.vstack(
        [
            _rbj_low_shelf_np(float(gains[0]), EQ_LOW_FREQ_HZ, EQ_LOW_Q, sr),
            _rbj_peaking_np(float(gains[1]), EQ_MID_FREQ_HZ, EQ_MID_Q, sr),
            _rbj_high_shelf_np(float(gains[2]), EQ_HIGH_FREQ_HZ, EQ_HIGH_Q, sr),
        ]
    )


def apply_3band_eq_sos(
    audio: np.ndarray,
    eq_db: Sequence[float] | np.ndarray,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Apply causal 3-band RBJ biquad EQ to 1D `(frames,)` or 2D `(frames, ch)` float32 audio."""
    arr = np.asarray(audio, dtype=np.float32)
    gains = np.asarray(eq_db, dtype=np.float64)
    if gains.shape != (N_EQ_BANDS,) or not np.isfinite(gains).all():
        raise ValueError(f"Expected 3 finite EQ dB gains, got {eq_db!r}.")
    if np.max(np.abs(gains)) < EQ_ZERO_EPS_DB:
        return arr.copy()

    sos = design_3band_eq_sos(gains, sample_rate=sample_rate)
    if arr.ndim == 1:
        filtered = sosfilt(sos, arr.astype(np.float64)).astype(np.float32)
    elif arr.ndim == 2:
        filtered = sosfilt(sos, arr.astype(np.float64), axis=0).astype(np.float32)
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")
    return filtered


def _biquad_freq_response_torch(
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact complex biquad transfer function H(e^{jw}) on rfft frequency bins."""
    num = b0.unsqueeze(-1) + b1.unsqueeze(-1) * z1 + b2.unsqueeze(-1) * z2
    den = a0.unsqueeze(-1) + a1.unsqueeze(-1) * z1 + a2.unsqueeze(-1) * z2
    return num / den


def compute_3band_eq_transfer_torch(
    eq_db: torch.Tensor,
    n_samples: int,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> torch.Tensor:
    """Compute exact complex frequency response `(*batch, n_samples // 2 + 1)` of 3-band RBJ EQ.

    Runs in FP32 for numerical stability while remaining fully differentiable w.r.t. `eq_db`.
    """
    if eq_db.shape[-1] != N_EQ_BANDS:
        raise ValueError(f"Expected eq_db last dim {N_EQ_BANDS}, got shape {tuple(eq_db.shape)}.")
    sr = float(sample_rate)
    if sr <= 2.0 * EQ_HIGH_FREQ_HZ:
        raise ValueError(f"Sample rate {sr} Hz is too low for high-shelf at {EQ_HIGH_FREQ_HZ} Hz.")

    device = eq_db.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        gains = eq_db.float().clamp(EQ_MIN_DB, EQ_MAX_DB)
        freqs = torch.fft.rfftfreq(int(n_samples), d=1.0 / sr, device=device, dtype=torch.float32)
        omega = 2.0 * math.pi * freqs / sr
        z1 = torch.complex(torch.cos(-omega), torch.sin(-omega))
        z2 = torch.complex(torch.cos(-2.0 * omega), torch.sin(-2.0 * omega))

        # Band 0: Low-Shelf
        a_low = torch.pow(10.0, gains[..., 0] / 40.0)
        w_low = 2.0 * math.pi * EQ_LOW_FREQ_HZ / sr
        c_low, s_low = math.cos(w_low), math.sin(w_low)
        alpha_low = s_low / (2.0 * EQ_LOW_Q)
        tsa_low = 2.0 * torch.sqrt(a_low) * alpha_low
        h_low = _biquad_freq_response_torch(
            a_low * ((a_low + 1.0) - (a_low - 1.0) * c_low + tsa_low),
            2.0 * a_low * ((a_low - 1.0) - (a_low + 1.0) * c_low),
            a_low * ((a_low + 1.0) - (a_low - 1.0) * c_low - tsa_low),
            (a_low + 1.0) + (a_low - 1.0) * c_low + tsa_low,
            -2.0 * ((a_low - 1.0) + (a_low + 1.0) * c_low),
            (a_low + 1.0) + (a_low - 1.0) * c_low - tsa_low,
            z1,
            z2,
        )

        # Band 1: Mid Peaking Bell
        a_mid = torch.pow(10.0, gains[..., 1] / 40.0)
        w_mid = 2.0 * math.pi * EQ_MID_FREQ_HZ / sr
        c_mid, s_mid = math.cos(w_mid), math.sin(w_mid)
        alpha_mid = s_mid / (2.0 * EQ_MID_Q)
        neg_2c_mid = torch.full_like(a_mid, -2.0 * c_mid)
        h_mid = _biquad_freq_response_torch(
            1.0 + alpha_mid * a_mid,
            neg_2c_mid,
            1.0 - alpha_mid * a_mid,
            1.0 + alpha_mid / a_mid,
            neg_2c_mid,
            1.0 - alpha_mid / a_mid,
            z1,
            z2,
        )

        # Band 2: High-Shelf
        a_hi = torch.pow(10.0, gains[..., 2] / 40.0)
        w_hi = 2.0 * math.pi * EQ_HIGH_FREQ_HZ / sr
        c_hi, s_hi = math.cos(w_hi), math.sin(w_hi)
        alpha_hi = s_hi / (2.0 * EQ_HIGH_Q)
        tsa_hi = 2.0 * torch.sqrt(a_hi) * alpha_hi
        h_hi = _biquad_freq_response_torch(
            a_hi * ((a_hi + 1.0) + (a_hi - 1.0) * c_hi + tsa_hi),
            -2.0 * a_hi * ((a_hi - 1.0) + (a_hi + 1.0) * c_hi),
            a_hi * ((a_hi + 1.0) + (a_hi - 1.0) * c_hi - tsa_hi),
            (a_hi + 1.0) - (a_hi - 1.0) * c_hi + tsa_hi,
            2.0 * ((a_hi - 1.0) - (a_hi + 1.0) * c_hi),
            (a_hi + 1.0) - (a_hi - 1.0) * c_hi - tsa_hi,
            z1,
            z2,
        )

        return h_low * h_mid * h_hi


def apply_3band_eq_fft_torch(
    waveform: torch.Tensor,
    eq_db: torch.Tensor,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> torch.Tensor:
    """Apply vectorized differentiable 3-band RBJ EQ to `(*batch, frames)` PyTorch waveforms."""
    if waveform.shape[:-1] != eq_db.shape[:-1]:
        raise ValueError(
            f"Leading shape mismatch between waveform {tuple(waveform.shape)} and eq_db {tuple(eq_db.shape)}."
        )
    n_samples = int(waveform.shape[-1])
    with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
        x = waveform.float()
        h_total = compute_3band_eq_transfer_torch(eq_db, n_samples=n_samples, sample_rate=sample_rate)
        spec = torch.fft.rfft(x, dim=-1)
        out = torch.fft.irfft(spec * h_total, n=n_samples, dim=-1)
        return out.to(waveform.dtype)


def compute_8band_log_energy_torch(
    waveform: torch.Tensor,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> torch.Tensor:
    """Compute 8-band log power (dB) matching `BAND_EDGES_HZ` for `(*batch, frames)` waveforms."""
    n_samples = int(waveform.shape[-1])
    with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
        x = waveform.float()
        spec = torch.fft.rfft(x, dim=-1)
        power = spec.real.pow(2) + spec.imag.pow(2)
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate), device=x.device)
        bands = []
        for idx in range(len(BAND_EDGES_HZ) - 1):
            lo, hi = BAND_EDGES_HZ[idx], BAND_EDGES_HZ[idx + 1]
            sel = (freqs >= lo) & (freqs < hi)
            bands.append(10.0 * torch.log10(power[..., sel].mean(dim=-1).clamp_min(1e-12)))
        return torch.stack(bands, dim=-1)


def compute_3band_profile_torch(
    waveform: torch.Tensor,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> torch.Tensor:
    """Compute scale-invariant zero-mean 3-band spectral profile `(*batch, 3)` in dB.

    Measures average log-power across `(20-350 Hz, 350-2200 Hz, 2200-Nyquist)` and
    mean-centers across the 3 bands per stem so the profile is strictly invariant to
    broadband Stage 1 gain staging while remaining 100% observable from input audio.
    """
    n_samples = int(waveform.shape[-1])
    nyquist = float(sample_rate) / 2.0
    with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
        x = waveform.float()
        spec = torch.fft.rfft(x, dim=-1)
        power = spec.real.pow(2) + spec.imag.pow(2)
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate), device=x.device)
        bands = []
        for idx, (lo, hi) in enumerate(EQ_PROFILE_BAND_EDGES_HZ):
            upper = nyquist + 1.0 if idx == len(EQ_PROFILE_BAND_EDGES_HZ) - 1 else min(hi, nyquist + 1.0)
            sel = (freqs >= lo) & (freqs < upper)
            bands.append(10.0 * torch.log10(power[..., sel].mean(dim=-1).clamp_min(1e-12)))
        raw_profile = torch.stack(bands, dim=-1)
        return center_eq_bands_torch(raw_profile)


def compute_3band_profile_np(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> np.ndarray:
    """NumPy wrapper computing the zero-mean 3-band spectral profile `(*batch, 3)` in dB."""
    with torch.no_grad():
        t = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
        return compute_3band_profile_torch(t, sample_rate=sample_rate).numpy().astype(np.float32)


def apply_eq_guardrail_torch(
    eq_raw: torch.Tensor,
    band_profile: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    *,
    guardrail_sigma: float = DEFAULT_GUARDRAIL_SIGMA,
) -> torch.Tensor:
    """Apply an explicit, differentiable spectral safety guardrail to 3-band EQ predictions.

    Prevents EQ boosts or cuts from pushing a stem's spectral profile further beyond its
    studio safe zone `[ref_mean - k * ref_std, ref_mean + k * ref_std]`, while preserving:
    - Exact zero output whenever `eq_raw == 0` (no unwanted coloration on neutral prompts).
    - Full pass-through for corrective moves returning a stem back toward the safe zone.
    - Exact zero-mean per stem across the 3 bands and `[EQ_MIN_DB, EQ_MAX_DB]` bounds.
    """
    with torch.amp.autocast(device_type=eq_raw.device.type, enabled=False):
        e = eq_raw.float()
        b = band_profile.float()
        mu = ref_mean.to(device=e.device, dtype=torch.float32)
        sigma = ref_std.to(device=e.device, dtype=torch.float32).clamp_min(MIN_REF_STD_DB)
        k = float(guardrail_sigma)

        if k > 0.0:
            b_min = mu - k * sigma
            b_max = mu + k * sigma
            max_boost = torch.relu(b_max - b)
            max_cut = -torch.relu(b - b_min)
            # Allow any move toward safety, cap moves pushing further beyond [b_min, b_max]
            e_safe = torch.where(
                e >= 0.0,
                torch.minimum(e, max_boost),
                torch.maximum(e, max_cut),
            )
            e = center_eq_bands_torch(e_safe)

        return e.clamp(EQ_MIN_DB, EQ_MAX_DB)


def compute_eq_v2_target_torch(
    tau_target: torch.Tensor,
    band_profile: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    active_mask: torch.Tensor | None = None,
    *,
    auto_tone_gamma: float = DEFAULT_AUTO_TONE_GAMMA,
    guardrail_sigma: float = DEFAULT_GUARDRAIL_SIGMA,
) -> torch.Tensor:
    """Compute well-posed EQ v2 target combining prompt intent, gentle auto-tone, and guardrail."""
    with torch.amp.autocast(device_type=tau_target.device.type, enabled=False):
        tau = center_eq_bands_torch(tau_target.float())
        b = center_eq_bands_torch(band_profile.float())
        mu = ref_mean.to(device=tau.device, dtype=torch.float32)
        e_raw = tau + float(auto_tone_gamma) * (mu - b)
        e_safe = apply_eq_guardrail_torch(
            e_raw,
            b,
            mu,
            ref_std,
            guardrail_sigma=guardrail_sigma,
        )
        if active_mask is not None:
            e_safe = e_safe * active_mask.to(device=tau.device, dtype=torch.float32).unsqueeze(-1)
        return e_safe


def compute_spectral_eq_features(
    waveform: torch.Tensor,
    sample_rate: int = SAMPLE_RATE_MODEL,
    active_threshold_db: float = ACTIVE_THRESHOLD_DB,
) -> torch.Tensor:
    """Compute 15 FP32 explicit spectral features per stem for EQ spectral profile estimation.

    Features (`(*waveform.shape[:-1], 15)`):
    - [0:8]   8-band log power relative to broadband spectral power (dB / 30.0)
    - [8:11]  Exact zero-mean 3-band EQ profile `(20-350, 350-2200, 2200-Nyq)` (dB / 30.0)
    - [11]    Normalized spectral centroid (`centroid_hz / nyquist`)
    - [12]    Normalized spectral rolloff 85% (`rolloff_hz / nyquist`)
    - [13]    Spectral flatness (`geom_mean / arith_mean` in `[0, 1]`)
    - [14]    Active stem flag (`0.0` or `1.0`)
    """
    n_samples = int(waveform.shape[-1])
    nyquist = float(sample_rate) / 2.0
    with torch.amp.autocast(device_type=waveform.device.type, enabled=False):
        x = waveform.float()
        rms_db = 20.0 * torch.log10(x.pow(2).mean(dim=-1).clamp_min(1e-12).sqrt())
        active = (rms_db > float(active_threshold_db)).to(x.dtype)

        spec = torch.fft.rfft(x, dim=-1)
        power = (spec.real.pow(2) + spec.imag.pow(2)).clamp_min(1e-12)
        mag = power.sqrt()
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate), device=x.device)

        broadband_db = 10.0 * torch.log10(power.mean(dim=-1, keepdim=True).clamp_min(1e-12))

        rel_8 = []
        for idx in range(len(BAND_EDGES_HZ) - 1):
            lo, hi = BAND_EDGES_HZ[idx], BAND_EDGES_HZ[idx + 1]
            sel = (freqs >= lo) & (freqs < hi)
            b_db = 10.0 * torch.log10(power[..., sel].mean(dim=-1, keepdim=True).clamp_min(1e-12))
            rel_8.append((b_db - broadband_db) / 30.0)

        profile_3 = compute_3band_profile_torch(x, sample_rate=sample_rate) / 30.0

        mag_sum = mag.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        centroid = (mag * freqs).sum(dim=-1, keepdim=True) / mag_sum / nyquist

        cumsum_p = torch.cumsum(power, dim=-1)
        total_p = cumsum_p[..., -1:].clamp_min(1e-12)
        rolloff_idx = (cumsum_p >= 0.85 * total_p).to(torch.int64).argmax(dim=-1, keepdim=True)
        rolloff = freqs[rolloff_idx] / nyquist

        log_mean = torch.log(power).mean(dim=-1, keepdim=True)
        arith_mean = power.mean(dim=-1, keepdim=True).clamp_min(1e-12)
        flatness = torch.exp(log_mean) / arith_mean

        return torch.cat(
            [*rel_8, profile_3, centroid, rolloff, flatness, active.unsqueeze(-1)],
            dim=-1,
        )
