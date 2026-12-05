"""Stage 3 stereo DSP. Torch audio uses (..., 2, samples), renderer arrays (samples, channels)."""
import numpy as np
import torch
import torch.nn.functional as F

from wadidaw.stereo_mixer import pan_stereo_channels

PAN_MIN, PAN_MAX = -1., 1.
WIDTH_MIN, WIDTH_MAX = 0., 2.
DEFAULT_AUTO_SPATIAL_GAMMA = .35
N_SPATIAL_FEATS = 12


def apply_mid_side_width_torch(audio, widths):
    left, right = audio.unbind(-2)
    w = widths.unsqueeze(-1)
    mid, side = (left + right) * .5, (left - right) * .5
    # The two equivalent forms give exact endpoints and retain the gradient at unity.
    delta = (w - 1) * side
    out = torch.stack((torch.where(w < .5, mid + w * side, left + delta),
                       torch.where(w < .5, mid - w * side, right - delta)), -2)
    # L/R energy equals mid power plus side power. Matching reduction order
    # keeps unit width bit-exact even for transposed input and preserves d/dw.
    mid_power = mid.square().mean(-1, keepdim=True)
    side_power = side.square().mean(-1, keepdim=True)
    energy = mid_power + side_power
    new_energy = mid_power + w.square() * side_power
    scale = ((energy + 1e-12) / (new_energy + 1e-12)).sqrt().clamp(.707, 1.414)
    return out * scale.unsqueeze(-2)


def apply_mid_side_width_np(audio, width):
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[1] not in (1, 2) or not 0 <= width <= 2:
        raise ValueError("Expected mono/stereo frames and width in [0, 2].")
    if width == 1 or audio.shape[1] == 1:
        return audio.copy()
    left, right = audio.T
    mid, side = (left + right) * .5, (left - right) * .5
    if width < .5:
        out = np.stack((mid + width * side, mid - width * side), axis=1)
    else:
        delta = (width - 1) * side
        out = np.stack((left + delta, right - delta), axis=1)
    scale = np.sqrt((np.mean(audio ** 2) + 1e-12) / (np.mean(out ** 2) + 1e-12))
    return out * np.clip(scale, .707, 1.414)


def apply_stereo_pan_torch(audio, pans):
    return torch.stack(pan_stereo_channels(*audio.unbind(-2), pans.unsqueeze(-1)), dim=-2)


def compute_spatial_state_torch(audio):
    left, right = audio.float().unbind(-2)
    el, er = left.square().mean(-1), right.square().mean(-1)
    mid = torch.linalg.vector_norm(left + right, dim=-1)
    side = torch.linalg.vector_norm(left - right, dim=-1)
    return torch.stack(((er - el) / (er + el).clamp_min(1e-16),
                        side / (mid + side).clamp_min(1e-16)), -1)


def compute_spatial_state_np(audio):
    """Same (..., 2, samples) layout as the training cache."""
    left, right = np.moveaxis(np.asarray(audio, dtype=np.float32), -2, 0)
    el, er = (left ** 2).mean(-1), (right ** 2).mean(-1)
    mid = np.linalg.norm(left + right, axis=-1)
    side = np.linalg.norm(left - right, axis=-1)
    return np.stack(((er - el) / np.maximum(er + el, 1e-16),
                     side / np.maximum(mid + side, 1e-16)), axis=-1)


def compute_stereo_spatial_features(audio):
    x = audio.float()
    left, right = x.unbind(-2)
    state = compute_spatial_state_torch(x)
    el, er = left.square().mean(-1), right.square().mean(-1)
    ild = (10 / 24 * torch.log10(er.clamp_min(1e-16) / el.clamp_min(1e-16))).clamp(-1, 1)
    cross = (left * right).mean(-1)
    corr = cross / (el.sqrt() * er.sqrt()).clamp_min(1e-16)
    mid_ratio = .5 + cross / (el + er).clamp_min(1e-16)
    # Non-overlapping 512-sample frames; edges at 250 Hz and 2 kHz for 16 kHz input.
    padded = F.pad(x, (0, -x.shape[-1] % 512))
    spec = torch.fft.rfft(padded.unflatten(-1, (-1, 512)))
    balances, sides = [], []
    for band in (slice(0, 8), slice(8, 64), slice(64, None)):
        l, r = spec[..., band].unbind(-3)
        a, b = l.abs().square().mean((-1, -2)), r.abs().square().mean((-1, -2))
        m = (l + r).abs().square().mean((-1, -2)).sqrt()
        s = (l - r).abs().square().mean((-1, -2)).sqrt()
        balances.append((b - a) / (b + a).clamp_min(1e-16))
        sides.append(s / (m + s).clamp_min(1e-16))
    return torch.stack((state[..., 0], ild, state[..., 1], corr, *balances, *sides,
                        mid_ratio, (el + er > 1e-12).float()), -1).clamp(-1, 1)


def apply_spatial_guardrail_torch(intent, correction, active_mask):
    """Suppress automatic bass widening; pass explicit bass width requests through."""
    pan, width_delta = correction.unbind(-1)
    bass = torch.arange(4, device=intent.device) == 2
    width_delta = torch.where(bass, width_delta.clamp_max(0), width_delta)
    delta = (intent + torch.stack((pan, width_delta), -1)).clamp(-1, 1)
    delta = delta * active_mask.unsqueeze(-1)
    return torch.stack((delta[..., 0], 1 + delta[..., 1]), -1)


def compute_pan_target_torch(intent, state, ref_mean, active_mask, gamma=DEFAULT_AUTO_SPATIAL_GAMMA):
    correction = gamma * (ref_mean - state) * state.new_tensor([1., 2.])
    return apply_spatial_guardrail_torch(intent, correction, active_mask)
