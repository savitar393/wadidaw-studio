"""End-to-end multimodal gain staging inference pipeline (16 kHz model -> 44.1 kHz stereo mix).

Supports:
- Production `EncoderProbeModel` checkpoints (`ast`, `cnn_scratch`, `mert`, `beats` + IndoBERT)
  consuming 16 kHz mono waveforms `(1, 4, 128000)`.
- Legacy `M1`-`M5` checkpoints (`wadidaw.models.fusion`) for backward compatibility.
- Deterministic DSP + Indonesian rule-based prompt parser fallback when no checkpoint is loaded.
- Automatic active-window or multi-window analysis for full-length songs (> 8 seconds).
- Uniform headroom Safety Peak Limiter (`-1.0 dBFS` default) preserving relative stem balance.
"""

from __future__ import annotations

import threading
import time
from math import gcd
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from wadidaw.data.features import (
    ACTIVE_THRESHOLD_DB,
    EXCERPT_DURATION_SEC,
    GAIN_MAX_DB,
    GAIN_MIN_DB,
    SAMPLE_RATE_RAW,
    active_stem_mask,
    compute_gain_targets,
    extract_logmel_stems,
    measure_loudness_db,
    normalize_logmel_for_model,
    resample_to_16k_mono,
)
from wadidaw.data.musdb import ROOT, render_gain_staged_mix
from wadidaw.data.openl3_features import OPENL3_FRAMES, extract_openl3_embeddings
from wadidaw.data.prompts import STEM_NAMES, parse_prompt_to_balance
from wadidaw.models.encoder_probe import (
    is_encoder_probe_payload,
    load_encoder_probe_checkpoint,
)
from wadidaw.models.fusion import build_model


CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
PRODUCTION_CHECKPOINT_DIR = ROOT / "outputs" / "production"

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, int, str], tuple[torch.nn.Module, dict[str, Any]]] = {}


def clear_model_cache() -> None:
    """Release all cached models from memory."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def load_trained_model(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    use_cache: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a trained multimodal gain staging checkpoint onto `device` (CPU-safe, cached)."""
    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device_str = str(torch.device(device))
    mtime_ns = path.stat().st_mtime_ns
    cache_key = (str(path), mtime_ns, device_str)

    if use_cache:
        with _MODEL_CACHE_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None:
                return cached

    raw_payload = torch.load(path, map_location="cpu", weights_only=False)
    if is_encoder_probe_payload(raw_payload):
        model, payload = load_encoder_probe_checkpoint(path, device=device)
        meta = dict(payload)
        meta.setdefault("checkpoint_format", "encoder_probe")
        meta.setdefault("model_name", f"encoder_probe_{payload['encoder']}")
    else:
        model_name = str(raw_payload.get("model_name", "m3"))
        text_backend = str(raw_payload.get("text_backend", "subword"))
        model_kwargs = dict(raw_payload.get("model_kwargs") or {})
        model = build_model(model_name, text_backend=text_backend, **model_kwargs).to(device)
        model.load_state_dict(raw_payload["model_state_dict"])
        model.eval()
        meta = dict(raw_payload)
        meta.setdefault("checkpoint_format", "legacy_fusion")
        meta.setdefault("model_name", model_name)

    if use_cache:
        with _MODEL_CACHE_LOCK:
            # Keep cache bounded to avoid holding multiple large Transformer models in RAM
            if len(_MODEL_CACHE) >= 2:
                _MODEL_CACHE.clear()
            _MODEL_CACHE[cache_key] = (model, meta)

    return model, meta


def _resample_stereo_array(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    divisor = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // divisor
    down = int(orig_sr) // divisor
    left = resample_poly(audio[:, 0], up=up, down=down)
    right = resample_poly(audio[:, 1], up=up, down=down)
    return np.column_stack((left, right)).astype(np.float32)


def load_stem_waveforms(
    stem_sources: Mapping[str, Path | str | np.ndarray | Any],
    max_duration_sec: float | None = None,
    allow_resample_mismatch: bool = True,
) -> tuple[dict[str, np.ndarray], int]:
    """Load and frame-align 4 stems (`vocals`, `drums`, `bass`, `other`) as `(frames, 2)` float32 arrays."""
    raw_loaded: dict[str, tuple[np.ndarray, int]] = {}
    sample_rates: list[int] = []

    for name in STEM_NAMES:
        if name not in stem_sources:
            raise ValueError(f"Missing required stem: '{name}'.")
        src = stem_sources[name]
        if isinstance(src, np.ndarray):
            arr = np.asarray(src, dtype=np.float32)
            sr = sample_rates[0] if sample_rates else SAMPLE_RATE_RAW
        else:
            if hasattr(src, "seek"):
                src.seek(0)
            arr, sr = sf.read(src, dtype="float32", always_2d=True)

        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Stem '{name}' must have 1 or 2 channels, got shape {arr.shape}.")

        if not np.isfinite(arr).all():
            raise ValueError(f"Stem '{name}' contains non-finite audio samples.")

        sr_int = int(sr)
        sample_rates.append(sr_int)
        raw_loaded[name] = (arr.astype(np.float32, copy=False), sr_int)

    unique_srs = sorted(set(sample_rates))
    if len(unique_srs) > 1 and not allow_resample_mismatch:
        raise ValueError(f"Sample rate mismatch across stems: {unique_srs} Hz.")

    target_sr = max(unique_srs)
    loaded: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        arr, sr_int = raw_loaded[name]
        loaded[name] = _resample_stereo_array(arr, sr_int, target_sr)

    min_frames = min(len(a) for a in loaded.values())
    if max_duration_sec is not None and max_duration_sec > 0:
        min_frames = min(min_frames, int(round(max_duration_sec * target_sr)))

    if min_frames < 2:
        raise ValueError("Stem audio is too short (< 2 frames).")

    for name in STEM_NAMES:
        loaded[name] = loaded[name][:min_frames]

    return loaded, target_sr


def select_analysis_windows(
    stems_stereo: Mapping[str, np.ndarray],
    sample_rate: int,
    *,
    analysis_mode: str = "auto_active",
    analysis_start_sec: float = 0.0,
    analysis_end_sec: float | None = None,
    analysis_intervals_sec: Sequence[tuple[float, float]] | None = None,
    duration_sec: float = EXCERPT_DURATION_SEC,
    active_threshold_db: float = ACTIVE_THRESHOLD_DB,
) -> list[int]:
    """Choose 1 or more 8-second start frame indices for gain analysis.

    Supported modes:
    - ``auto_active``: single most-active 8-second window across the full song.
    - ``full_sliding``: non-overlapping 8-second windows covering all active parts of the full song.
    - ``manual``: 1 or more 8-second windows covering `[analysis_start_sec, analysis_end_sec]`
      or multiple disjoint intervals provided via `analysis_intervals_sec`.
    """
    total_frames = len(stems_stereo["vocals"])
    win_frames = int(round(duration_sec * sample_rate))
    max_start = max(0, total_frames - win_frames)

    if max_start == 0:
        return [0]

    if analysis_mode == "manual":
        min_tail_gap = int(round(2.0 * sample_rate))

        def _tile_span(s_sec: float, e_sec: float | None) -> list[int]:
            start = min(max(0, int(round(s_sec * sample_rate))), max_start)
            if e_sec is None:
                return [start]
            end_frame = min(total_frames, max(start + win_frames, int(round(e_sec * sample_rate))))
            last_start = min(max_start, max(start, end_frame - win_frames))
            if last_start <= start:
                return [start]
            wins = list(range(start, last_start + 1, win_frames))
            if last_start - wins[-1] >= min_tail_gap:
                wins.append(last_start)
            return wins

        if analysis_intervals_sec:
            collected: list[int] = []
            seen: set[int] = set()
            for s_sec, e_sec in sorted(analysis_intervals_sec, key=lambda pair: (float(pair[0]), float(pair[1]))):
                for frame_idx in _tile_span(float(s_sec), float(e_sec)):
                    if frame_idx not in seen:
                        seen.add(frame_idx)
                        collected.append(frame_idx)
            return sorted(collected) if collected else [0]

        return _tile_span(analysis_start_sec, analysis_end_sec)

    def _window_loudness_matrix(starts_arr: np.ndarray) -> np.ndarray:
        cols = []
        for name in STEM_NAMES:
            mono = stems_stereo[name].mean(axis=1, dtype=np.float64)
            cs = np.concatenate(([0.0], np.cumsum(np.square(mono))))
            mean_sq = (cs[starts_arr + win_frames] - cs[starts_arr]) / float(win_frames)
            cols.append(10.0 * np.log10(np.maximum(mean_sq, 1e-10)))
        return np.stack(cols, axis=1)

    if analysis_mode == "full_sliding":
        starts_list = list(range(0, max_start + 1, win_frames))
        min_tail_gap = int(round(2.0 * sample_rate))
        if max_start - starts_list[-1] >= min_tail_gap:
            starts_list.append(max_start)
        starts_arr = np.asarray(starts_list, dtype=np.int64)
        loudness_mat = _window_loudness_matrix(starts_arr)
        active_any = (loudness_mat > float(active_threshold_db)).any(axis=1)
        active_starts = [int(s) for s, ok in zip(starts_arr, active_any) if ok]
        return active_starts if active_starts else [0]

    if analysis_mode == "auto_active":
        stride_frames = max(1, int(round(2.0 * sample_rate)))
        starts = np.arange(0, max_start + 1, stride_frames, dtype=np.int64)
        if starts[-1] != max_start:
            starts = np.append(starts, max_start)

        loudness_mat = _window_loudness_matrix(starts)
        active_mat = loudness_mat > float(active_threshold_db)
        active_counts = active_mat.sum(axis=1)
        min_active_db = np.array(
            [
                float(np.min(loudness_mat[i, active_mat[i]])) if active_counts[i] > 0 else -100.0
                for i in range(len(starts))
            ],
            dtype=np.float64,
        )
        mean_db = loudness_mat.mean(axis=1)
        best_idx = max(
            range(len(starts)),
            key=lambda i: (int(active_counts[i]), float(min_active_db[i]), float(mean_db[i])),
        )
        return [int(starts[best_idx])]

    raise ValueError(
        f"Unsupported analysis_mode: {analysis_mode!r}. Expected 'auto_active', 'full_sliding', or 'manual'."
    )


def apply_headroom_limiter(
    mix: np.ndarray,
    target_peak_dbfs: float = -1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply uniform headroom attenuation so peaks stay at or below `target_peak_dbfs`.

    Uniform scaling preserves exact relative stem balance while preventing 16-bit WAV hard clipping.
    """
    arr = np.asarray(mix, dtype=np.float32)
    abs_raw = np.abs(arr)
    raw_peak_linear = float(np.max(abs_raw)) if abs_raw.size > 0 else 0.0
    raw_peak_dbfs = float(20.0 * np.log10(max(raw_peak_linear, 1e-12)))
    raw_clipping_rate = float(np.mean(abs_raw > 1.0)) if abs_raw.size > 0 else 0.0

    ceiling_linear = float(10.0 ** (float(target_peak_dbfs) / 20.0))
    if raw_peak_linear > ceiling_linear and raw_peak_linear > 0.0:
        scale = ceiling_linear / raw_peak_linear
        limited = (arr * scale).astype(np.float32)
        gr_db = float(20.0 * np.log10(scale))  # negative dB attenuation
        applied = True
    else:
        limited = arr.copy()
        gr_db = 0.0
        applied = False

    abs_out = np.abs(limited)
    peak_linear = float(np.max(abs_out)) if abs_out.size > 0 else 0.0
    peak_dbfs = float(20.0 * np.log10(max(peak_linear, 1e-12)))
    clipping_rate = float(np.mean(abs_out > 1.0)) if abs_out.size > 0 else 0.0

    return limited, {
        "peak_linear": round(peak_linear, 6),
        "peak_dbfs": round(peak_dbfs, 4),
        "clipping_rate": round(clipping_rate, 6),
        "raw_peak_dbfs": round(raw_peak_dbfs, 4),
        "raw_clipping_rate": round(raw_clipping_rate, 6),
        "limiter_applied": applied,
        "limiter_gain_reduction_db": round(gr_db, 4),
    }


def rerender_stems_with_gains(
    stems_stereo: Mapping[str, np.ndarray],
    gains_db: Mapping[str, float] | np.ndarray,
    active_mask: Mapping[str, bool] | np.ndarray | None = None,
    *,
    enable_limiter: bool = True,
    target_peak_dbfs: float = -1.0,
) -> dict[str, Any]:
    """Render 4 stereo stems with explicit gains and optional Safety Peak Limiter."""
    if isinstance(gains_db, Mapping):
        gains_vec = np.array([float(gains_db[s]) for s in STEM_NAMES], dtype=np.float32)
    else:
        gains_vec = np.asarray(gains_db, dtype=np.float32)
    gains_vec = np.clip(gains_vec, GAIN_MIN_DB, GAIN_MAX_DB)

    if active_mask is None:
        mask_arr = None
    elif isinstance(active_mask, Mapping):
        mask_arr = np.array([bool(active_mask[s]) for s in STEM_NAMES], dtype=bool)
    else:
        mask_arr = np.asarray(active_mask, dtype=bool)

    rendered = render_gain_staged_mix(
        stems_stereo=dict(stems_stereo),
        gains_db=gains_vec,
        active_mask=mask_arr,
        pans=np.zeros(4, dtype=np.float32),
    )
    mix = rendered["mix"]
    if enable_limiter:
        mix, metrics = apply_headroom_limiter(mix, target_peak_dbfs=target_peak_dbfs)
    else:
        base_m = rendered["metrics"]
        metrics = {
            "peak_linear": float(base_m["peak_linear"]),
            "peak_dbfs": float(base_m["peak_dbfs"]),
            "clipping_rate": float(base_m["clipping_rate"]),
            "raw_peak_dbfs": float(base_m["peak_dbfs"]),
            "raw_clipping_rate": float(base_m["clipping_rate"]),
            "limiter_applied": False,
            "limiter_gain_reduction_db": 0.0,
        }

    return {
        "gains_db": rendered["effective_gains_db"],
        "mix": mix,
        "metrics": metrics,
    }


def _infer_single_window(
    stems_stereo_window: Mapping[str, np.ndarray],
    sr: int,
    prompt: str,
    model: torch.nn.Module | None,
    device: torch.device | str,
    *,
    cached_raw_r: torch.Tensor | None = None,
) -> dict[str, Any]:
    from wadidaw.models.encoder_probe import EncoderProbeModel, compute_level_features

    stems_16k = [resample_to_16k_mono(stems_stereo_window[name], orig_sr=sr) for name in STEM_NAMES]
    stems_16k_arr = np.stack(stems_16k, axis=0)  # (4, 128000)
    loudness_dsp = measure_loudness_db(stems_16k_arr)
    mask_np = active_stem_mask(loudness_dsp, threshold_db=ACTIVE_THRESHOLD_DB)

    loudness_pred_vec = None
    balance_pred_vec = None
    pans_vec = np.zeros(4, dtype=np.float32)

    if model is not None:
        dev = torch.device(device)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(device=dev)
        audio_key = getattr(model, "audio_input_key", "audio")

        if isinstance(model, EncoderProbeModel) and cached_raw_r is not None:
            # Fast multi-window path: reuse precomputed IndoBERT raw_r, run audio encoder once per window
            audio_tensor = torch.from_numpy(stems_16k_arr).unsqueeze(0).to(device=dev, dtype=torch.float32)
            mask_f = mask_tensor.to(dtype=torch.float32)
            count = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            l_pred = torch.zeros((1, 4), device=dev)
            if model.mode != "text_only" and model.encoder is not None:
                level = compute_level_features(audio_tensor)
                tokens = model.encoder(audio_tensor)
                h = model.enc_proj(tokens) + model.stem_embedding + model.level_mlp(level).unsqueeze(2)
                l_pred = model.loudness_head(model.stem_norm(h.mean(dim=2))).squeeze(-1)
            l_ref = (l_pred * mask_f).sum(dim=1, keepdim=True) / count
            r_pred = (cached_raw_r - (cached_raw_r * mask_f).sum(dim=1, keepdim=True) / count) * mask_f
            g_pred = ((l_ref + r_pred - l_pred) * mask_f).clamp(GAIN_MIN_DB, GAIN_MAX_DB)
            gains_vec = g_pred.float().squeeze(0).detach().cpu().numpy().astype(np.float32)
            loudness_pred_vec = l_pred.float().squeeze(0).detach().cpu().numpy().astype(np.float32)
            balance_pred_vec = r_pred.float().squeeze(0).detach().cpu().numpy().astype(np.float32)
        else:
            if audio_key == "waveform":
                audio_tensor = torch.from_numpy(stems_16k_arr).unsqueeze(0).to(device=dev, dtype=torch.float32)
            elif audio_key == "openl3":
                target_frames = int(
                    getattr(getattr(model, "audio_tokenizer", None), "n_temporal_tokens", OPENL3_FRAMES)
                )
                openl3_arr = extract_openl3_embeddings(
                    stems_stereo=dict(stems_stereo_window),
                    orig_sr=sr,
                    target_frames=target_frames,
                )
                audio_tensor = torch.from_numpy(openl3_arr).unsqueeze(0).to(device=dev, dtype=torch.float32)
            else:
                logmel_db = extract_logmel_stems(stems_16k_arr)
                audio_norm = normalize_logmel_for_model(logmel_db)
                audio_tensor = torch.from_numpy(audio_norm).unsqueeze(0).to(device=dev, dtype=torch.float32)

            outputs = model(audio_tensor, [prompt], active_mask=mask_tensor, clamp_output=True)
            gains_vec = outputs["gains_pred"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            if "pans_pred" in outputs:
                pans_vec = outputs["pans_pred"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            if "loudness_pred" in outputs:
                loudness_pred_vec = outputs["loudness_pred"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            if "balance_pred" in outputs:
                balance_pred_vec = outputs["balance_pred"].squeeze(0).detach().cpu().numpy().astype(np.float32)
    else:
        parsed_prompt = parse_prompt_to_balance(prompt)
        targets = compute_gain_targets(
            loudness_raw_db=loudness_dsp,
            balance_target_db=parsed_prompt["balance_target"],
            g0_db=np.zeros(4, dtype=np.float32),
        )
        gains_vec = np.asarray(targets["gains_db"], dtype=np.float32)
        balance_pred_vec = np.asarray(targets["balance_target"], dtype=np.float32)

    return {
        "loudness_dsp": loudness_dsp,
        "mask": mask_np,
        "gains": gains_vec,
        "pans": pans_vec,
        "loudness_pred": loudness_pred_vec,
        "balance_pred": balance_pred_vec,
    }


@torch.no_grad()
def predict_and_render_mix(
    stem_sources: Mapping[str, Path | str | np.ndarray | Any],
    prompt: str,
    checkpoint_path: Path | str | None = None,
    device: torch.device | str = "cpu",
    analysis_start_sec: float = 0.0,
    max_render_duration_sec: float | None = None,
    *,
    analysis_mode: str | None = None,
    analysis_end_sec: float | None = None,
    analysis_intervals_sec: Sequence[tuple[float, float]] | None = None,
    enable_limiter: bool = False,
    target_peak_dbfs: float = -1.0,
    include_original_mix: bool = False,
) -> dict[str, Any]:
    """Run multimodal gain staging inference and render the stereo mix.

    Note: `enable_limiter` defaults to `False` on the low-level function to preserve exact
    backward compatibility with unit tests, while the FastAPI layer defaults it to `True`.
    """
    from wadidaw.models.encoder_probe import EncoderProbeModel

    t0 = time.perf_counter()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt teks Bahasa Indonesia tidak boleh kosong.")

    stems_full, sr = load_stem_waveforms(stem_sources, max_duration_sec=None)
    full_frames = len(stems_full["vocals"])
    win_frames = int(round(EXCERPT_DURATION_SEC * sr))

    # Only fall back to manual when analysis_mode is omitted (None) and caller gave analysis_start_sec > 0.
    # Explicit `analysis_mode="auto_active"` is NEVER silently overridden to manual!
    if analysis_mode is None:
        effective_mode = "manual" if analysis_start_sec > 0.0 else "auto_active"
    else:
        effective_mode = analysis_mode

    window_starts = select_analysis_windows(
        stems_full,
        sr,
        analysis_mode=effective_mode,
        analysis_start_sec=analysis_start_sec,
        analysis_end_sec=analysis_end_sec,
        analysis_intervals_sec=analysis_intervals_sec,
    )

    # Slice render preview window around the first active analysis segment when max_render_duration_sec is capped
    if max_render_duration_sec is not None and max_render_duration_sec > 0:
        render_frames = min(full_frames, int(round(max_render_duration_sec * sr)))
        if render_frames < full_frames:
            render_start = min(window_starts[0], max(0, full_frames - render_frames))
            stems_stereo = {
                name: stems_full[name][render_start : render_start + render_frames]
                for name in STEM_NAMES
            }
        else:
            stems_stereo = stems_full
    else:
        stems_stereo = stems_full
    total_frames = len(stems_stereo["vocals"])

    model: torch.nn.Module | None = None
    model_used = "dsp_prompt_fallback"
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        model, payload = load_trained_model(checkpoint_path, device=device)
        model_used = str(payload.get("model_name", "m3"))

    # Precompute IndoBERT text branch once when evaluating > 1 window on EncoderProbeModel
    cached_raw_r: torch.Tensor | None = None
    if (
        isinstance(model, EncoderProbeModel)
        and model.mode != "audio_only"
        and model.text_branch is not None
        and len(window_starts) > 1
    ):
        cached_raw_r = model.text_branch([prompt], torch.device(device))

    window_results = []
    for start_frame in window_starts:
        win_slice = {name: stems_full[name][start_frame : start_frame + win_frames] for name in STEM_NAMES}
        window_results.append(
            _infer_single_window(win_slice, sr, prompt, model, device, cached_raw_r=cached_raw_r)
        )

    # Aggregate predictions across selected windows (per-stem active-window mean)
    masks = np.stack([w["mask"] for w in window_results], axis=0)  # (W, 4)
    mask_np = np.any(masks, axis=0)

    loudness_dsp = np.zeros(4, dtype=np.float32)
    gains_vec = np.zeros(4, dtype=np.float32)
    pans_vec = np.zeros(4, dtype=np.float32)
    has_l_pred = all(w["loudness_pred"] is not None for w in window_results)
    has_r_pred = all(w["balance_pred"] is not None for w in window_results)
    l_pred_vec = np.zeros(4, dtype=np.float32)
    r_pred_vec = np.zeros(4, dtype=np.float32)

    for stem_idx in range(4):
        active_ws = [w for w in window_results if w["mask"][stem_idx]]
        if active_ws:
            loudness_dsp[stem_idx] = float(np.mean([w["loudness_dsp"][stem_idx] for w in active_ws]))
            gains_vec[stem_idx] = float(np.mean([w["gains"][stem_idx] for w in active_ws]))
            pans_vec[stem_idx] = float(np.mean([w["pans"][stem_idx] for w in active_ws]))
            if has_l_pred:
                l_pred_vec[stem_idx] = float(np.mean([w["loudness_pred"][stem_idx] for w in active_ws]))
            if has_r_pred:
                r_pred_vec[stem_idx] = float(np.mean([w["balance_pred"][stem_idx] for w in active_ws]))
        else:
            loudness_dsp[stem_idx] = float(np.mean([w["loudness_dsp"][stem_idx] for w in window_results]))

    gains_vec = np.clip(gains_vec, GAIN_MIN_DB, GAIN_MAX_DB)
    loudness_pred_dict = (
        {name: round(float(l_pred_vec[i]), 2) for i, name in enumerate(STEM_NAMES)} if has_l_pred else None
    )
    balance_pred_dict = (
        {name: round(float(r_pred_vec[i]), 2) for i, name in enumerate(STEM_NAMES)} if has_r_pred else None
    )

    render_result = render_gain_staged_mix(
        stems_stereo=stems_stereo,
        gains_db=gains_vec,
        active_mask=mask_np,
        pans=pans_vec,
    )
    mix = render_result["mix"]
    if enable_limiter:
        mix, metrics = apply_headroom_limiter(mix, target_peak_dbfs=target_peak_dbfs)
    else:
        base_m = render_result["metrics"]
        metrics = {
            "peak_linear": float(base_m["peak_linear"]),
            "peak_dbfs": float(base_m["peak_dbfs"]),
            "clipping_rate": float(base_m["clipping_rate"]),
            "raw_peak_dbfs": float(base_m["peak_dbfs"]),
            "raw_clipping_rate": float(base_m["clipping_rate"]),
            "limiter_applied": False,
            "limiter_gain_reduction_db": 0.0,
        }

    result: dict[str, Any] = {
        "model_used": model_used,
        "prompt": prompt,
        "gains_db": render_result["effective_gains_db"],
        "pans": render_result.get("effective_pans", {}),
        "loudness_measured_db": {name: round(float(loudness_dsp[i]), 2) for i, name in enumerate(STEM_NAMES)},
        "loudness_pred_db": loudness_pred_dict,
        "balance_pred_db": balance_pred_dict,
        "active_mask": {name: bool(mask_np[i]) for i, name in enumerate(STEM_NAMES)},
        "analysis_mode": effective_mode,
        "analysis_windows_sec": [round(s / float(sr), 2) for s in window_starts],
        "mix": mix,
        "sample_rate": sr,
        "duration_sec": round(total_frames / float(sr), 3),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "metrics": metrics,
        "stems_stereo": stems_stereo,
    }

    if include_original_mix:
        orig_render = render_gain_staged_mix(
            stems_stereo=stems_stereo,
            gains_db=np.zeros(4, dtype=np.float32),
            active_mask=mask_np,
            pans=np.zeros(4, dtype=np.float32),
        )
        orig_mix = orig_render["mix"]
        if enable_limiter:
            orig_mix, orig_metrics = apply_headroom_limiter(orig_mix, target_peak_dbfs=target_peak_dbfs)
        else:
            orig_metrics = orig_render["metrics"]
        result["original_mix"] = orig_mix
        result["original_metrics"] = orig_metrics

    return result
