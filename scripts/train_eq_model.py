"""Training and evaluation script for Stage 2 Text-Guided 3-Band EQ v2 (`EQProbeModel`).

Implements the combined well-posed EQ v2 formulation (Solution 1 + Solution 2):
- Computes per-stem studio spectral reference statistics `(ref_mean, ref_std)` STRICTLY from
  the `train` split (80 train songs, zero data leakage).
- Uses dynamic GPU-vectorized 3-band RBJ perturbations (`e0_db`) purely as audio data
  augmentation, then measures the exact observable 3-band profile `B_true` of the perturbed
  input audio (eliminating the ill-posed unobservable target noise from v1).
- Trains `EQProbeModel` with clean high-SNR supervision (`lambda_tau=1.0`, `lambda_band=0.5`,
  `lambda_spec=0.15`) and a differentiable spectral safety guardrail (`guardrail_sigma=2.5`).
- Supports pluggable audio encoders (`spectral_cnn`, `clap_htsat`, `ast`), `--resume`,
  auto-OOM retry, Drive backup sync, and isolated output under `outputs/eq_v2/<encoder>/`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from wadidaw.data.eq_prompts import (
    EQHoldoutGuard,
    build_eq_split_records,
    compute_eq_targets,
    generate_compositional_train_eq_prompt,
    generate_human_eq_test_prompts,
    parse_prompt_to_eq_db,
    sample_valid_e0_db,
)
from wadidaw.data.features import BAND_EDGES_HZ, SAMPLE_RATE_MODEL
from wadidaw.data.musdb import ROOT
from wadidaw.data.prompts import STEM_NAMES
from wadidaw.dsp_eq import (
    DEFAULT_AUTO_TONE_GAMMA,
    DEFAULT_GUARDRAIL_SIGMA,
    EQ_BAND_NAMES,
    MIN_REF_STD_DB,
    N_EQ_BANDS,
    apply_3band_eq_fft_torch,
    center_eq_bands_np,
    compute_3band_eq_transfer_torch,
    compute_3band_profile_np,
    compute_3band_profile_torch,
    compute_eq_v2_target_torch,
)
from wadidaw.models.eq_probe import (
    DEFAULT_CLAP_MODEL,
    DEFAULT_EQ_PROBE_CONFIG,
    EQProbeModel,
    compute_eq_loss,
    export_eq_hf_assets,
)
from scripts.train_production_ast import (
    DEFAULT_FULL_MANIFEST_DIR,
    DEFAULT_PROMPTS_DIR,
    DEFAULT_WAVEFORM_DIR,
    _build_warmup_cosine_scheduler,
    ensure_prompts_full_manifests,
    load_manifest_records,
    seed_everything,
    waveform_path_for,
)


DEFAULT_EQ_OUT_ROOT = ROOT / "outputs" / "eq_v2"
DEFAULT_EQ_MANIFEST_DIR = ROOT / "data" / "cache" / "eq_prompts_v2"
EQ_PROTOCOL_VERSION = "eq_3band_stage1_v2"


def ensure_eq_manifests(
    *,
    prompts_dir: Path = DEFAULT_PROMPTS_DIR,
    full_manifest_dir: Path = DEFAULT_FULL_MANIFEST_DIR,
    eq_manifest_dir: Path = DEFAULT_EQ_MANIFEST_DIR,
    seed: int = 2026,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Build or load leak-free EQ v2 split manifests inheriting exact 80/20/50 song splits."""
    eq_manifest_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": eq_manifest_dir / "train_eq_samples.json",
        "validation": eq_manifest_dir / "validation_eq_samples.json",
        "test_synthetic": eq_manifest_dir / "test_synthetic_eq_samples.json",
        "test_human": eq_manifest_dir / "test_human_eq_samples.json",
    }
    if not overwrite and all(p.is_file() for p in paths.values()):
        return paths

    base_paths = ensure_prompts_full_manifests(prompts_dir=prompts_dir, full_dir=full_manifest_dir)
    train_base = load_manifest_records(base_paths["train"])
    val_base = load_manifest_records(base_paths["validation"])
    test_synth_base = load_manifest_records(base_paths["test_synthetic"])

    splits_data = {
        "train": build_eq_split_records(train_base, "train", seed=seed + 11),
        "validation": build_eq_split_records(val_base, "validation", seed=seed + 23),
        "test_synthetic": build_eq_split_records(test_synth_base, "test_synthetic", seed=seed + 37),
        "test_human": build_eq_split_records(
            test_synth_base,
            "test_human_eq",
            seed=seed + 53,
            human_prompts=generate_human_eq_test_prompts(),
        ),
    }

    for key, rows in splits_data.items():
        target = paths[key]
        tmp = target.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    return paths


def compute_train_reference_stats(
    train_records: Sequence[Mapping[str, Any]],
    waveform_dir: Path,
    *,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-stem studio 3-band spectral `(mean, std)` strictly over unique `train` excerpts."""
    per_stem_profiles: list[list[np.ndarray]] = [[] for _ in range(4)]
    seen_aps: set[str] = set()

    for rec in train_records:
        ap = str(rec["audio_path"])
        if ap in seen_aps:
            continue
        seen_aps.add(ap)
        wf = np.load(waveform_path_for(ap, waveform_dir)).astype(np.float32)
        mask = np.asarray(rec.get("active_mask", [True] * 4), dtype=bool)
        prof = compute_3band_profile_np(wf, sample_rate=sample_rate)  # (4, 3)
        for s_idx in range(4):
            if mask[s_idx]:
                per_stem_profiles[s_idx].append(prof[s_idx])

    ref_mean = np.zeros((4, N_EQ_BANDS), dtype=np.float32)
    ref_std = np.full((4, N_EQ_BANDS), 4.0, dtype=np.float32)
    for s_idx in range(4):
        if per_stem_profiles[s_idx]:
            stacked = np.stack(per_stem_profiles[s_idx], axis=0)
            ref_mean[s_idx] = center_eq_bands_np(np.mean(stacked, axis=0))
            ref_std[s_idx] = np.maximum(np.std(stacked, axis=0), MIN_REF_STD_DB).astype(np.float32)
    return ref_mean, ref_std


class EQWaveformDataset(Dataset):
    """Clean 16 kHz stem waveform + Indonesian EQ prompt dataset with dynamic augmentation."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        waveform_cache_dir: Path,
        *,
        is_train: bool = False,
        preload_in_ram: bool = False,
        aug_prompt_prob: float = 0.0,
        dynamic_e0: bool = False,
        holdout_guard: EQHoldoutGuard | None = None,
        seed: int = 42,
    ) -> None:
        self.samples = list(records)
        self.waveform_cache_dir = Path(waveform_cache_dir)
        self.is_train = bool(is_train)
        self.aug_prompt_prob = float(aug_prompt_prob) if is_train else 0.0
        self.dynamic_e0 = bool(dynamic_e0 and is_train)
        self.holdout_guard = holdout_guard
        self.base_seed = int(seed)
        self.epoch = 0
        self._wf_cache: dict[str, np.ndarray] = {}
        if preload_in_ram:
            for rec in self.samples:
                ap = str(rec["audio_path"])
                if ap not in self._wf_cache:
                    self._wf_cache[ap] = np.load(waveform_path_for(ap, self.waveform_cache_dir))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.samples[index]
        ap = str(rec["audio_path"])
        mask = np.asarray(rec.get("active_mask", [True] * 4), dtype=bool)

        prompt = str(rec["prompt"])
        prompt_type = str(rec.get("prompt_type", "eq_only"))
        tau_target = np.asarray(rec["tau_target"], dtype=np.float32)
        e0_db = np.asarray(rec["e0_db"], dtype=np.float32)

        if self.is_train and (self.aug_prompt_prob > 0.0 or self.dynamic_e0):
            rng = np.random.default_rng(self.base_seed * 1_000_003 + self.epoch * 97_531 + index)
            augmented_prompt = False
            if self.aug_prompt_prob > 0.0 and float(rng.random()) < self.aug_prompt_prob:
                aug = generate_compositional_train_eq_prompt(rng, guard=self.holdout_guard)
                prompt = str(aug["prompt"])
                prompt_type = str(aug["prompt_type"])
                tau_target = np.asarray(aug["tau_target"], dtype=np.float32)
                augmented_prompt = True

            if self.dynamic_e0:
                e0_db = sample_valid_e0_db(mask, rng, tau_target=tau_target)
            if augmented_prompt or self.dynamic_e0:
                targets = compute_eq_targets(tau_target, e0_db, mask)
                tau_target = targets["tau_target"]
                e0_db = targets["e0_db"]

        wf_raw = self._wf_cache[ap] if ap in self._wf_cache else np.load(waveform_path_for(ap, self.waveform_cache_dir))
        return {
            "id": str(rec["id"]),
            "song": str(rec["song"]),
            "waveform_clean": torch.from_numpy(wf_raw.astype(np.float32, copy=False)),
            "prompt": prompt,
            "prompt_type": prompt_type,
            "tau_target": torch.from_numpy(tau_target),
            "e0_db": torch.from_numpy(e0_db),
            "active_mask": torch.from_numpy(mask),
        }


@torch.no_grad()
def evaluate_eq_model(
    model: EQProbeModel,
    loader: DataLoader,
    *,
    device: torch.device,
    auto_tone_gamma: float = DEFAULT_AUTO_TONE_GAMMA,
    guardrail_sigma: float = DEFAULT_GUARDRAIL_SIGMA,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> dict[str, Any]:
    """Evaluate `EQProbeModel` v2 transparently across EQ, prompt tau, audio band profile, and safety."""
    model.eval()
    ref_mean = model.ref_mean.to(device=device, dtype=torch.float32)
    ref_std = model.ref_std.to(device=device, dtype=torch.float32)

    eq_preds: list[np.ndarray] = []
    eq_trues: list[np.ndarray] = []
    eq_prompt_only_preds: list[np.ndarray] = []
    eq_prompt_only_trues: list[np.ndarray] = []
    tau_preds: list[np.ndarray] = []
    tau_trues: list[np.ndarray] = []
    band_preds: list[np.ndarray] = []
    band_trues: list[np.ndarray] = []
    guard_hits: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    prompt_types: list[str] = []
    lsd_values: list[float] = []

    for batch in loader:
        wf_clean = batch["waveform_clean"].to(device=device, dtype=torch.float32)
        e0_db = batch["e0_db"].to(device=device, dtype=torch.float32)
        tau_true = batch["tau_target"].to(device=device, dtype=torch.float32)
        mask = batch["active_mask"].to(device=device)
        m_3d = mask.float().unsqueeze(-1)

        audio_in = apply_3band_eq_fft_torch(wf_clean, e0_db, sample_rate=sample_rate)
        band_true = compute_3band_profile_torch(audio_in, sample_rate=sample_rate) * m_3d
        eq_true = compute_eq_v2_target_torch(
            tau_true,
            band_true,
            ref_mean,
            ref_std,
            active_mask=mask,
            auto_tone_gamma=auto_tone_gamma,
            guardrail_sigma=guardrail_sigma,
        )
        eq_true_prompt_only = compute_eq_v2_target_torch(
            tau_true,
            band_true,
            ref_mean,
            ref_std,
            active_mask=mask,
            auto_tone_gamma=0.0,
            guardrail_sigma=guardrail_sigma,
        )

        out = model(
            audio_in,
            batch["prompt"],
            active_mask=mask,
            auto_tone_gamma=auto_tone_gamma,
            guardrail_sigma=guardrail_sigma,
            clamp_output=True,
        )
        eq_pred = out["eq_pred"].float()
        eq_raw_pred = out["eq_raw_pred"].float()
        tau_pred = out["tau_pred"].float()
        band_pred = out["band_profile_pred"].float()

        # Also evaluate Prompt-Only mode (gamma=0.0, Solution 2) from the exact same forward predictions
        eq_pred_prompt_only = compute_eq_v2_target_torch(
            tau_pred,
            band_pred,
            ref_mean,
            ref_std,
            active_mask=mask,
            auto_tone_gamma=0.0,
            guardrail_sigma=guardrail_sigma,
        )

        n_samples = int(audio_in.shape[-1])
        spec_in = torch.fft.rfft(audio_in.float(), dim=-1)
        p_in = spec_in.real.pow(2) + spec_in.imag.pow(2)
        h_pred = compute_3band_eq_transfer_torch(eq_pred, n_samples=n_samples, sample_rate=sample_rate)
        h_true = compute_3band_eq_transfer_torch(eq_true, n_samples=n_samples, sample_rate=sample_rate)
        p_pred = p_in * (h_pred.real.pow(2) + h_pred.imag.pow(2))
        p_true = p_in * (h_true.real.pow(2) + h_true.imag.pow(2))
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate), device=device)

        b_pred = []
        b_true = []
        for idx in range(len(BAND_EDGES_HZ) - 1):
            lo, hi = BAND_EDGES_HZ[idx], BAND_EDGES_HZ[idx + 1]
            sel = (freqs >= lo) & (freqs < hi)
            b_pred.append(10.0 * torch.log10(p_pred[..., sel].mean(dim=-1).clamp_min(1e-12)))
            b_true.append(10.0 * torch.log10(p_true[..., sel].mean(dim=-1).clamp_min(1e-12)))
        e_pred_8 = torch.stack(b_pred, dim=-1)
        e_true_8 = torch.stack(b_true, dim=-1)
        per_sample_lsd = torch.sqrt(
            (((e_pred_8 - e_true_8).pow(2) * m_3d).sum(dim=(1, 2))) / (m_3d.sum(dim=(1, 2)) * 8.0).clamp_min(1.0)
        )
        lsd_values.extend(per_sample_lsd.detach().cpu().tolist())

        eq_preds.append(eq_pred.detach().cpu().numpy())
        eq_trues.append(eq_true.detach().cpu().numpy())
        eq_prompt_only_preds.append(eq_pred_prompt_only.detach().cpu().numpy())
        eq_prompt_only_trues.append(eq_true_prompt_only.detach().cpu().numpy())
        tau_preds.append(tau_pred.detach().cpu().numpy())
        tau_trues.append(tau_true.detach().cpu().numpy())
        band_preds.append(band_pred.detach().cpu().numpy())
        band_trues.append(band_true.detach().cpu().numpy())
        guard_hits.append(((eq_pred - eq_raw_pred).abs() > 0.05).detach().cpu().numpy())
        masks_list.append(mask.detach().cpu().numpy().astype(bool))
        prompt_types.extend([str(pt) for pt in batch["prompt_type"]])

    eq_p = np.concatenate(eq_preds, axis=0)
    eq_t = np.concatenate(eq_trues, axis=0)
    po_p = np.concatenate(eq_prompt_only_preds, axis=0)
    po_t = np.concatenate(eq_prompt_only_trues, axis=0)
    tau_p = np.concatenate(tau_preds, axis=0)
    tau_t = np.concatenate(tau_trues, axis=0)
    band_p = np.concatenate(band_preds, axis=0)
    band_t = np.concatenate(band_trues, axis=0)
    g_hits = np.concatenate(guard_hits, axis=0)
    masks = np.concatenate(masks_list, axis=0)
    mask_3d = np.broadcast_to(masks[:, :, None], eq_p.shape)

    err = eq_p - eq_t
    abs_err = np.abs(err)
    active_err = err[mask_3d]
    active_abs = abs_err[mask_3d]
    active_true = eq_t[mask_3d]

    eq_mae = float(np.mean(active_abs)) if active_abs.size else 0.0
    eq_rmse = float(np.sqrt(np.mean(np.square(active_err)))) if active_err.size else 0.0
    bias_db = float(np.mean(active_err)) if active_err.size else 0.0
    max_err = float(np.max(active_abs)) if active_abs.size else 0.0

    ss_res = float(np.sum(np.square(active_err)))
    ss_tot = float(np.sum(np.square(active_true - np.mean(active_true)))) if active_true.size else 0.0
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    sample_maes = [float(np.mean(abs_err[i][mask_3d[i]])) for i in range(len(eq_p)) if np.any(mask_3d[i])]
    success_1db = float(100.0 * np.mean(np.asarray(sample_maes) <= 1.0)) if sample_maes else 0.0

    prompt_only_mae = float(np.mean(np.abs(po_p - po_t)[mask_3d])) if np.any(mask_3d) else 0.0
    tau_mae = float(np.mean(np.abs(tau_p - tau_t)[mask_3d])) if np.any(mask_3d) else 0.0
    band_mae = float(np.mean(np.abs(band_p - band_t)[mask_3d])) if np.any(mask_3d) else 0.0
    guard_rate = float(100.0 * np.mean(g_hits[mask_3d])) if np.any(mask_3d) else 0.0

    mae_per_stem = {
        name: round(float(np.mean(abs_err[masks[:, s_idx], s_idx, :])), 4) if np.any(masks[:, s_idx]) else 0.0
        for s_idx, name in enumerate(STEM_NAMES)
    }
    mae_per_band = {
        b_name: round(float(np.mean(abs_err[:, :, b_idx][masks])), 4) if np.any(masks) else 0.0
        for b_idx, b_name in enumerate(EQ_BAND_NAMES)
    }

    eq_dir_mask = mask_3d & (np.abs(eq_t) >= 0.5)
    eq_dir_acc = (
        float(100.0 * np.mean(np.sign(eq_p[eq_dir_mask]) == np.sign(eq_t[eq_dir_mask])))
        if np.any(eq_dir_mask)
        else 0.0
    )

    tau_dir_mask = mask_3d & (np.abs(tau_t) >= 0.5)
    tau_dir_acc = (
        float(100.0 * np.mean(np.sign(tau_p[tau_dir_mask]) == np.sign(tau_t[tau_dir_mask])))
        if np.any(tau_dir_mask)
        else 0.0
    )

    neutral_idx = np.asarray([pt == "neutral_gain_only" for pt in prompt_types], dtype=bool)
    if np.any(neutral_idx):
        n_mask = mask_3d[neutral_idx]
        neutral_leakage = float(np.mean(np.abs(tau_p[neutral_idx][n_mask]))) if np.any(n_mask) else 0.0
    else:
        neutral_leakage = 0.0

    return {
        "sample_count": int(len(eq_p)),
        "eq_mae_db": round(eq_mae, 4),
        "eq_rmse_db": round(eq_rmse, 4),
        "prompt_only_eq_mae_db": round(prompt_only_mae, 4),
        "bias_db": round(bias_db, 4),
        "max_error_db": round(max_err, 4),
        "r2": round(r2, 4),
        "success_rate_1db": round(success_1db, 2),
        "tau_mae_db": round(tau_mae, 4),
        "band_profile_mae_db": round(band_mae, 4),
        "eq_direction_acc": round(eq_dir_acc, 2),
        "tau_direction_acc": round(tau_dir_acc, 2),
        "neutral_leakage_mae_db": round(neutral_leakage, 4),
        "guardrail_trigger_rate": round(guard_rate, 2),
        "spectral_lsd_db": round(float(np.mean(lsd_values)) if lsd_values else 0.0, 4),
        "mae_per_stem_db": mae_per_stem,
        "mae_per_band_db": mae_per_band,
    }


def evaluate_eq_rule_baseline(
    records: Sequence[Mapping[str, Any]],
    *,
    waveform_dir: Path | None = None,
    ref_mean: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
    auto_tone_gamma: float = DEFAULT_AUTO_TONE_GAMMA,
    guardrail_sigma: float = DEFAULT_GUARDRAIL_SIGMA,
) -> dict[str, Any]:
    """Evaluate deterministic Indonesian rule parser (`parse_prompt_to_eq_db`) on EQ v2 records.

    When `waveform_dir`, `ref_mean`, and `ref_std` are supplied, also measures exact end-to-end
    `eq_mae_db` pairing the rule parser with exact DSP `compute_3band_profile_torch` + guardrail.
    """
    if not records:
        return {}
    tau_preds = []
    tau_trues = []
    masks = []
    prompt_types = []
    for rec in records:
        parsed = parse_prompt_to_eq_db(str(rec["prompt"]))
        mask = np.asarray(rec.get("active_mask", [True] * 4), dtype=bool)
        tau_p = np.asarray(parsed["tau_target"], dtype=np.float32)
        tau_p[~mask] = 0.0
        tau_preds.append(tau_p)
        tau_trues.append(np.asarray(rec["tau_target"], dtype=np.float32))
        masks.append(mask)
        prompt_types.append(str(rec.get("prompt_type", "eq_only")))

    tau_p_arr = np.stack(tau_preds, axis=0)
    tau_t_arr = np.stack(tau_trues, axis=0)
    mask_arr = np.stack(masks, axis=0)
    mask_3d = np.broadcast_to(mask_arr[:, :, None], tau_p_arr.shape)

    tau_mae = float(np.mean(np.abs(tau_p_arr - tau_t_arr)[mask_3d]))
    tau_dir_mask = mask_3d & (np.abs(tau_t_arr) >= 0.5)
    tau_dir_acc = (
        float(100.0 * np.mean(np.sign(tau_p_arr[tau_dir_mask]) == np.sign(tau_t_arr[tau_dir_mask])))
        if np.any(tau_dir_mask)
        else 0.0
    )
    neutral_idx = np.asarray([pt == "neutral_gain_only" for pt in prompt_types], dtype=bool)
    neutral_leakage = (
        float(np.mean(np.abs(tau_p_arr[neutral_idx][mask_3d[neutral_idx]]))) if np.any(neutral_idx) else 0.0
    )

    out: dict[str, Any] = {
        "sample_count": int(len(records)),
        "tau_mae_db": round(tau_mae, 4),
        "tau_direction_acc": round(tau_dir_acc, 2),
        "neutral_leakage_mae_db": round(neutral_leakage, 4),
    }

    if waveform_dir is not None and ref_mean is not None and ref_std is not None:
        rm = torch.from_numpy(np.asarray(ref_mean, dtype=np.float32))
        rs = torch.from_numpy(np.asarray(ref_std, dtype=np.float32))
        wf_cache: dict[str, np.ndarray] = {}
        eq_abs_errs = []
        with torch.no_grad():
            for idx, rec in enumerate(records):
                ap = str(rec["audio_path"])
                if ap not in wf_cache:
                    wf_cache[ap] = np.load(waveform_path_for(ap, waveform_dir)).astype(np.float32)
                wf_t = torch.from_numpy(wf_cache[ap])
                e0_t = torch.tensor(rec["e0_db"], dtype=torch.float32)
                m_t = torch.from_numpy(mask_arr[idx])
                audio_in = apply_3band_eq_fft_torch(wf_t, e0_t, sample_rate=SAMPLE_RATE_MODEL)
                b_true = compute_3band_profile_torch(audio_in, sample_rate=SAMPLE_RATE_MODEL) * m_t.float().unsqueeze(-1)
                eq_t = compute_eq_v2_target_torch(
                    torch.from_numpy(tau_t_arr[idx]),
                    b_true,
                    rm,
                    rs,
                    active_mask=m_t,
                    auto_tone_gamma=auto_tone_gamma,
                    guardrail_sigma=guardrail_sigma,
                )
                eq_p = compute_eq_v2_target_torch(
                    torch.from_numpy(tau_p_arr[idx]),
                    b_true,
                    rm,
                    rs,
                    active_mask=m_t,
                    auto_tone_gamma=auto_tone_gamma,
                    guardrail_sigma=guardrail_sigma,
                )
                eq_abs_errs.append((eq_p - eq_t).abs()[m_t].numpy())
        out["eq_mae_db"] = round(float(np.mean(np.concatenate(eq_abs_errs, axis=0))), 4)
    else:
        out["eq_mae_db"] = round(tau_mae, 4)
    return out


def train_eq_model(
    *,
    encoder: str = "spectral_cnn",
    epochs: int = 12,
    patience: int = 4,
    seed: int = 42,
    batch_size: int | None = None,
    effective_batch: int = 16,
    lr_audio: float = 1e-4,
    lr_scratch: float = 1.5e-3,
    wd_audio: float = 1e-4,
    lr_text: float = 4e-5,
    wd_text: float = 1e-2,
    lr_head: float = 1e-3,
    wd_head: float = 1e-4,
    text_hidden: int = 256,
    dropout_audio: float = 0.1,
    dropout_text: float = 0.2,
    auto_tone_gamma: float = DEFAULT_AUTO_TONE_GAMMA,
    guardrail_sigma: float = DEFAULT_GUARDRAIL_SIGMA,
    lambda_band: float = 0.5,
    lambda_tau: float = 1.0,
    lambda_spec: float = 0.15,
    neutral_tau_weight: float = 1.5,
    warmup_ratio: float = 0.1,
    grad_clip: float = 1.0,
    aug_prompt_prob: float = 0.35,
    dynamic_e0: bool = True,
    use_amp: bool = True,
    preload_waveform: bool = True,
    num_workers: int = 2,
    waveform_dir: Path = DEFAULT_WAVEFORM_DIR,
    eq_manifest_dir: Path = DEFAULT_EQ_MANIFEST_DIR,
    out_dir: Path | None = None,
    drive_sync_dir: Path | None = None,
    resume: bool = False,
    max_samples: int | None = None,
    skip_test_eval: bool = False,
    load_pretrained_weights: bool = True,
    text_branch_override: nn.Module | None = None,
    custom_records: Mapping[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Train and evaluate `EQProbeModel` v2 (`spectral_cnn` / `clap_htsat` / `ast` + IndoBERT)."""
    seed_everything(seed)
    enc_key = str(encoder).strip().lower()
    if batch_size is None:
        batch_size = 16 if enc_key == "spectral_cnn" else 8

    target_out_dir = Path(out_dir) if out_dir is not None else (DEFAULT_EQ_OUT_ROOT / enc_key)
    target_out_dir.mkdir(parents=True, exist_ok=True)
    waveform_dir = Path(waveform_dir)

    if custom_records is not None:
        train_records = list(custom_records["train"])
        val_records = list(custom_records["validation"])
        test_human_records = list(custom_records.get("test_human", []))
        test_synth_records = list(custom_records.get("test_synthetic", []))
    else:
        mpaths = ensure_eq_manifests(eq_manifest_dir=eq_manifest_dir)
        train_records = load_manifest_records(mpaths["train"])
        val_records = load_manifest_records(mpaths["validation"])
        test_human_records = load_manifest_records(mpaths["test_human"])
        test_synth_records = load_manifest_records(mpaths["test_synthetic"])

    if max_samples is not None:
        train_records = train_records[: min(max_samples, len(train_records))]
        val_records = val_records[: min(max_samples, len(val_records))]
        test_human_records = test_human_records[: min(max_samples, len(test_human_records))]
        test_synth_records = test_synth_records[: min(max_samples, len(test_synth_records))]

    # Compute train-only per-stem studio reference statistics (zero val/test leakage)
    ref_mean_np, ref_std_np = compute_train_reference_stats(train_records, waveform_dir)
    ref_summary = {
        name: {
            "mean_db": [round(float(x), 3) for x in ref_mean_np[i]],
            "std_db": [round(float(x), 3) for x in ref_std_np[i]],
        }
        for i, name in enumerate(STEM_NAMES)
    }
    print(f"[eq_v2_ref] train-only studio 3-band reference: {json.dumps(ref_summary)}", flush=True)

    holdout_guard = (
        EQHoldoutGuard.from_records(
            train_records=train_records,
            holdout_record_groups=[val_records, test_human_records, test_synth_records],
        )
        if aug_prompt_prob > 0.0
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = bool(amp and amp_dtype == torch.float16)
    pin_mem = device.type == "cuda"
    accum = max(1, int(effective_batch) // int(batch_size))

    print(
        f"[eq_v2_setup] encoder={enc_key} | device={device} | amp={'ON(' + str(amp_dtype).split('.')[-1] + ')' if amp else 'OFF'} | "
        f"bs={batch_size} (eff={batch_size * accum}) | train={len(train_records)} | val={len(val_records)} | "
        f"gamma={auto_tone_gamma} | guard_k={guardrail_sigma} | aug_prob={aug_prompt_prob}",
        flush=True,
    )

    train_ds = EQWaveformDataset(
        train_records,
        waveform_dir,
        is_train=True,
        preload_in_ram=preload_waveform,
        aug_prompt_prob=aug_prompt_prob,
        dynamic_e0=dynamic_e0,
        holdout_guard=holdout_guard,
        seed=seed,
    )
    val_ds = EQWaveformDataset(
        val_records,
        waveform_dir,
        is_train=False,
        preload_in_ram=preload_waveform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    config: dict[str, Any] = {
        **DEFAULT_EQ_PROBE_CONFIG,
        "clap_model": DEFAULT_CLAP_MODEL,
        "text_hidden": int(text_hidden),
        "dropout_audio": float(dropout_audio),
        "dropout_text": float(dropout_text),
        "lr_audio": float(lr_audio),
        "lr_scratch": float(lr_scratch),
        "wd_audio": float(wd_audio),
        "lr_text": float(lr_text),
        "wd_text": float(wd_text),
        "lr_head": float(lr_head),
        "wd_head": float(wd_head),
        "auto_tone_gamma": float(auto_tone_gamma),
        "guardrail_sigma": float(guardrail_sigma),
        "lambda_band": float(lambda_band),
        "lambda_tau": float(lambda_tau),
        "lambda_spec": float(lambda_spec),
        "neutral_tau_weight": float(neutral_tau_weight),
        "epochs": int(epochs),
        "patience": int(patience),
        "warmup_ratio": float(warmup_ratio),
        "grad_clip": float(grad_clip),
        "batch_size": int(batch_size),
        "effective_batch": int(batch_size * accum),
        "aug_prompt_prob": float(aug_prompt_prob),
        "dynamic_e0": bool(dynamic_e0),
        "seed": int(seed),
    }

    model = EQProbeModel(
        encoder_name=enc_key,
        config=config,
        mode="bimodal",
        load_pretrained_weights=load_pretrained_weights,
        text_branch_override=text_branch_override,
        ref_mean=ref_mean_np,
        ref_std=ref_std_np,
    ).to(device)

    ref_mean_t = model.ref_mean.to(device=device, dtype=torch.float32)
    ref_std_t = model.ref_std.to(device=device, dtype=torch.float32)

    groups = model.build_param_groups(config)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_steps=steps_per_epoch * int(epochs),
        warmup_ratio=warmup_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    all_params = [p for grp in groups for p in grp["params"]]

    ckpt_path = target_out_dir / f"{enc_key}_indobert_eq_v2_best.pt"
    resume_path = target_out_dir / f"{enc_key}_indobert_eq_v2_resume.pt"

    best: dict[str, Any] = {"val_mae": float("inf"), "epoch": 0, "state": None, "metrics": {}}
    history: list[dict[str, Any]] = []
    start_epoch = 1

    if resume and resume_path.is_file():
        res_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(res_payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(res_payload["optimizer_state_dict"])
        scheduler.load_state_dict(res_payload["scheduler_state_dict"])
        start_epoch = int(res_payload["epoch"]) + 1
        history = list(res_payload.get("history", []))
        if ckpt_path.is_file():
            best_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            best = {
                "val_mae": float(best_payload["validation"]["eq_mae_db"]),
                "epoch": int(best_payload["best_epoch"]),
                "state": best_payload["state_dict"],
                "metrics": dict(best_payload["validation"]),
            }
        print(
            f"[resume] resumed {enc_key} v2 from epoch {start_epoch - 1} (best_ep={best['epoch']}, best_val_MAE={best['val_mae']:.4f})",
            flush=True,
        )

    t0 = time.time()
    for epoch in range(start_epoch, int(epochs) + 1):
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_loss_sum = 0.0
        train_eq_abs = 0.0
        train_tau_abs = 0.0
        train_band_abs = 0.0
        train_active_vals = 0
        train_batches = 0

        for step, batch in enumerate(train_loader):
            wf_clean = batch["waveform_clean"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            mask = batch["active_mask"].to(device=device, non_blocking=pin_mem)
            e0_db = batch["e0_db"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            tau_true = batch["tau_target"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            m_3d = mask.to(dtype=torch.float32).unsqueeze(-1)

            with torch.no_grad():
                audio_in = apply_3band_eq_fft_torch(wf_clean, e0_db, sample_rate=SAMPLE_RATE_MODEL)
                band_true = compute_3band_profile_torch(audio_in, sample_rate=SAMPLE_RATE_MODEL) * m_3d
                eq_true = compute_eq_v2_target_torch(
                    tau_true,
                    band_true,
                    ref_mean_t,
                    ref_std_t,
                    active_mask=mask,
                    auto_tone_gamma=auto_tone_gamma,
                    guardrail_sigma=guardrail_sigma,
                )

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                out = model(
                    audio_in,
                    batch["prompt"],
                    active_mask=mask,
                    auto_tone_gamma=auto_tone_gamma,
                    guardrail_sigma=guardrail_sigma,
                    clamp_output=False,
                )
                losses = compute_eq_loss(
                    out,
                    waveform=audio_in,
                    eq_target=eq_true,
                    band_profile_true=band_true,
                    tau_target=tau_true,
                    active_mask=mask,
                    lambda_band=lambda_band,
                    lambda_tau=lambda_tau,
                    lambda_spec=lambda_spec,
                    neutral_tau_weight=neutral_tau_weight,
                )
                loss = losses["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite EQ v2 training loss at epoch {epoch}, step {step}")

            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(all_params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            with torch.no_grad():
                active_n = int(m_3d.sum().item()) * N_EQ_BANDS
                train_loss_sum += float(loss.detach().item())
                train_eq_abs += float(((out["eq_pred"].detach() - eq_true).abs() * m_3d).sum().item())
                train_tau_abs += float(((out["tau_pred"].detach() - tau_true).abs() * m_3d).sum().item())
                train_band_abs += float(((out["band_profile_pred"].detach() - band_true).abs() * m_3d).sum().item())
                train_active_vals += active_n
                train_batches += 1

        train_loss_avg = train_loss_sum / max(1, train_batches)
        train_eq_mae = train_eq_abs / max(1, train_active_vals)
        train_tau_mae = train_tau_abs / max(1, train_active_vals)
        train_band_mae = train_band_abs / max(1, train_active_vals)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            val_metrics = evaluate_eq_model(
                model,
                val_loader,
                device=device,
                auto_tone_gamma=auto_tone_gamma,
                guardrail_sigma=guardrail_sigma,
            )

        ep_sec = time.time() - ep_t0
        lrs = [float(grp["lr"]) for grp in optimizer.param_groups]
        row = {
            "epoch": epoch,
            "epoch_sec": round(ep_sec, 1),
            "train_loss": round(train_loss_avg, 5),
            "train_eq_mae_db": round(train_eq_mae, 4),
            "train_tau_mae_db": round(train_tau_mae, 4),
            "train_band_mae_db": round(train_band_mae, 4),
            "val_eq_mae_db": val_metrics["eq_mae_db"],
            "val_eq_rmse_db": val_metrics["eq_rmse_db"],
            "val_r2": val_metrics["r2"],
            "val_prompt_only_mae_db": val_metrics["prompt_only_eq_mae_db"],
            "val_tau_mae_db": val_metrics["tau_mae_db"],
            "val_band_mae_db": val_metrics["band_profile_mae_db"],
            "val_eq_dir_acc": val_metrics["eq_direction_acc"],
            "val_tau_dir_acc": val_metrics["tau_direction_acc"],
            "val_neutral_leakage_db": val_metrics["neutral_leakage_mae_db"],
            "val_guardrail_rate": val_metrics["guardrail_trigger_rate"],
            "val_spectral_lsd_db": val_metrics["spectral_lsd_db"],
            "val_success_1db": val_metrics["success_rate_1db"],
            "lr_audio": lrs[0] if len(lrs) > 0 else 0.0,
            "lr_text": lrs[1] if len(lrs) > 1 else 0.0,
        }
        history.append(row)
        print(
            f"[eq_v2 ep {epoch:02d}/{epochs}] ({ep_sec:.0f}s) "
            f"train_MAE={train_eq_mae:.4f} (tau={train_tau_mae:.4f}, band={train_band_mae:.4f}) | "
            f"val_MAE={val_metrics['eq_mae_db']:.4f} (tau={val_metrics['tau_mae_db']:.4f}, band={val_metrics['band_profile_mae_db']:.4f}) | "
            f"R2={val_metrics['r2']:.4f} | dir={val_metrics['eq_direction_acc']:.1f}% | "
            f"neut={val_metrics['neutral_leakage_mae_db']:.3f} | lsd={val_metrics['spectral_lsd_db']:.3f}",
            flush=True,
        )

        tmp_res = resume_path.with_suffix(f".pt.tmp.{os.getpid()}")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
            },
            tmp_res,
        )
        os.replace(tmp_res, resume_path)

        if float(val_metrics["eq_mae_db"]) < float(best["val_mae"]) - 1e-4:
            best = {
                "val_mae": float(val_metrics["eq_mae_db"]),
                "epoch": epoch,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "metrics": dict(val_metrics),
            }
            tmp_ckpt = ckpt_path.with_suffix(f".pt.tmp.{os.getpid()}")
            torch.save(
                {
                    "task": "eq_3band",
                    "protocol_version": EQ_PROTOCOL_VERSION,
                    "encoder": enc_key,
                    "mode": "bimodal",
                    "seed": seed,
                    "config": config,
                    "ref_mean": ref_mean_np.tolist(),
                    "ref_std": ref_std_np.tolist(),
                    "state_dict": best["state"],
                    "best_epoch": best["epoch"],
                    "validation": best["metrics"],
                    "history": history,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_path)

            hist_csv = target_out_dir / "train_history.csv"
            with hist_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

            if drive_sync_dir is not None:
                dst = Path(drive_sync_dir) / enc_key
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ckpt_path, dst / ckpt_path.name)
                shutil.copy2(hist_csv, dst / hist_csv.name)
                print(f"  [sync] backed up best EQ v2 checkpoint (ep {epoch}) -> {dst}", flush=True)
        elif patience > 0 and (epoch - int(best["epoch"])) >= patience:
            print(f"Early stop at epoch {epoch} (best epoch {best['epoch']})", flush=True)
            break

    export_eq_hf_assets(model, target_out_dir / "hf_assets")

    train_ds._wf_cache.clear()
    val_ds._wf_cache.clear()
    gc.collect()

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    test_human_metrics = None
    test_synth_metrics = None
    baseline_human = (
        evaluate_eq_rule_baseline(
            test_human_records,
            waveform_dir=waveform_dir,
            ref_mean=ref_mean_np,
            ref_std=ref_std_np,
            auto_tone_gamma=auto_tone_gamma,
            guardrail_sigma=guardrail_sigma,
        )
        if test_human_records
        else None
    )
    baseline_synth = (
        evaluate_eq_rule_baseline(
            test_synth_records,
            waveform_dir=waveform_dir,
            ref_mean=ref_mean_np,
            ref_std=ref_std_np,
            auto_tone_gamma=auto_tone_gamma,
            guardrail_sigma=guardrail_sigma,
        )
        if test_synth_records
        else None
    )

    if not skip_test_eval:
        if test_human_records:
            th_loader = DataLoader(
                EQWaveformDataset(test_human_records, waveform_dir, is_train=False),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                test_human_metrics = evaluate_eq_model(
                    model,
                    th_loader,
                    device=device,
                    auto_tone_gamma=auto_tone_gamma,
                    guardrail_sigma=guardrail_sigma,
                )

        if test_synth_records:
            ts_loader = DataLoader(
                EQWaveformDataset(test_synth_records, waveform_dir, is_train=False),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                test_synth_metrics = evaluate_eq_model(
                    model,
                    ts_loader,
                    device=device,
                    auto_tone_gamma=auto_tone_gamma,
                    guardrail_sigma=guardrail_sigma,
                )

    if best["state"] is not None:
        tmp_ckpt = ckpt_path.with_suffix(f".pt.tmp.{os.getpid()}")
        torch.save(
            {
                "task": "eq_3band",
                "protocol_version": EQ_PROTOCOL_VERSION,
                "encoder": enc_key,
                "mode": "bimodal",
                "seed": seed,
                "config": config,
                "ref_mean": ref_mean_np.tolist(),
                "ref_std": ref_std_np.tolist(),
                "state_dict": best["state"],
                "best_epoch": best["epoch"],
                "validation": best["metrics"],
                "test_human_eq": test_human_metrics,
                "test_synthetic_eq": test_synth_metrics,
                "rule_baseline": {
                    "test_human_eq": baseline_human,
                    "test_synthetic_eq": baseline_synth,
                },
                "history": history,
            },
            tmp_ckpt,
        )
        os.replace(tmp_ckpt, ckpt_path)

    hist_csv = target_out_dir / "train_history.csv"
    if history:
        with hist_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    if resume_path.is_file():
        resume_path.unlink()

    summary = {
        "task": "eq_3band",
        "protocol_version": EQ_PROTOCOL_VERSION,
        "encoder": enc_key,
        "mode": "bimodal",
        "seed": seed,
        "device": str(device),
        "train_sec": round(time.time() - t0, 1),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "reference_stats_train": ref_summary,
        "config": config,
        "checkpoint": str(ckpt_path),
        "hf_assets_dir": str(target_out_dir / "hf_assets"),
        "validation": best["metrics"],
        "test_human_eq": test_human_metrics,
        "test_synthetic_eq": test_synth_metrics,
        "rule_baseline": {
            "test_human_eq": baseline_human,
            "test_synthetic_eq": baseline_synth,
        },
        "history": history,
    }
    (target_out_dir / "eq_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if drive_sync_dir is not None:
        dst = Path(drive_sync_dir) / enc_key
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(target_out_dir, dst, dirs_exist_ok=True)
        print(f"[sync] final EQ v2 outputs synced -> {dst}", flush=True)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Text-Guided 3-Band EQ v2 (`EQProbeModel`).")
    parser.add_argument("--encoder", default="spectral_cnn", choices=("spectral_cnn", "clap_htsat", "ast"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--lr-audio", type=float, default=1e-4)
    parser.add_argument("--lr-scratch", type=float, default=1.5e-3)
    parser.add_argument("--wd-audio", type=float, default=1e-4)
    parser.add_argument("--lr-text", type=float, default=4e-5)
    parser.add_argument("--wd-text", type=float, default=1e-2)
    parser.add_argument("--text-hidden", type=int, default=256)
    parser.add_argument("--dropout-audio", type=float, default=0.1)
    parser.add_argument("--dropout-text", type=float, default=0.2)
    parser.add_argument("--auto-tone-gamma", type=float, default=DEFAULT_AUTO_TONE_GAMMA)
    parser.add_argument("--guardrail-sigma", type=float, default=DEFAULT_GUARDRAIL_SIGMA)
    parser.add_argument("--lambda-band", type=float, default=0.5)
    parser.add_argument("--lambda-tau", type=float, default=1.0)
    parser.add_argument("--lambda-spec", type=float, default=0.15)
    parser.add_argument("--neutral-tau-weight", type=float, default=1.5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--aug-prompt-prob", type=float, default=0.35)
    parser.add_argument("--no-dynamic-e0", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--waveform-dir", type=Path, default=DEFAULT_WAVEFORM_DIR)
    parser.add_argument("--eq-manifest-dir", type=Path, default=DEFAULT_EQ_MANIFEST_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-test-eval", action="store_true")
    args = parser.parse_args()

    default_bs = args.batch_size if args.batch_size is not None else (16 if args.encoder == "spectral_cnn" else 8)
    bs_candidates = list(
        dict.fromkeys(
            b for b in (default_bs, 8, 4, 2) if b <= default_bs and args.effective_batch % b == 0
        )
    ) or [default_bs]

    summary = None
    last_exc: Exception | None = None
    for idx, cand_bs in enumerate(bs_candidates):
        try:
            summary = train_eq_model(
                encoder=args.encoder,
                epochs=args.epochs,
                patience=args.patience,
                seed=args.seed,
                batch_size=cand_bs,
                effective_batch=args.effective_batch,
                lr_audio=args.lr_audio,
                lr_scratch=args.lr_scratch,
                wd_audio=args.wd_audio,
                lr_text=args.lr_text,
                wd_text=args.wd_text,
                text_hidden=args.text_hidden,
                dropout_audio=args.dropout_audio,
                dropout_text=args.dropout_text,
                auto_tone_gamma=args.auto_tone_gamma,
                guardrail_sigma=args.guardrail_sigma,
                lambda_band=args.lambda_band,
                lambda_tau=args.lambda_tau,
                lambda_spec=args.lambda_spec,
                neutral_tau_weight=args.neutral_tau_weight,
                warmup_ratio=args.warmup_ratio,
                aug_prompt_prob=args.aug_prompt_prob,
                dynamic_e0=not args.no_dynamic_e0,
                use_amp=not args.no_amp,
                preload_waveform=args.preload,
                resume=args.resume,
                num_workers=args.num_workers,
                waveform_dir=args.waveform_dir,
                eq_manifest_dir=args.eq_manifest_dir,
                out_dir=args.out_dir,
                drive_sync_dir=args.drive_sync_dir,
                max_samples=args.max_samples,
                skip_test_eval=args.skip_test_eval,
            )
            break
        except torch.cuda.OutOfMemoryError as exc:
            last_exc = exc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if idx + 1 < len(bs_candidates):
                print(
                    f"[OOM] batch_size={cand_bs} exceeded GPU VRAM; retrying with batch_size={bs_candidates[idx + 1]} "
                    f"(effective_batch={args.effective_batch})...",
                    flush=True,
                )
            else:
                raise
    if summary is None:
        raise RuntimeError(f"EQ v2 training failed: {last_exc}")

    print("\n=== STAGE 2 3-BAND EQ v2 TRAINING COMPLETE ===")
    print("Encoder:", summary["encoder"], "| Checkpoint:", summary["checkpoint"])
    print(
        "Best epoch:",
        summary["best_epoch"],
        "| Val EQ MAE:",
        summary["validation"]["eq_mae_db"],
        "| Val R2:",
        summary["validation"]["r2"],
    )
    if summary["test_human_eq"]:
        th = summary["test_human_eq"]
        print(
            f"Test Human EQ MAE: {th['eq_mae_db']} dB (tau={th['tau_mae_db']}, band={th['band_profile_mae_db']}, "
            f"prompt_only={th['prompt_only_eq_mae_db']}) | R2: {th['r2']} | DirAcc: {th['eq_direction_acc']}% | "
            f"NeutralLeak: {th['neutral_leakage_mae_db']} dB | Guard: {th['guardrail_trigger_rate']}% | LSD: {th['spectral_lsd_db']} dB"
        )
    if summary["test_synthetic_eq"]:
        ts = summary["test_synthetic_eq"]
        print(
            f"Test Synth EQ MAE: {ts['eq_mae_db']} dB (tau={ts['tau_mae_db']}, band={ts['band_profile_mae_db']}, "
            f"prompt_only={ts['prompt_only_eq_mae_db']}) | R2: {ts['r2']} | DirAcc: {ts['eq_direction_acc']}% | "
            f"NeutralLeak: {ts['neutral_leakage_mae_db']} dB | Guard: {ts['guardrail_trigger_rate']}% | LSD: {ts['spectral_lsd_db']} dB"
        )


if __name__ == "__main__":
    main()
