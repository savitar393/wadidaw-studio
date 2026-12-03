"""Training and evaluation script for Stage 2 Text-Guided 3-Band EQ (`EQProbeModel`).

Supports pluggable audio encoders (`spectral_cnn`, `clap_htsat`, `ast`) paired with
fine-tuned IndoBERT (`indobenchmark/indobert-base-p1`), optimized for Google Colab NVIDIA L4:
- Reuses existing `data/cache/waveform16k` (1,500 MUSDB18-HQ excerpts) and exact 80/20/50 song splits.
- GPU-vectorized dynamic 3-band RBJ EQ perturbation (`apply_3band_eq_fft_torch`) per epoch.
- Leak-free compositional Indonesian EQ prompt augmentation (`EQHoldoutGuard`) with ~22% neutral
  gain-only negative prompts to prevent tonal hallucination.
- Writes outputs cleanly into `outputs/eq/<encoder>/` without touching `outputs/production/` or
  `outputs/experiments_full/`.
- Supports `--resume`, auto-OOM batch retry (`16 -> 8 -> 4 -> 2`), and Google Drive backup sync.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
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
    EQ_BAND_NAMES,
    N_EQ_BANDS,
    apply_3band_eq_fft_torch,
    compute_3band_eq_transfer_torch,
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


DEFAULT_EQ_OUT_ROOT = ROOT / "outputs" / "eq"
DEFAULT_EQ_MANIFEST_DIR = ROOT / "data" / "cache" / "eq_prompts_v1"
EQ_PROTOCOL_VERSION = "eq_3band_stage1_v1"


def ensure_eq_manifests(
    *,
    prompts_dir: Path = DEFAULT_PROMPTS_DIR,
    full_manifest_dir: Path = DEFAULT_FULL_MANIFEST_DIR,
    eq_manifest_dir: Path = DEFAULT_EQ_MANIFEST_DIR,
    seed: int = 2026,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Build or load leak-free EQ split manifests inheriting exact 80/20/50 song splits."""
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


class EQWaveformDataset(Dataset):
    """Clean 16 kHz stem waveform + Indonesian EQ prompt dataset with dynamic train augmentation.

    Returns clean waveforms (`waveform_clean`) alongside `e0_db`, `tau_target`, and `eq_target`;
    the training/evaluation loop applies `apply_3band_eq_fft_torch(waveform_clean, e0_db)` in a
    single vectorized GPU batch for maximum throughput on Colab L4.
    """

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
        eq_target = np.asarray(rec["eq_target"], dtype=np.float32)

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
                targets = compute_eq_targets(tau_target, e0_db, mask)
                tau_target = targets["tau_target"]
                e0_db = targets["e0_db"]
                eq_target = targets["eq_target"]
            elif augmented_prompt:
                targets = compute_eq_targets(tau_target, e0_db, mask)
                tau_target = targets["tau_target"]
                e0_db = targets["e0_db"]
                eq_target = targets["eq_target"]

        wf_raw = self._wf_cache[ap] if ap in self._wf_cache else np.load(waveform_path_for(ap, self.waveform_cache_dir))
        return {
            "id": str(rec["id"]),
            "song": str(rec["song"]),
            "waveform_clean": torch.from_numpy(wf_raw.astype(np.float32, copy=False)),
            "prompt": prompt,
            "prompt_type": prompt_type,
            "tau_target": torch.from_numpy(tau_target),
            "e0_db": torch.from_numpy(e0_db),
            "eq_target": torch.from_numpy(eq_target),
            "active_mask": torch.from_numpy(mask),
        }


@torch.no_grad()
def evaluate_eq_model(
    model: EQProbeModel,
    loader: DataLoader,
    *,
    device: torch.device,
    sample_rate: int = SAMPLE_RATE_MODEL,
) -> dict[str, Any]:
    """Evaluate `EQProbeModel` on EQ accuracy, branch diagnostics, neutral leakage, and spectral LSD."""
    model.eval()

    eq_preds: list[np.ndarray] = []
    eq_trues: list[np.ndarray] = []
    tau_preds: list[np.ndarray] = []
    tau_trues: list[np.ndarray] = []
    dev_preds: list[np.ndarray] = []
    e0_trues: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    prompt_types: list[str] = []
    lsd_values: list[float] = []

    for batch in loader:
        wf_clean = batch["waveform_clean"].to(device=device, dtype=torch.float32)
        e0_db = batch["e0_db"].to(device=device, dtype=torch.float32)
        tau_true = batch["tau_target"].to(device=device, dtype=torch.float32)
        eq_true = batch["eq_target"].to(device=device, dtype=torch.float32)
        mask = batch["active_mask"].to(device=device)

        audio_in = apply_3band_eq_fft_torch(wf_clean, e0_db, sample_rate=sample_rate)
        out = model(audio_in, batch["prompt"], active_mask=mask, clamp_output=True)

        eq_pred = out["eq_pred"].float()
        tau_pred = out["tau_pred"].float()
        dev_pred = out["dev_pred"].float()

        # 8-band spectral Log-Spectral Distance (dB) post-EQ on perturbed input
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
        e_pred_8 = torch.stack(b_pred, dim=-1)  # (B, 4, 8)
        e_true_8 = torch.stack(b_true, dim=-1)
        m_f = mask.float().unsqueeze(-1)  # (B, 4, 1)
        per_sample_lsd = torch.sqrt((((e_pred_8 - e_true_8).pow(2) * m_f).sum(dim=(1, 2))) / (m_f.sum(dim=(1, 2)) * 8.0).clamp_min(1.0))
        lsd_values.extend(per_sample_lsd.detach().cpu().tolist())

        eq_preds.append(eq_pred.detach().cpu().numpy())
        eq_trues.append(eq_true.detach().cpu().numpy())
        tau_preds.append(tau_pred.detach().cpu().numpy())
        tau_trues.append(tau_true.detach().cpu().numpy())
        dev_preds.append(dev_pred.detach().cpu().numpy())
        e0_trues.append(e0_db.detach().cpu().numpy())
        masks_list.append(mask.detach().cpu().numpy().astype(bool))
        prompt_types.extend([str(pt) for pt in batch["prompt_type"]])

    eq_p = np.concatenate(eq_preds, axis=0)      # (N, 4, 3)
    eq_t = np.concatenate(eq_trues, axis=0)
    tau_p = np.concatenate(tau_preds, axis=0)
    tau_t = np.concatenate(tau_trues, axis=0)
    dev_p = np.concatenate(dev_preds, axis=0)
    e0_t = np.concatenate(e0_trues, axis=0)
    masks = np.concatenate(masks_list, axis=0)   # (N, 4)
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

    # Sample-level success rate: sample mean active EQ error <= 1.0 dB
    sample_maes = []
    for i in range(len(eq_p)):
        m_i = mask_3d[i]
        if np.any(m_i):
            sample_maes.append(float(np.mean(abs_err[i][m_i])))
    success_1db = float(100.0 * np.mean(np.asarray(sample_maes) <= 1.0)) if sample_maes else 0.0

    tau_mae = float(np.mean(np.abs(tau_p - tau_t)[mask_3d])) if np.any(mask_3d) else 0.0
    dev_mae = float(np.mean(np.abs(dev_p - e0_t)[mask_3d])) if np.any(mask_3d) else 0.0

    mae_per_stem = {}
    for s_idx, name in enumerate(STEM_NAMES):
        ms = masks[:, s_idx]
        mae_per_stem[name] = round(float(np.mean(abs_err[ms, s_idx, :])), 4) if np.any(ms) else 0.0

    mae_per_band = {}
    for b_idx, b_name in enumerate(EQ_BAND_NAMES):
        mb = masks
        mae_per_band[b_name] = round(float(np.mean(abs_err[:, :, b_idx][mb])), 4) if np.any(mb) else 0.0

    # Direction accuracy on non-trivial targets (|target| >= 0.5 dB)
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

    # Neutral leakage MAE on gain-only prompts (`tau_target == 0`)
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
        "bias_db": round(bias_db, 4),
        "max_error_db": round(max_err, 4),
        "r2": round(r2, 4),
        "success_rate_1db": round(success_1db, 2),
        "tau_mae_db": round(tau_mae, 4),
        "dev_mae_db": round(dev_mae, 4),
        "eq_direction_acc": round(eq_dir_acc, 2),
        "tau_direction_acc": round(tau_dir_acc, 2),
        "neutral_leakage_mae_db": round(neutral_leakage, 4),
        "spectral_lsd_db": round(float(np.mean(lsd_values)) if lsd_values else 0.0, 4),
        "mae_per_stem_db": mae_per_stem,
        "mae_per_band_db": mae_per_band,
    }


def evaluate_eq_rule_baseline(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate deterministic Indonesian rule parser (`parse_prompt_to_eq_db`, `dev=0`) on EQ records."""
    if not records:
        return {}
    tau_preds = []
    tau_trues = []
    eq_trues = []
    masks = []
    prompt_types = []
    for rec in records:
        parsed = parse_prompt_to_eq_db(str(rec["prompt"]))
        mask = np.asarray(rec.get("active_mask", [True] * 4), dtype=bool)
        tau_p = np.asarray(parsed["tau_target"], dtype=np.float32)
        tau_p[~mask] = 0.0
        tau_preds.append(tau_p)
        tau_trues.append(np.asarray(rec["tau_target"], dtype=np.float32))
        eq_trues.append(np.asarray(rec["eq_target"], dtype=np.float32))
        masks.append(mask)
        prompt_types.append(str(rec.get("prompt_type", "eq_only")))

    tau_p_arr = np.stack(tau_preds, axis=0)
    tau_t_arr = np.stack(tau_trues, axis=0)
    eq_t_arr = np.stack(eq_trues, axis=0)
    mask_arr = np.stack(masks, axis=0)
    mask_3d = np.broadcast_to(mask_arr[:, :, None], tau_p_arr.shape)

    # Rule baseline has no audio branch (dev_pred = 0), so eq_pred = tau_pred
    eq_mae = float(np.mean(np.abs(tau_p_arr - eq_t_arr)[mask_3d]))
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
    return {
        "sample_count": int(len(records)),
        "eq_mae_db": round(eq_mae, 4),
        "tau_mae_db": round(tau_mae, 4),
        "tau_direction_acc": round(tau_dir_acc, 2),
        "neutral_leakage_mae_db": round(neutral_leakage, 4),
    }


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
    lambda_dev: float = 0.2,
    lambda_tau: float = 0.2,
    lambda_spec: float = 0.1,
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
    """Train and evaluate `EQProbeModel` (`spectral_cnn` / `clap_htsat` / `ast` + IndoBERT)."""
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
        f"[eq_setup] encoder={enc_key} | device={device} | amp={'ON(' + str(amp_dtype).split('.')[-1] + ')' if amp else 'OFF'} | "
        f"bs={batch_size} (eff={batch_size * accum}) | train={len(train_records)} | val={len(val_records)} | "
        f"aug_prob={aug_prompt_prob} | dynamic_e0={dynamic_e0}",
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
        "lambda_dev": float(lambda_dev),
        "lambda_tau": float(lambda_tau),
        "lambda_spec": float(lambda_spec),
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
    ).to(device)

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

    ckpt_path = target_out_dir / f"{enc_key}_indobert_eq_best.pt"
    resume_path = target_out_dir / f"{enc_key}_indobert_eq_resume.pt"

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
            f"[resume] resumed {enc_key} from epoch {start_epoch - 1} (best_ep={best['epoch']}, best_val_MAE={best['val_mae']:.4f})",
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
        train_dev_abs = 0.0
        train_active_vals = 0
        train_batches = 0

        for step, batch in enumerate(train_loader):
            wf_clean = batch["waveform_clean"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            mask = batch["active_mask"].to(device=device, non_blocking=pin_mem)
            e0_db = batch["e0_db"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            tau_true = batch["tau_target"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
            eq_true = batch["eq_target"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)

            with torch.no_grad():
                audio_in = apply_3band_eq_fft_torch(wf_clean, e0_db, sample_rate=SAMPLE_RATE_MODEL)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                out = model(audio_in, batch["prompt"], active_mask=mask, clamp_output=False)
                losses = compute_eq_loss(
                    out,
                    waveform=audio_in,
                    eq_target=eq_true,
                    e0_db=e0_db,
                    tau_target=tau_true,
                    active_mask=mask,
                    lambda_dev=lambda_dev,
                    lambda_tau=lambda_tau,
                    lambda_spec=lambda_spec,
                )
                loss = losses["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite EQ training loss at epoch {epoch}, step {step}")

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
                m_f = mask.to(dtype=torch.float32).unsqueeze(-1)
                active_n = int(m_f.sum().item()) * N_EQ_BANDS
                train_loss_sum += float(loss.detach().item())
                train_eq_abs += float(((out["eq_pred"].detach() - eq_true).abs() * m_f).sum().item())
                train_tau_abs += float(((out["tau_pred"].detach() - tau_true).abs() * m_f).sum().item())
                train_dev_abs += float(((out["dev_pred"].detach() - e0_db).abs() * m_f).sum().item())
                train_active_vals += active_n
                train_batches += 1

        train_loss_avg = train_loss_sum / max(1, train_batches)
        train_eq_mae = train_eq_abs / max(1, train_active_vals)
        train_tau_mae = train_tau_abs / max(1, train_active_vals)
        train_dev_mae = train_dev_abs / max(1, train_active_vals)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            val_metrics = evaluate_eq_model(model, val_loader, device=device)

        ep_sec = time.time() - ep_t0
        lrs = [float(grp["lr"]) for grp in optimizer.param_groups]
        row = {
            "epoch": epoch,
            "epoch_sec": round(ep_sec, 1),
            "train_loss": round(train_loss_avg, 5),
            "train_eq_mae_db": round(train_eq_mae, 4),
            "train_tau_mae_db": round(train_tau_mae, 4),
            "train_dev_mae_db": round(train_dev_mae, 4),
            "val_eq_mae_db": val_metrics["eq_mae_db"],
            "val_eq_rmse_db": val_metrics["eq_rmse_db"],
            "val_tau_mae_db": val_metrics["tau_mae_db"],
            "val_dev_mae_db": val_metrics["dev_mae_db"],
            "val_eq_dir_acc": val_metrics["eq_direction_acc"],
            "val_tau_dir_acc": val_metrics["tau_direction_acc"],
            "val_neutral_leakage_db": val_metrics["neutral_leakage_mae_db"],
            "val_spectral_lsd_db": val_metrics["spectral_lsd_db"],
            "val_success_1db": val_metrics["success_rate_1db"],
            "lr_audio": lrs[0] if len(lrs) > 0 else 0.0,
            "lr_text": lrs[1] if len(lrs) > 1 else 0.0,
        }
        history.append(row)
        print(
            f"[eq ep {epoch:02d}/{epochs}] ({ep_sec:.0f}s) "
            f"train_MAE={train_eq_mae:.4f} (tau={train_tau_mae:.4f}, dev={train_dev_mae:.4f}) | "
            f"val_MAE={val_metrics['eq_mae_db']:.4f} (tau={val_metrics['tau_mae_db']:.4f}, dev={val_metrics['dev_mae_db']:.4f}) | "
            f"dir={val_metrics['eq_direction_acc']:.1f}% | neut={val_metrics['neutral_leakage_mae_db']:.3f} | "
            f"lsd={val_metrics['spectral_lsd_db']:.3f}",
            flush=True,
        )

        # Save lightweight resume state after every epoch for Colab disconnect safety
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
                print(f"  [sync] backed up best EQ checkpoint (ep {epoch}) -> {dst}", flush=True)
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
    baseline_human = evaluate_eq_rule_baseline(test_human_records) if test_human_records else None
    baseline_synth = evaluate_eq_rule_baseline(test_synth_records) if test_synth_records else None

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
                test_human_metrics = evaluate_eq_model(model, th_loader, device=device)

        if test_synth_records:
            ts_loader = DataLoader(
                EQWaveformDataset(test_synth_records, waveform_dir, is_train=False),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                test_synth_metrics = evaluate_eq_model(model, ts_loader, device=device)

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

    # Remove bulky optimizer resume checkpoint after clean completion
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
        print(f"[sync] final EQ outputs synced -> {dst}", flush=True)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Text-Guided 3-Band EQ (`EQProbeModel`).")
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
    parser.add_argument("--lambda-dev", type=float, default=0.2)
    parser.add_argument("--lambda-tau", type=float, default=0.2)
    parser.add_argument("--lambda-spec", type=float, default=0.1)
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
                lambda_dev=args.lambda_dev,
                lambda_tau=args.lambda_tau,
                lambda_spec=args.lambda_spec,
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
        raise RuntimeError(f"EQ training failed: {last_exc}")

    print("\n=== STAGE 2 3-BAND EQ TRAINING COMPLETE ===")
    print("Encoder:", summary["encoder"], "| Checkpoint:", summary["checkpoint"])
    print("Best epoch:", summary["best_epoch"], "| Val EQ MAE:", summary["validation"]["eq_mae_db"])
    if summary["test_human_eq"]:
        th = summary["test_human_eq"]
        print(
            f"Test Human EQ MAE: {th['eq_mae_db']} dB (tau={th['tau_mae_db']}, dev={th['dev_mae_db']}) | "
            f"DirAcc: {th['eq_direction_acc']}% | NeutralLeak: {th['neutral_leakage_mae_db']} dB | LSD: {th['spectral_lsd_db']} dB"
        )
    if summary["test_synthetic_eq"]:
        ts = summary["test_synthetic_eq"]
        print(
            f"Test Synth EQ MAE: {ts['eq_mae_db']} dB (tau={ts['tau_mae_db']}, dev={ts['dev_mae_db']}) | "
            f"DirAcc: {ts['eq_direction_acc']}% | NeutralLeak: {ts['neutral_leakage_mae_db']} dB | LSD: {ts['spectral_lsd_db']} dB"
        )


if __name__ == "__main__":
    main()
