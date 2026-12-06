"""Production retraining script for AST + Fine-Tuned IndoBERT (> 5 epochs).

Keeps `outputs/experiments_full/` strictly untouched and writes production artifacts into
`outputs/production/`:
- `ast_indobert_prod_best.pt` (best validation checkpoint compatible with `wadidaw/app/inference.py`)
- `hf_assets/` (lightweight HF config, feature extractor, and tokenizer for offline loading)
- `train_history.csv` (per-epoch train loss/MAE vs validation MAE/balance/adherence + LR)
- `production_summary.json` (final validation + one-shot test_human / test_synthetic metrics)

Leak-free anti-overfitting design:
- Compositional Indonesian prompt + random `r` augmentation (`--aug-prompt-prob 0.35`)
  guarded against all holdout prompts and unseen test balance targets (`HoldoutGuard`).
- Dynamic per-epoch `g0_db` resampling (`--dynamic-g0`) breaking static v1/v2 audio duplication.
- Linear warmup + cosine LR decay, AdamW weight decay (`1e-2` on IndoBERT), dropout `0.2`,
  and early stopping strictly on `val_mae_db` (test splits touched only once at the end).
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from wadidaw.data.features import (
    ACTIVE_THRESHOLD_DB,
    GAIN_MAX_DB,
    GAIN_MIN_DB,
    compute_gain_targets,
    extract_logmel_stems,
)
from wadidaw.data.musdb import ROOT
from wadidaw.data.prompt_augmentation import (
    HoldoutGuard,
    generate_compositional_train_prompt,
    sample_valid_g0_db,
)
from wadidaw.models.encoder_probe import (
    AUX_LAMBDA,
    DEFAULT_TEXT_MODEL,
    EncoderProbeModel,
    export_hf_assets,
    set_encoder_dropout,
)
from wadidaw.models.structured import compute_multimodal_loss
from wadidaw.training.evaluate import evaluate_model


DEFAULT_FULL_MANIFEST_DIR = ROOT / "data" / "cache" / "prompts_full"
DEFAULT_PROMPTS_DIR = ROOT / "data" / "prompts"
DEFAULT_WAVEFORM_DIR = ROOT / "data" / "cache" / "waveform16k"
DEFAULT_MEL_POWER_FILE = ROOT / "data" / "cache" / "stem_mel_power_16k.npz"
DEFAULT_OUT_DIR = ROOT / "outputs" / "production"
DEFAULT_GAIN_PROD_ROOT = DEFAULT_OUT_DIR / "gain"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest_records(path: Path | str) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["samples"]) if isinstance(data, dict) and "samples" in data else list(data)


def ensure_prompts_full_manifests(
    prompts_dir: Path = DEFAULT_PROMPTS_DIR,
    full_dir: Path = DEFAULT_FULL_MANIFEST_DIR,
) -> dict[str, Path]:
    """Ensure combined v1+v2 manifests exist in `data/cache/prompts_full/`."""
    full_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, split in (
        ("train", "train"),
        ("validation", "validation"),
        ("test_synthetic", "test_synthetic"),
    ):
        target = full_dir / f"{split}_samples.json"
        if not target.is_file():
            orig_path = prompts_dir / f"{split}_samples.json"
            v2_path = prompts_dir / "v2" / f"{split}_samples.json"
            if not orig_path.is_file() or not v2_path.is_file():
                raise FileNotFoundError(
                    f"Missing source manifests to build {target}: {orig_path} and {v2_path}"
                )
            original = load_manifest_records(orig_path)
            additional = load_manifest_records(v2_path)
            records = original + [{**row, "id": f"{row['id']}_alt"} for row in additional]
            tmp = target.with_suffix(f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, target)
        paths[key] = target
    paths["test_human"] = prompts_dir / "test_human_samples.json"
    return paths


def waveform_path_for(audio_path: str, waveform_cache_dir: Path) -> Path:
    p = Path(audio_path)
    ex_id, split_tag = p.stem, p.parent.name
    structured = waveform_cache_dir / split_tag / f"{ex_id}.npy"
    if structured.is_file():
        return structured
    flat = waveform_cache_dir / f"{ex_id}.npy"
    return flat if flat.is_file() else structured


def build_or_load_stem_mel_power(
    manifest_paths: list[Path],
    waveform_cache_dir: Path,
    mel_power_file: Path = DEFAULT_MEL_POWER_FILE,
) -> dict[str, np.ndarray]:
    """Load or build per-excerpt `(4, 64)` raw stem mel power (used ONLY in spectral metrics)."""
    unique_aps: list[str] = []
    seen: set[str] = set()
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        for rec in load_manifest_records(mp):
            ap = str(rec["audio_path"])
            if ap not in seen:
                seen.add(ap)
                unique_aps.append(ap)

    if mel_power_file.is_file():
        npz = np.load(mel_power_file)
        if all(ap in npz.files for ap in unique_aps):
            print(f"[mel_power] loaded cached {len(unique_aps)} excerpts from {mel_power_file}", flush=True)
            return {ap: npz[ap].astype(np.float32) for ap in unique_aps}

    print(f"[mel_power] computing stem_mel_power for {len(unique_aps)} excerpts from {waveform_cache_dir}...", flush=True)

    def _compute_one(ap: str) -> tuple[str, np.ndarray]:
        wf_path = waveform_path_for(ap, waveform_cache_dir)
        if not wf_path.is_file():
            raise FileNotFoundError(
                f"Waveform cache file not found: {wf_path} (for audio_path={ap!r} in dir={waveform_cache_dir})"
            )
        wf = np.load(wf_path).astype(np.float32)
        if wf.ndim != 2 or wf.shape[0] != 4:
            raise ValueError(
                f"Invalid waveform shape {wf.shape} at {wf_path}. Expected 2D (4, >=16000); check waveform16k path!"
            )
        logmel = extract_logmel_stems(wf)
        return ap, np.power(10.0, np.clip(logmel, -100.0, 20.0) / 10.0).mean(axis=-1).astype(np.float32)

    mel_map: dict[str, np.ndarray] = {}
    workers = min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, (ap, arr) in enumerate(pool.map(_compute_one, unique_aps), start=1):
            mel_map[ap] = arr
            if idx % 300 == 0 or idx == len(unique_aps):
                print(f"  [mel_power] {idx}/{len(unique_aps)}", flush=True)

    mel_power_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = mel_power_file.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **mel_map)
    os.replace(tmp, mel_power_file)
    return mel_map


class ProductionWaveformDataset(Dataset):
    """Waveform + Indonesian prompt dataset with optional train-only leak-free augmentation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        waveform_cache_dir: Path,
        raw_stem_mel_power: dict[str, np.ndarray],
        *,
        is_train: bool = False,
        preload_in_ram: bool = False,
        aug_prompt_prob: float = 0.0,
        dynamic_g0: bool = False,
        holdout_guard: HoldoutGuard | None = None,
        seed: int = 42,
    ) -> None:
        self.samples = list(records)
        self.waveform_cache_dir = Path(waveform_cache_dir)
        self.raw_stem_mel_power = raw_stem_mel_power
        self.is_train = bool(is_train)
        self.aug_prompt_prob = float(aug_prompt_prob) if is_train else 0.0
        self.dynamic_g0 = bool(dynamic_g0 and is_train)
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
        prompt_template = str(rec.get("prompt_template", ""))
        balance_target = np.asarray(rec["balance_target"], dtype=np.float32)
        g0 = np.asarray(rec["g0_db"], dtype=np.float32)
        loudness_db = np.asarray(rec["loudness_db"], dtype=np.float32)
        gains_db = np.asarray(rec["gains_db"], dtype=np.float32)

        if self.is_train and (self.aug_prompt_prob > 0.0 or self.dynamic_g0):
            rng = np.random.default_rng(self.base_seed * 1_000_003 + self.epoch * 97_531 + index)
            l_raw = np.asarray(rec["loudness_raw_db"], dtype=np.float32)
            augmented_prompt = False

            if self.aug_prompt_prob > 0.0 and float(rng.random()) < self.aug_prompt_prob:
                aug = generate_compositional_train_prompt(rng, guard=self.holdout_guard)
                prompt = str(aug["prompt"])
                prompt_template = str(aug["prompt_template"])
                balance_target = np.asarray(aug["balance_target"], dtype=np.float32)
                augmented_prompt = True

            if self.dynamic_g0:
                targets = sample_valid_g0_db(l_raw, balance_target, mask, rng)
                g0 = np.asarray(targets["g0_db"], dtype=np.float32)
                loudness_db = np.asarray(targets["loudness_db"], dtype=np.float32)
                balance_target = np.asarray(targets["balance_target"], dtype=np.float32)
                gains_db = np.asarray(targets["gains_db"], dtype=np.float32)
            elif augmented_prompt:
                targets = compute_gain_targets(
                    loudness_raw_db=l_raw,
                    balance_target_db=balance_target,
                    g0_db=g0,
                    active_threshold_db=ACTIVE_THRESHOLD_DB,
                    clip_bounds=(GAIN_MIN_DB, GAIN_MAX_DB),
                )
                loudness_db = np.asarray(targets["loudness_db"], dtype=np.float32)
                balance_target = np.asarray(targets["balance_target"], dtype=np.float32)
                gains_db = np.asarray(targets["gains_db"], dtype=np.float32)

        eff_g0 = np.where(mask, g0, 0.0).astype(np.float32)
        wf_raw = self._wf_cache[ap] if ap in self._wf_cache else np.load(waveform_path_for(ap, self.waveform_cache_dir))
        wf = wf_raw.astype(np.float32) * np.power(10.0, eff_g0 / 20.0)[:, None]
        stem_mel_power = self.raw_stem_mel_power[ap] * np.power(10.0, eff_g0 / 10.0)[:, None]

        return {
            "id": str(rec["id"]),
            "song": str(rec["song"]),
            "split": str(rec["split"]),
            "waveform": torch.from_numpy(wf),
            "stem_mel_power": torch.from_numpy(stem_mel_power.astype(np.float32)),
            "prompt": prompt,
            "prompt_template": prompt_template,
            "g0_db": torch.from_numpy(g0),
            "loudness_db": torch.from_numpy(loudness_db),
            "balance_target": torch.from_numpy(balance_target),
            "gains_db": torch.from_numpy(gains_db),
            "active_mask": torch.from_numpy(mask),
        }


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(total_steps * float(warmup_ratio)))) if warmup_ratio > 0 else 0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _strip_per_song(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if metrics is None:
        return None
    out = dict(metrics)
    out.pop("per_song", None)
    return out


def _write_history_csv(hist_csv: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    tmp = hist_csv.with_suffix(f".csv.tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, hist_csv)


def _sync_bundle_to_drive(src_dir: Path, dst_dir: Path, *, exclude_resume: bool = False) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        if exclude_resume and item.stem.lower().endswith("_resume"):
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)


def train_production_model(
    *,
    encoder: str = "ast",
    epochs: int = 12,
    patience: int = 4,
    seed: int = 42,
    batch_size: int = 8,
    effective_batch: int = 16,
    lr_audio: float = 1e-4,
    lr_scratch: float = 2e-3,
    wd_audio: float = 1e-4,
    lr_text: float = 4e-5,
    wd_text: float = 1e-2,
    lr_head: float = 1e-3,
    wd_head: float = 1e-4,
    text_hidden: int = 256,
    dropout_audio: float = 0.1,
    dropout_text: float = 0.2,
    warmup_ratio: float = 0.1,
    grad_clip: float = 1.0,
    aug_prompt_prob: float = 0.35,
    dynamic_g0: bool = True,
    use_amp: bool = True,
    preload_waveform: bool = False,
    num_workers: int = 2,
    waveform_dir: Path = DEFAULT_WAVEFORM_DIR,
    mel_power_file: Path = DEFAULT_MEL_POWER_FILE,
    out_dir: Path = DEFAULT_OUT_DIR,
    checkpoint_name: str | None = None,
    train_manifest: Path | None = None,
    val_manifest: Path | None = None,
    test_synthetic_manifest: Path | None = None,
    test_human_manifest: Path | None = None,
    max_samples: int | None = None,
    skip_test_eval: bool = False,
    text_branch_override: nn.Module | None = None,
    drive_sync_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train a production EncoderProbeModel with full train-vs-val logging, resume, and leak-free augmentation."""
    seed_everything(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_filename = checkpoint_name or f"{encoder}_indobert_prod_best.pt"
    ckpt_path = out_dir / ckpt_filename
    resume_path = out_dir / f"{encoder}_indobert_prod_resume.pt"
    summary_path = out_dir / "production_summary.json"
    hist_csv = out_dir / "train_history.csv"

    # Pull completed run or in-progress resume artifacts from Drive when `--resume` is active
    if resume and drive_sync_dir is not None:
        drive_dir = Path(drive_sync_dir)
        drive_summary = drive_dir / "production_summary.json"
        drive_ckpt = drive_dir / ckpt_filename
        if not summary_path.is_file() and drive_summary.is_file() and drive_ckpt.is_file():
            shutil.copytree(drive_dir, out_dir, dirs_exist_ok=True)
            print(f"[resume] restored completed {encoder} bundle from {drive_dir}", flush=True)
        else:
            drive_resume = drive_dir / resume_path.name
            if drive_resume.is_file() and (
                not resume_path.is_file() or drive_resume.stat().st_mtime > resume_path.stat().st_mtime
            ):
                shutil.copy2(drive_resume, resume_path)
                print(f"[resume] pulled {resume_path.name} from {drive_dir}", flush=True)
            if drive_ckpt.is_file() and (
                not ckpt_path.is_file() or drive_ckpt.stat().st_mtime > ckpt_path.stat().st_mtime
            ):
                shutil.copy2(drive_ckpt, ckpt_path)
            drive_hist = drive_dir / hist_csv.name
            if drive_hist.is_file() and not hist_csv.is_file():
                shutil.copy2(drive_hist, hist_csv)

    if resume and summary_path.is_file() and ckpt_path.is_file() and (out_dir / "hf_assets").is_dir():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if int(existing.get("config", {}).get("epochs", 0)) >= int(epochs) or int(existing.get("epochs_run", 0)) >= int(epochs):
            print(
                f"[resume] encoder={encoder} already complete at {out_dir} "
                f"(best_ep={existing.get('best_epoch')}, val_mae={existing.get('validation', {}).get('mae_db')}); skipping.",
                flush=True,
            )
            return existing

    if train_manifest is None or val_manifest is None:
        manifests = ensure_prompts_full_manifests()
        train_manifest = train_manifest or manifests["train"]
        val_manifest = val_manifest or manifests["validation"]
        test_synthetic_manifest = test_synthetic_manifest or manifests["test_synthetic"]
        test_human_manifest = test_human_manifest or manifests["test_human"]

    train_records = load_manifest_records(train_manifest)
    val_records = load_manifest_records(val_manifest)
    if max_samples is not None:
        train_records = train_records[:max_samples]
        val_records = val_records[: min(max_samples, len(val_records))]

    active_manifests = [p for p in (train_manifest, val_manifest, test_synthetic_manifest, test_human_manifest) if p is not None and Path(p).is_file()]
    mel_map = build_or_load_stem_mel_power(active_manifests, waveform_dir, mel_power_file)

    holdout_guard = HoldoutGuard.from_manifests(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        test_synthetic_manifest=test_synthetic_manifest or val_manifest,
        test_human_manifest=test_human_manifest or val_manifest,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    amp = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp and bf16_ok) else (torch.float16 if amp else torch.float32)
    use_scaler = bool(amp and amp_dtype == torch.float16)
    pin_mem = bool(device.type == "cuda")
    print(
        f"[setup] encoder={encoder} | device={device} | amp={'ON('+str(amp_dtype).split('.')[-1]+')' if amp else 'OFF'} | "
        f"train={len(train_records)} | val={len(val_records)} | aug_prob={aug_prompt_prob} | dynamic_g0={dynamic_g0}",
        flush=True,
    )

    config: dict[str, Any] = {
        "d_model": 128,
        "text_model": DEFAULT_TEXT_MODEL,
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
        "epochs": int(epochs),
        "patience": int(patience),
        "warmup_ratio": float(warmup_ratio),
        "grad_clip": float(grad_clip),
        "batch_size": int(batch_size),
        "effective_batch": int(effective_batch),
        "aug_prompt_prob": float(aug_prompt_prob),
        "dynamic_g0": bool(dynamic_g0),
        "seed": int(seed),
    }

    train_ds = ProductionWaveformDataset(
        train_records,
        waveform_dir,
        mel_map,
        is_train=True,
        preload_in_ram=preload_waveform,
        aug_prompt_prob=aug_prompt_prob,
        dynamic_g0=dynamic_g0,
        holdout_guard=holdout_guard,
        seed=seed,
    )
    val_ds = ProductionWaveformDataset(
        val_records,
        waveform_dir,
        mel_map,
        is_train=False,
        preload_in_ram=preload_waveform,
        seed=seed,
    )

    accum = max(1, int(round(effective_batch / max(1, batch_size))))
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    model = EncoderProbeModel(
        encoder_name=encoder,
        mode="bimodal",
        config=config,
        repo_dir=ROOT,
        load_pretrained_weights=True,
        text_branch_override=text_branch_override,
    ).to(device)
    set_encoder_dropout(model.encoder, dropout_audio)
    if "beats_cfg" in model.config:
        config["beats_cfg"] = dict(model.config["beats_cfg"])

    # Export offline config/tokenizer/remote-code assets immediately so interrupted runs remain deployable
    export_hf_assets(model, out_dir / "hf_assets")
    if drive_sync_dir is not None:
        _sync_bundle_to_drive(out_dir / "hf_assets", Path(drive_sync_dir) / "hf_assets")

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
    lam_l, lam_r = AUX_LAMBDA["bimodal"]

    best: dict[str, Any] = {"val_mae": float("inf"), "epoch": 0, "state": None, "metrics": {}}
    history: list[dict[str, Any]] = []
    start_epoch = 1
    prior_elapsed_sec = 0.0
    already_early_stopped = False

    if resume and resume_path.is_file():
        r_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if str(r_payload.get("encoder")) != encoder:
            raise ValueError(
                f"Resume checkpoint encoder mismatch: expected {encoder!r}, found {r_payload.get('encoder')!r}"
            )
        model.load_state_dict(r_payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(r_payload["optimizer_state_dict"])
        scheduler.load_state_dict(r_payload["scheduler_state_dict"])
        if use_scaler and r_payload.get("scaler_state_dict"):
            scaler.load_state_dict(r_payload["scaler_state_dict"])
        best["val_mae"] = float(r_payload.get("best_val_mae", float("inf")))
        best["epoch"] = int(r_payload.get("best_epoch", 0))
        best["metrics"] = dict(r_payload.get("best_metrics") or {})
        history = list(r_payload.get("history") or [])
        start_epoch = int(r_payload.get("epoch", 0)) + 1
        prior_elapsed_sec = float(r_payload.get("elapsed_sec", 0.0))
        already_early_stopped = bool(r_payload.get("early_stopped", False))
        if ckpt_path.is_file():
            best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            best["state"] = best_ckpt.get("state_dict")
        print(
            f"[resume] resumed encoder={encoder} from epoch {start_epoch - 1}/{epochs} "
            f"(best_ep={best['epoch']}, best_val_mae={best['val_mae']:.4f})",
            flush=True,
        )

    t0 = time.time()

    if not already_early_stopped:
        for epoch in range(start_epoch, int(epochs) + 1):
            ep_t0 = time.time()
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)

            train_loss_sum = 0.0
            train_gain_abs_err = 0.0
            train_bal_abs_err = 0.0
            train_active_elems = 0
            train_batches = 0

            for step, batch in enumerate(train_loader):
                audio = batch["waveform"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
                mask = batch["active_mask"].to(device=device, non_blocking=pin_mem)
                g_true = batch["gains_db"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
                l_true = batch["loudness_db"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)
                r_true = batch["balance_target"].to(device=device, dtype=torch.float32, non_blocking=pin_mem)

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    out = model(audio, batch["prompt"], active_mask=mask, clamp_output=False)
                    losses = compute_multimodal_loss(
                        out,
                        g_true,
                        l_true,
                        r_true,
                        active_mask=mask,
                        lambda_loudness=lam_l,
                        lambda_balance=lam_r,
                    )
                    loss = losses["loss"]

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step}")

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
                    mask_f = mask.to(dtype=torch.float32)
                    active_n = int(mask_f.sum().item())
                    train_loss_sum += float(loss.detach().item())
                    train_gain_abs_err += float(((out["gains_pred"].detach() - g_true).abs() * mask_f).sum().item())
                    train_bal_abs_err += float(((out["balance_pred"].detach() - r_true).abs() * mask_f).sum().item())
                    train_active_elems += active_n
                    train_batches += 1

            train_loss_avg = train_loss_sum / max(1, train_batches)
            train_gain_mae = train_gain_abs_err / max(1, train_active_elems)
            train_bal_mae = train_bal_abs_err / max(1, train_active_elems)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                val_metrics = evaluate_model(model, val_loader, device=device)

            ep_sec = time.time() - ep_t0
            lrs = [float(grp["lr"]) for grp in optimizer.param_groups]
            row = {
                "epoch": epoch,
                "epoch_sec": round(ep_sec, 1),
                "train_loss": round(train_loss_avg, 5),
                "train_gain_mae_db": round(train_gain_mae, 4),
                "train_balance_mae_db": round(train_bal_mae, 4),
                "val_mae_db": val_metrics["mae_db"],
                "val_rmse_db": val_metrics["rmse_db"],
                "val_band_mae_db": val_metrics["band_mae_db"],
                "val_balance_mae_db": val_metrics["balance_mae_db"],
                "val_success_1db": val_metrics["success_rate_1db"],
                "val_adherence": val_metrics["instruction_adherence"],
                "val_direction_acc": val_metrics["intent_direction_acc"],
                "lr_audio": lrs[0] if len(lrs) > 0 else 0.0,
                "lr_text": lrs[1] if len(lrs) > 1 else 0.0,
            }
            history.append(row)
            _write_history_csv(hist_csv, history)
            print(
                f"[ep {epoch:02d}/{epochs}] ({ep_sec:.0f}s) "
                f"train_MAE={train_gain_mae:.4f} (bal={train_bal_mae:.4f}) | "
                f"val_MAE={val_metrics['mae_db']:.4f} (bal={val_metrics['balance_mae_db']:.4f}) | "
                f"adh={val_metrics['instruction_adherence']:.1f}% | suc1={val_metrics['success_rate_1db']:.1f}%",
                flush=True,
            )

            improved = float(val_metrics["mae_db"]) < float(best["val_mae"]) - 1e-4
            if improved:
                best = {
                    "val_mae": float(val_metrics["mae_db"]),
                    "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "metrics": _strip_per_song(val_metrics),
                }
                # Persist best checkpoint immediately so Colab/Kaggle disconnect never loses progress
                tmp_ckpt = ckpt_path.with_suffix(f".pt.tmp.{os.getpid()}")
                torch.save(
                    {
                        "state_dict": best["state"],
                        "config": config,
                        "encoder": encoder,
                        "mode": "bimodal",
                        "seed": seed,
                        "protocol_version": "production_retrain_v1",
                        "best_epoch": best["epoch"],
                        "validation": best["metrics"],
                        "history": history,
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, ckpt_path)

            early_stop_now = (not improved) and (patience > 0 and (epoch - int(best["epoch"])) >= patience)

            # Persist per-epoch resume state (weights + optimizer + scheduler + history)
            tmp_resume = resume_path.with_suffix(f".pt.tmp.{os.getpid()}")
            torch.save(
                {
                    "encoder": encoder,
                    "epoch": epoch,
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "best_val_mae": best["val_mae"],
                    "best_epoch": best["epoch"],
                    "best_metrics": best["metrics"],
                    "history": history,
                    "elapsed_sec": prior_elapsed_sec + (time.time() - t0),
                    "early_stopped": early_stop_now,
                },
                tmp_resume,
            )
            os.replace(tmp_resume, resume_path)

            if drive_sync_dir is not None:
                dst = Path(drive_sync_dir)
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hist_csv, dst / hist_csv.name)
                shutil.copy2(resume_path, dst / resume_path.name)
                if improved:
                    shutil.copy2(ckpt_path, dst / ckpt_path.name)
                    print(f"  [sync] backed up best checkpoint (ep {epoch}) -> {dst}", flush=True)

            if early_stop_now:
                print(f"Early stop at epoch {epoch} (best epoch {best['epoch']})", flush=True)
                break

    # Re-export HF/BEATs/MERT offline assets cleanly
    export_hf_assets(model, out_dir / "hf_assets")

    # Release train/val RAM caches before test evaluation (important on 12.7 GB Colab T4)
    train_ds._wf_cache.clear()
    val_ds._wf_cache.clear()
    gc.collect()

    # Restore best validation weights for one-shot test evaluation
    if best["state"] is None and ckpt_path.is_file():
        best["state"] = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("state_dict")
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    test_human_metrics = None
    test_synth_metrics = None
    if not skip_test_eval:
        if test_human_manifest is not None and Path(test_human_manifest).is_file():
            th_records = load_manifest_records(test_human_manifest)
            if max_samples is not None:
                th_records = th_records[: min(max_samples, len(th_records))]
            th_loader = DataLoader(
                ProductionWaveformDataset(th_records, waveform_dir, mel_map, is_train=False),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                test_human_metrics = _strip_per_song(evaluate_model(model, th_loader, device=device))

        if test_synthetic_manifest is not None and Path(test_synthetic_manifest).is_file():
            ts_records = load_manifest_records(test_synthetic_manifest)
            if max_samples is not None:
                ts_records = ts_records[: min(max_samples, len(ts_records))]
            ts_loader = DataLoader(
                ProductionWaveformDataset(ts_records, waveform_dir, mel_map, is_train=False),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_mem,
            )
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                test_synth_metrics = _strip_per_song(evaluate_model(model, ts_loader, device=device))

    # Update final checkpoint payload with test metrics
    if best["state"] is not None:
        tmp_ckpt = ckpt_path.with_suffix(f".pt.tmp.{os.getpid()}")
        torch.save(
            {
                "state_dict": best["state"],
                "config": config,
                "encoder": encoder,
                "mode": "bimodal",
                "seed": seed,
                "protocol_version": "production_retrain_v1",
                "best_epoch": best["epoch"],
                "validation": best["metrics"],
                "test_human": test_human_metrics,
                "test_synthetic": test_synth_metrics,
                "history": history,
            },
            tmp_ckpt,
        )
        os.replace(tmp_ckpt, ckpt_path)

    # Write CSV training history
    _write_history_csv(hist_csv, history)

    summary = {
        "protocol_version": "production_retrain_v1",
        "encoder": encoder,
        "mode": "bimodal",
        "seed": seed,
        "device": str(device),
        "train_sec": round(prior_elapsed_sec + (time.time() - t0), 1),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "config": config,
        "checkpoint": str(ckpt_path),
        "hf_assets_dir": str(out_dir / "hf_assets"),
        "validation": best["metrics"],
        "test_human": test_human_metrics,
        "test_synthetic": test_synth_metrics,
        "history": history,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if drive_sync_dir is not None:
        dst = Path(drive_sync_dir)
        _sync_bundle_to_drive(out_dir, dst, exclude_resume=True)
        drive_resume = dst / resume_path.name
        if drive_resume.is_file():
            drive_resume.unlink(missing_ok=True)
        print(f"[sync] final production outputs synced -> {dst}", flush=True)
    if resume_path.is_file():
        resume_path.unlink(missing_ok=True)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Production Gain Staging training (> 5 epochs) for AST / CNN Scratch / BEATs / MERT + IndoBERT."
    )
    parser.add_argument("--encoder", default="ast", choices=("ast", "cnn_scratch", "mert", "beats"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--lr-audio", type=float, default=1e-4)
    parser.add_argument("--lr-scratch", type=float, default=2e-3)
    parser.add_argument("--wd-audio", type=float, default=1e-4)
    parser.add_argument("--lr-text", type=float, default=4e-5)
    parser.add_argument("--wd-text", type=float, default=1e-2)
    parser.add_argument("--text-hidden", type=int, default=256)
    parser.add_argument("--dropout-audio", type=float, default=0.1)
    parser.add_argument("--dropout-text", type=float, default=0.2)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--aug-prompt-prob", type=float, default=0.35)
    parser.add_argument("--no-dynamic-g0", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--waveform-dir", type=Path, default=DEFAULT_WAVEFORM_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-test-eval", action="store_true")
    args = parser.parse_args()

    resolved_out_dir = args.out_dir if args.out_dir is not None else (DEFAULT_GAIN_PROD_ROOT / args.encoder)

    bs_candidates = list(
        dict.fromkeys(
            b for b in (args.batch_size, 4, 2) if b <= args.batch_size and args.effective_batch % b == 0
        )
    ) or [args.batch_size]

    summary = None
    last_exc: Exception | None = None
    for idx, cand_bs in enumerate(bs_candidates):
        try:
            summary = train_production_model(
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
                warmup_ratio=args.warmup_ratio,
                aug_prompt_prob=args.aug_prompt_prob,
                dynamic_g0=not args.no_dynamic_g0,
                use_amp=not args.no_amp,
                preload_waveform=args.preload,
                num_workers=args.num_workers,
                waveform_dir=args.waveform_dir,
                out_dir=resolved_out_dir,
                drive_sync_dir=args.drive_sync_dir,
                max_samples=args.max_samples,
                skip_test_eval=args.skip_test_eval,
                resume=args.resume,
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
        raise RuntimeError(f"Training failed: {last_exc}")

    print("\n=== PRODUCTION RETRAIN COMPLETE ===")
    print("Checkpoint:", summary["checkpoint"])
    print("Best epoch:", summary["best_epoch"], "| Val MAE:", summary["validation"]["mae_db"])
    if summary["test_human"]:
        print("Test Human MAE:", summary["test_human"]["mae_db"], "| Adherence:", summary["test_human"]["instruction_adherence"])
    if summary["test_synthetic"]:
        print("Test Synth MAE:", summary["test_synthetic"]["mae_db"], "| Adherence:", summary["test_synthetic"]["instruction_adherence"])


if __name__ == "__main__":
    main()
