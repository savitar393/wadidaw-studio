"""Stereo example loading, deterministic evaluation perturbations and category-balanced metrics."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.train_production_ast import waveform_path_for
from wadidaw.data.pan_prompts import CATEGORIES, generate_spatial_prompt, parse_prompt_to_spatial
from wadidaw.dsp_pan import (DEFAULT_AUTO_SPATIAL_GAMMA, apply_mid_side_width_torch, apply_stereo_pan_torch,
                             compute_pan_target_torch, compute_spatial_state_torch)

MODES = {"prompt_only": 0., "auto_balance": DEFAULT_AUTO_SPATIAL_GAMMA}
NEUTRAL_TOLERANCE = .05

# Pure grammatical fillers that never carry stem, direction, width, amount, or negation semantics.
_SAFE_FILLERS = frozenset({"untuk", "yang", "pada", "secara", "tolong", "coba"})


def _augment_train_prompt(text: str, rng: np.random.Generator) -> str:
    """Lightweight surface jitter for training prompts (never mutates semantic keywords)."""
    if not text:
        return text
    if rng.random() < 0.25:
        words = text.split()
        if len(words) >= 4:
            kept = []
            for idx, w in enumerate(words):
                bare = w.strip(".,;:").casefold()
                remaining_after = len(words) - idx - 1
                if bare in _SAFE_FILLERS and rng.random() < 0.35 and (len(kept) + remaining_after) >= 3:
                    continue
                kept.append(w)
            if len(kept) >= 3:
                text = " ".join(kept)
    if rng.random() < 0.15 and ", " in text:
        text = text.replace(", ", "; ", 1)
    if rng.random() < 0.40 and text[0].islower():
        text = text[0].upper() + text[1:]
    if rng.random() < 0.25 and not text.endswith("."):
        text = text + "."
    return text


class PanDataset(Dataset):
    def __init__(self, records, directory, *, preload=False, seed=2026, dynamic=False, guard=None):
        self.records = records
        self.directory = Path(directory)
        self.seed = seed
        self.epoch = 0
        self.dynamic = dynamic
        self.guard = guard
        self.cache = {}
        if preload:
            for key in dict.fromkeys(r["audio_path"] for r in records):
                self.cache[key] = self._read(key)

    def _read(self, key):
        path = waveform_path_for(key, self.directory)
        wave = np.load(path, allow_pickle=False)
        if wave.dtype != np.float16 or wave.ndim != 3 or wave.shape[:2] != (4, 2) or not wave.shape[-1]:
            raise ValueError(f"Expected stereo float16 cache (4, 2, samples): {path} {wave.shape}")
        return wave

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records[idx]
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        prompt = row
        if self.dynamic and rng.random() < .75:
            prompt = generate_spatial_prompt("train", rng, row["category"], self.guard)
        text = prompt["prompt"]
        if self.dynamic and row["category"] == "neutral" and rng.random() < .08:
            text = ""  # Calibrate the empty-prompt control used to measure neutral leakage.
        elif self.dynamic and text:
            text = _augment_train_prompt(text, rng)
        key = row["audio_path"]
        wave = self.cache[key] if key in self.cache else self._read(key)
        return {"wave": torch.from_numpy(wave), "prompt": text, "intent": torch.tensor(prompt["intent"]),
                "category": row["category"], "mask": torch.tensor(row["active_mask"], dtype=torch.bool),
                "p0": torch.tensor(rng.uniform(-.65, .65, 4), dtype=torch.float32),
                "w0": torch.tensor(rng.uniform(.35, 1.65, 4), dtype=torch.float32),
                "flip": torch.tensor(rng.random(4) < .5)}


def prepare_batch(batch, device):
    audio = batch["wave"].to(device=device, dtype=torch.float32)
    width = apply_mid_side_width_torch(audio, batch["w0"].to(device))
    shifted = apply_stereo_pan_torch(width, batch["p0"].to(device))
    shifted = torch.where(batch["flip"].to(device)[..., None, None], shifted.flip(-2), shifted)
    return shifted, batch["intent"].float().to(device), batch["mask"].to(device)


def train_reference(dataset):
    sums = torch.zeros(4, 2, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    counts = torch.zeros(4, 1)
    seen = set()
    for row in dataset.records:
        if row["split"] != "train":
            raise ValueError("Studio reference requires training records")
        key = row["audio_path"]
        if key in seen:
            continue
        seen.add(key)
        wave = dataset.cache[key] if key in dataset.cache else dataset._read(key)
        state = compute_spatial_state_torch(torch.from_numpy(wave)).double()
        m = torch.tensor(row["active_mask"]).unsqueeze(-1)
        sums += state * m
        squares += state.square() * m
        counts += m
    if not counts.all():
        raise ValueError("Missing active train stem for spatial reference")
    mean = sums / counts
    return mean.float(), ((squares / counts - mean.square()).clamp_min(0).sqrt()).float()


def _summarize(entries):
    # Each column is a per-example statistic. NaNs mark inapplicable metrics.
    categories = np.asarray(entries["category"])
    values = np.asarray(entries["values"])
    names = ("pan_mae", "width_mae", "direction_acc", "neutral_leakage", "neutral_failure_rate",
             "unrequested_mae", "neutral_intent_mae", "auto_direction_acc")
    def group(rows):
        return {k: float(np.nanmean(col)) if np.isfinite(col).any() else None
                for k,col in zip(names, rows.T)}
    result = group(values)
    result["by_category"] = {k: group(values[categories == k]) for k in CATEGORIES if (categories == k).any()}
    result["macro_mae"] = float(np.mean([(v["pan_mae"] + v["width_mae"]) * .5
                                        for v in result["by_category"].values()]))
    result["count"] = len(values)
    return result


@torch.no_grad()
def evaluate(model, loader, device, *, rule=False):
    model.eval()
    entries = {k: defaultdict(list) for k in MODES}
    empty_intent = torch.zeros(1, 4, 2, device=device) if rule else model.text([""], device)
    for batch in loader:
        x, intent, mask = prepare_batch(batch, device)
        state = compute_spatial_state_torch(x)
        if rule:
            pred_intent = torch.from_numpy(np.stack([parse_prompt_to_spatial(t) for t in batch["prompt"]])).to(device)
            pred_state = state
        else:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                out = model(x, batch["prompt"], mask)
            pred_intent, pred_state = out["intent"], out["state"]
        for mode, gamma in MODES.items():
            target = compute_pan_target_torch(intent, state, model.reference, mask, gamma)
            pred = compute_pan_target_torch(pred_intent, pred_state, model.reference, mask, gamma)
            blank = compute_pan_target_torch(empty_intent, pred_state, model.reference, mask, gamma)
            errors = (pred - target).abs()
            counts = mask.sum(1).clamp_min(1)
            mae = (errors * mask[..., None]).sum(1) / counts[:, None]
            t = target - target.new_tensor([0., 1.])
            p = pred - pred.new_tensor([0., 1.])
            active_direction = mask[..., None] & (t.abs() > NEUTRAL_TOLERANCE)
            requested = active_direction & (intent.abs() > NEUTRAL_TOLERANCE)
            auto_only = active_direction & (intent == 0)
            correct = p.sign() == t.sign()
            acc = (correct & requested).sum((1, 2)) / requested.sum((1, 2))
            auto_acc = (correct & auto_only).sum((1, 2)) / auto_only.sum((1, 2))
            diff = (pred - blank).abs() * mask[..., None]
            neutral = torch.tensor([c == "neutral" for c in batch["category"]], device=device)
            leakage = (diff.sum((1, 2)) / (2 * counts)).masked_fill(~neutral, torch.nan)
            failure = (diff.amax((1, 2)) > NEUTRAL_TOLERANCE).float().masked_fill(~neutral, torch.nan)
            untouched = (intent == 0) & mask[..., None]
            unrequested = (errors * untouched).sum((1, 2)) / untouched.sum((1, 2))
            neutral_intent = ((pred_intent.abs() * mask[..., None]).sum((1, 2)) / (2 * counts)).masked_fill(~neutral, torch.nan)
            values = torch.stack((*mae.unbind(-1), acc, leakage, failure, unrequested, neutral_intent, auto_acc), -1)
            entries[mode]["values"].extend(values.cpu().numpy())
            entries[mode]["category"].extend(batch["category"])
    return {k: _summarize(v) for k,v in entries.items()}


@torch.no_grad()
def contrast_checks(model, loader, device, sample_count=64):
    """Run the same fixed sequence of paired interventions at any evaluation batch size."""
    model.eval()
    seen = guitar_ok = guitar_count = drum_ok = drum_count = drift_count = 0
    drift_sum = 0.
    for batch in loader:
        x, _, mask = prepare_batch(batch, device)
        n = min(len(x), sample_count - seen)
        x, mask = x[:n], mask[:n]
        left = model(x, ["geser gitar sedikit ke kiri"] * n, mask, 0.)["controls"]
        right = model(x, ["geser gitar sedikit ke kanan"] * n, mask, 0.)["controls"]
        active_guitar = mask[:, 3]
        guitar_ok += int(((left[:, 3, 0] < 0) & (right[:, 3, 0] > 0) & active_guitar).sum())
        guitar_count += int(active_guitar.sum())
        unchanged = mask.unsqueeze(-1).expand_as(left).clone()
        unchanged[:, 3, 0] = False
        drift_sum += float((left - right).abs()[unchanged].double().sum())
        drift_count += int(unchanged.sum())

        pans = torch.zeros_like(mask, dtype=x.dtype)
        pans[:, 1] = -.8
        shifted = apply_stereo_pan_torch(x, pans)
        mirrored = shifted.flip(-2)
        blank = x.new_zeros(n, 4, 2)
        oracle_a = compute_pan_target_torch(blank, compute_spatial_state_torch(shifted),
                                            model.reference, mask)[:, 1, 0]
        oracle_b = compute_pan_target_torch(blank, compute_spatial_state_torch(mirrored),
                                            model.reference, mask)[:, 1, 0]
        eligible = (mask[:, 1] & (oracle_a.sign() != oracle_b.sign())
                    & (oracle_a.abs() > NEUTRAL_TOLERANCE) & (oracle_b.abs() > NEUTRAL_TOLERANCE))
        a = model(shifted, [""] * n, mask)["controls"][:, 1, 0]
        b = model(mirrored, [""] * n, mask)["controls"][:, 1, 0]
        drum_ok += int(((a.sign() == oracle_a.sign()) & (b.sign() == oracle_b.sign()) & eligible).sum())
        drum_count += int(eligible.sum())
        seen += n
        if seen == sample_count:
            break
    return {"guitar_left_right_success": guitar_ok / guitar_count if guitar_count else None,
            "drum_auto_reversal_success": drum_ok / drum_count if drum_count else None,
            "other_controls_drift": drift_sum / drift_count if drift_count else None,
            "examples": seen, "drum_pairs": drum_count, "guitar_pairs": guitar_count}


@torch.no_grad()
def calibrate_gate_threshold(
    model,
    loader,
    device,
    candidates=(0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
):
    """Select the per-control gate threshold strictly on validation (zero test peeking).

    Prefers thresholds achieving validation neutral_failure_rate <= 0.015 (1.5%), then
    minimizes a joint validation objective balancing macro_mae and prompt_only direction_acc
    so calibration never sacrifices substantial spatial recall for a negligible MAE tick.
    """
    if getattr(model.text, "control_gate", None) is None:
        return {
            "threshold": model.gate_threshold,
            "validation_macro_mae": None,
            "neutral_failure_rate": None,
            "validation_direction_acc": None,
        }

    model.eval()
    cached_batches = []
    for batch in loader:
        x, intent, mask = prepare_batch(batch, device)
        state = compute_spatial_state_torch(x)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            raw_intent, gate_logits = model.text.forward_with_gate(batch["prompt"], device)[1:]
            pred_state = model.reference.expand_as(raw_intent) if model.encoder is None else model.predict_stereo_state(x)
        nonempty = torch.tensor([bool(p.strip()) for p in batch["prompt"]], device=device).view(-1, 1, 1)
        cached_batches.append((
            raw_intent.float(),
            gate_logits.sigmoid().float(),
            nonempty,
            pred_state.float(),
            state.float(),
            intent.float(),
            mask,
            batch["category"],
        ))

    best_choice = None
    for thr in candidates:
        mode_scores = []
        max_nfr = 0.0
        prompt_dir_acc = None
        for mode, gamma in MODES.items():
            entries = defaultdict(list)
            for raw_i, probs, nonempty, pred_state, state, intent, mask, cats in cached_batches:
                pred_intent = torch.where((probs >= float(thr)) & nonempty, raw_i, torch.zeros_like(raw_i))
                empty_intent = torch.zeros_like(raw_i)
                target = compute_pan_target_torch(intent, state, model.reference, mask, gamma)
                pred = compute_pan_target_torch(pred_intent, pred_state, model.reference, mask, gamma)
                blank = compute_pan_target_torch(empty_intent, pred_state, model.reference, mask, gamma)
                errors = (pred - target).abs()
                counts = mask.sum(1).clamp_min(1)
                mae = (errors * mask[..., None]).sum(1) / counts[:, None]
                t = target - target.new_tensor([0., 1.])
                p = pred - pred.new_tensor([0., 1.])
                active_direction = mask[..., None] & (t.abs() > NEUTRAL_TOLERANCE)
                requested = active_direction & (intent.abs() > NEUTRAL_TOLERANCE)
                correct = p.sign() == t.sign()
                acc = (correct & requested).sum((1, 2)) / requested.sum((1, 2))
                diff = (pred - blank).abs() * mask[..., None]
                neutral = torch.tensor([c == "neutral" for c in cats], device=device)
                failure = (diff.amax((1, 2)) > NEUTRAL_TOLERANCE).float().masked_fill(~neutral, torch.nan)
                nan_col = torch.full((len(cats),), float("nan"), device=device)
                values = torch.stack((*mae.unbind(-1), acc, nan_col, failure, nan_col, nan_col, nan_col), -1)
                entries["values"].extend(values.cpu().numpy())
                entries["category"].extend(cats)
            summary = _summarize(entries)
            mode_scores.append(summary["macro_mae"])
            if mode == "prompt_only":
                prompt_dir_acc = summary["direction_acc"]
            nfr = summary["neutral_failure_rate"]
            if nfr is not None:
                max_nfr = max(max_nfr, float(nfr))
        avg_mae = float(sum(mode_scores) / len(mode_scores))
        dir_acc_val = float(prompt_dir_acc) if prompt_dir_acc is not None else 0.0
        # Primary guard: validation neutral_failure_rate <= 1.5%, then balance macro_mae and spatial recall.
        utility = avg_mae + 0.10 * (1.0 - dir_acc_val)
        key = (0 if max_nfr <= 0.015 else 1, round(max_nfr, 4) if max_nfr > 0.015 else 0.0, utility)
        if best_choice is None or key < best_choice[0]:
            best_choice = (key, float(thr), avg_mae, max_nfr, prompt_dir_acc)

    _, chosen_thr, chosen_mae, chosen_nfr, chosen_dir_acc = best_choice
    model.set_gate_threshold(chosen_thr)
    return {
        "threshold": chosen_thr,
        "validation_macro_mae": chosen_mae,
        "neutral_failure_rate": chosen_nfr,
        "validation_direction_acc": float(chosen_dir_acc) if chosen_dir_acc is not None else None,
    }
