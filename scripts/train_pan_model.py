"""Train Stage 3A, then run frozen holdout evaluation with --evaluate. Use python -m."""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.build_stereo_cache import CACHE
from scripts.train_production_ast import _build_warmup_cosine_scheduler, seed_everything
from wadidaw.data.musdb import ROOT
from wadidaw.data.pan_prompts import PanHoldoutGuard, build_pan_manifests
from wadidaw.dsp_pan import compute_spatial_state_torch
from wadidaw.models.pan_probe import (PanProbeModel, compute_pan_loss, export_pan_hf_assets,
                                      load_pan_probe_checkpoint)
from wadidaw.training.pan import (PanDataset, calibrate_gate_threshold, contrast_checks, evaluate,
                                  prepare_batch, train_reference)


def atomic_file(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        write(name)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def save_json(path, value):
    atomic_file(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8"))


def save_history(path, rows):
    def write(dest):
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    atomic_file(path, write)


def snapshot_path(folder, epoch):
    return Path(folder) / "best_epochs" / f"epoch_{epoch:03d}.pt"


def committed_epoch(folder):
    # Meta tensors + mmap read the checkpoint metadata without allocating optimizer weights.
    state = torch.load(Path(folder) / "last.pt", map_location="meta", mmap=True, weights_only=True)
    return state["best_epoch"]


def recover_best(folder, epoch=None):
    folder = Path(folder)
    candidate = snapshot_path(folder, committed_epoch(folder) if epoch is None else epoch)
    if not candidate.is_file():
        raise FileNotFoundError(f"Missing committed spatial checkpoint: {candidate}")
    alias = folder / "best.pt"
    if alias.exists() and alias.samefile(candidate):
        return alias

    def link_or_copy(path):
        path.unlink()
        try:
            os.link(candidate, path)
        except OSError:
            shutil.copyfile(candidate, path)

    atomic_file(alias, link_or_copy)
    return alias


def prune_snapshots(folder, epoch):
    selected = snapshot_path(folder, epoch)
    for snapshot in selected.parent.glob("epoch_*.pt"):
        if snapshot != selected:
            snapshot.unlink()


def backup_run(out, dest, epoch=None):
    out, dest = Path(out), Path(dest)
    epoch = committed_epoch(out) if epoch is None else epoch
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out / "hf_assets", dest / "hf_assets", dirs_exist_ok=True)
    source = snapshot_path(out, epoch)
    target = snapshot_path(dest, epoch)
    # Publish the immutable weights before the transaction that references them.
    if not target.exists() or (source.stat().st_size, source.stat().st_mtime_ns) != (
            target.stat().st_size, target.stat().st_mtime_ns):
        atomic_file(target, lambda p: shutil.copy2(source, p))
    for name in ("history.csv", "summary.json", "evaluation.json", "last.pt"):
        if (out / name).is_file():
            atomic_file(dest / name, lambda path: shutil.copyfile(out / name, path))
    prune_snapshots(dest, epoch)


def data_signature(records):
    digest = hashlib.sha256()
    for split in sorted(records):
        digest.update(json.dumps(records[split], sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def train_pan_model(*, encoder, out_dir, waveform_dir=CACHE, records=None, epochs=12,
                    batch_size=16, effective_batch=16, seed=42, device=None, preload=False,
                    resume=False, backup_dir=None, hf_assets_dir=None, load_pretrained_weights=True,
                    patience=4, dynamic=True, stop_after=None, init_audio_from=None, freeze_audio=False,
                    dropout=0.30, freeze_bert_layers=6):
    if epochs < 1 or batch_size < 1 or effective_batch < 1 or effective_batch % batch_size or patience < 1:
        raise ValueError("Expected positive epochs, patience, and a batch size dividing effective batch")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(seed)
    records = records if records is not None else build_pan_manifests()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if resume and backup_dir and not (out/"last.pt").exists() and (Path(backup_dir)/"last.pt").is_file():
        backup_run(Path(backup_dir), out)
    last = out/"last.pt"
    if not resume and (last.exists() or (out/"best.pt").exists()):
        raise FileExistsError(f"Existing run at {out}; use --resume or another output directory")
    meta = dict(encoder=encoder, epochs=epochs, seed=seed, effective_batch=effective_batch,
                dynamic=dynamic, patience=patience, freeze_audio=bool(freeze_audio),
                dropout=float(dropout), freeze_bert_layers=int(freeze_bert_layers),
                manifest_hash=data_signature(records))
    saved = torch.load(last, map_location="cpu", weights_only=True) if resume and last.is_file() else None
    if saved and saved["run"] != meta:
        raise ValueError("Resume configuration or dataset differs from the original run")
    guard = PanHoldoutGuard.from_records([v for k,v in records.items() if k != "train"])
    train = PanDataset(records["train"], waveform_dir, preload=preload, seed=seed, dynamic=dynamic, guard=guard)
    val = DataLoader(PanDataset(records["validation"], waveform_dir, preload=preload), batch_size=batch_size)
    probe_rows = []
    probe_rng = np.random.default_rng(2026)
    for category in ("pan", "width", "soundstage", "mixed", "neutral"):
        group = [r for r in records["train"] if r["category"] == category]
        probe_rows.extend(group[i] for i in probe_rng.choice(len(group), min(32, len(group)), replace=False))
    probe = DataLoader(PanDataset(probe_rows, waveform_dir), batch_size=batch_size)
    init_cfg = saved["config"] if saved else {"dropout": float(dropout), "freeze_bert_layers": int(freeze_bert_layers)}
    model = PanProbeModel(encoder, config=init_cfg,
                          hf_assets_dir=out/"hf_assets" if saved else hf_assets_dir,
                          load_pretrained_weights=load_pretrained_weights and not saved).to(device)
    if saved:
        model.load_state_dict(saved["state_dict"])
    else:
        if init_audio_from is not None and encoder == "stereo_cnn":
            model.load_audio_branch_from(init_audio_from)
        model.set_reference_stats(*train_reference(train))
        export_pan_hf_assets(model, out/"hf_assets")
    if freeze_audio and model.encoder is not None:
        for mod in (model.encoder, model.spatial_mlp, model.stem_embedding, model.state_head):
            mod.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.build_param_groups())
    scheduler = _build_warmup_cosine_scheduler(optimizer, epochs * math.ceil(len(train)/effective_batch), .1)
    history, best, best_epoch = [], float("inf"), 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best, best_epoch = saved["history"], saved["best"], saved["best_epoch"]
        recover_best(out, best_epoch)
        save_history(out / "history.csv", history)
        save_json(out / "summary.json", {**meta, "best_epoch": best_epoch,
                                         "best_validation_macro_mae": best, "history": history})
        del saved
    for epoch in range(len(history) + 1, min(epochs, stop_after or epochs) + 1):
        if len(history) - best_epoch >= patience:
            break
        train.epoch = epoch if dynamic else 0
        seed_everything(seed + epoch)
        loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(seed + epoch))
        model.train()
        if freeze_audio and model.encoder is not None:
            for mod in (model.encoder, model.spatial_mlp, model.stem_embedding, model.state_head):
                mod.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, seen = 0., 0
        for idx, batch in enumerate(loader):
            x, intent, mask = prepare_batch(batch, device)
            neutral = torch.tensor([c == "neutral" for c in batch["category"]], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda" and torch.cuda.is_bf16_supported()):
                pred = model(x, batch["prompt"], mask)
            loss = compute_pan_loss(pred, x, intent, mask, model.reference, neutral)
            # Correct also for a short last accumulation group.
            denom = min(effective_batch, len(train) - seen // effective_batch * effective_batch)
            (loss * (len(x) / denom)).backward()
            seen += len(x)
            if seen % effective_batch == 0 or idx + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach()) * len(x)
        metrics = evaluate(model, val, device)
        train_metrics = evaluate(model, probe, device)
        train_score = sum(v["macro_mae"] for v in train_metrics.values()) / len(train_metrics)
        score = sum(mode["macro_mae"] for mode in metrics.values()) / len(metrics)
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_probe_macro_mae": train_score,
                        "validation_macro_mae": score, "generalization_gap": score - train_score,
                        **{k+"_"+metric: v[metric] for k,v in metrics.items()
                           for metric in ("pan_mae","width_mae","direction_acc","neutral_leakage",
                                          "neutral_failure_rate","neutral_intent_mae","auto_direction_acc")}})
        if score < best:
            best, best_epoch = score, epoch
            atomic_file(snapshot_path(out, epoch), lambda path: torch.save(model.payload(), path))
        checkpoint = {**model.payload(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "run": meta, "best": best, "best_epoch": best_epoch, "history": history}
        atomic_file(last, lambda path: torch.save(checkpoint, path))
        recover_best(out, best_epoch)
        prune_snapshots(out, best_epoch)
        save_history(out/"history.csv", history)
        save_json(out/"summary.json", {**meta, "best_epoch": best_epoch, "best_validation_macro_mae": best,
                                      "history": history})
        if backup_dir:
            backup_run(out, Path(backup_dir), best_epoch)
        val_dir = metrics["prompt_only"]["direction_acc"]
        val_dir_str = f"{val_dir:.4f}" if val_dir is not None else "n/a"
        print(
            f"{encoder} seed={seed} epoch={epoch} loss={loss_sum/seen:.4f} "
            f"val_macro_mae={score:.4f} gap={score - train_score:+.4f} val_dir_acc={val_dir_str}",
            flush=True,
        )

    calibration = None
    finished = len(history) >= epochs or (len(history) - best_epoch >= patience)
    if finished and best_epoch > 0 and model.text.use_gate:
        best_model, _ = load_pan_probe_checkpoint(recover_best(out, best_epoch), device=device)
        calibration = calibrate_gate_threshold(best_model, val, device)
        if calibration["validation_macro_mae"] is not None:
            best = float(calibration["validation_macro_mae"])
        atomic_file(snapshot_path(out, best_epoch), lambda path: torch.save(best_model.payload(), path))
        recover_best(out, best_epoch)
        save_json(
            out / "summary.json",
            {
                **meta,
                "best_epoch": best_epoch,
                "best_validation_macro_mae": best,
                "gate_calibration": calibration,
                "history": history,
            },
        )
        if backup_dir:
            backup_run(out, Path(backup_dir), best_epoch)
        cal_dir = calibration.get("validation_direction_acc")
        cal_dir_str = f"{cal_dir:.4f}" if cal_dir is not None else "n/a"
        print(
            f"{encoder} seed={seed} calibrated gate_threshold={calibration['threshold']:.2f} "
            f"val_macro_mae={best:.4f} val_dir_acc={cal_dir_str} val_nfr={calibration['neutral_failure_rate']}",
            flush=True,
        )

    return {
        **meta,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_macro_mae": best,
        "gate_calibration": calibration,
    }


def evaluate_run(out, records, waveform_dir, batch_size, device, preload=False):
    out, device = Path(out), torch.device(device)
    model, _ = load_pan_probe_checkpoint(recover_best(out) if (out / "last.pt").is_file() else out / "best.pt", device)
    result = {"spatial_rule_fallback": {}}
    for split in ("validation", "test_synthetic_pan", "test_curated_pan"):
        ds = PanDataset(records[split], waveform_dir, preload=preload)
        loader = DataLoader(ds, batch_size=batch_size)
        result[split] = evaluate(model, loader, device)
        result["spatial_rule_fallback"][split] = evaluate(model, loader, device, rule=True)
        if split == "test_curated_pan":
            result["paired_controls"] = contrast_checks(model, loader, device)
    save_json(out/"evaluation.json", result)
    return result


def preflight(encoder, records, directory, device, *, hf_assets_dir=None, pretrained=True, steps=120):
    """Fit 32 fixed train examples before a long run. Discard these weights."""
    seed_everything(42)
    ds = PanDataset(records["train"], directory, preload=False)
    # Each source appears with all four instructions; audio cannot reveal the requested direction.
    rows = []
    seen = set()
    for i,row in enumerate(ds.records):
        if row["audio_path"] in seen or not all(row["active_mask"]):
            continue
        seen.add(row["audio_path"])
        example = ds[i]
        for text, axis, value in (("geser gitar ke kiri", 0, -.6), ("geser gitar ke kanan", 0, .6),
                                  ("buat gitar lebih sempit", 1, -.6), ("buat gitar lebih lebar", 1, .6)):
            intent = torch.zeros(4, 2)
            intent[3, axis] = value
            rows.append({**example, "prompt": text, "intent": intent})
        if len(rows) == 32:
            break
    if len(rows) != 32:
        raise ValueError("Preflight needs eight distinct fully active training excerpts")
    model = PanProbeModel(encoder, hf_assets_dir=hf_assets_dir, load_pretrained_weights=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.build_param_groups())
    batch = torch.utils.data.default_collate(rows)
    # Short aligned segments keep this check usable on CPU.
    audio = batch["wave"][..., :4096].float().to(device)
    mask, target = batch["mask"].to(device), batch["intent"].to(device)
    model.set_reference_stats(compute_spatial_state_torch(audio).mean(0), torch.ones(4, 2))
    def measure():
        model.eval()
        with torch.no_grad():
            intent = model(audio, batch["prompt"], mask, 0.)["intent"]
            select = target != 0
            return (intent-target).abs().mean().item(), (intent[select].sign()==target[select].sign()).float().mean().item()
    initial, _ = measure()
    for step in range(steps):
        model.train()
        idx = [(step * 4 + j) % len(rows) for j in range(4)]
        pred = model(audio[idx], [rows[j]["prompt"] for j in idx], mask[idx], 0.)
        loss = compute_pan_loss(pred, audio[idx], target[idx], mask[idx], model.reference,
                                torch.zeros(4, dtype=torch.bool, device=device), 0.)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    final, direction = measure()
    result = {"initial_intent_mae": initial, "final_intent_mae": final, "direction_acc": direction}
    if final > initial * .5 or direction < .95:
        raise RuntimeError(f"32-example fit failed: {result}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", choices=("text_only","stereo_cnn"), default="stereo_cnn")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--effective-batch", type=int)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--backup-dir", type=Path)
    p.add_argument("--waveform-dir", type=Path, default=CACHE)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preload", action="store_true")
    p.add_argument("--init-audio-from", type=Path, default=None)
    p.add_argument("--freeze-audio", action="store_true")
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--freeze-bert-layers", type=int, default=6)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    out = args.out_dir or ROOT/"outputs/pan_v2_1"/args.encoder/f"seed_{args.seed}"
    batch = args.batch_size or (32 if args.encoder=="text_only" else 16)
    effective = args.effective_batch or batch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = build_pan_manifests()
    if args.preflight:
        print(preflight(args.encoder, records, args.waveform_dir, device))
        return
    while True:
        try:
            if args.evaluate:
                evaluate_run(out, records, args.waveform_dir, batch, device, args.preload)
                if args.backup_dir:
                    backup_run(out, args.backup_dir)
            else:
                train_pan_model(encoder=args.encoder, records=records, out_dir=out, waveform_dir=args.waveform_dir,
                                epochs=args.epochs, patience=args.patience, batch_size=batch, effective_batch=effective, seed=args.seed,
                                device=device, preload=args.preload, resume=args.resume, backup_dir=args.backup_dir,
                                init_audio_from=args.init_audio_from, freeze_audio=args.freeze_audio,
                                dropout=args.dropout, freeze_bert_layers=args.freeze_bert_layers)
            return
        except torch.OutOfMemoryError:
            if device.type != "cuda" or batch == 1:
                raise
        # Release the exception traceback before reconstructing the model and optimizer.
        batch = next(b for b in range(batch//2, 0, -1) if effective % b == 0)
        gc.collect()
        torch.cuda.empty_cache()
        args.resume = True
        print(f"CUDA OOM: retry batch={batch}, effective batch={effective}", flush=True)


if __name__ == "__main__":
    main()
