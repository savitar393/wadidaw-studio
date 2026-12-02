"""Post-training error analysis and 44.1 kHz audio clipping evaluation for EncoderProbeModel.

Works with any checkpoint produced by `notebooks/1_audio_encoder_experiment_unified.ipynb`
(e.g., `bimodal_final_ast_seed42.pt`) or `scripts/train_production_ast.py`
(e.g., `ast_indobert_prod_best.pt`).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from wadidaw.app.inference import apply_headroom_limiter
from wadidaw.data.features import GAIN_MAX_DB, GAIN_MIN_DB
from wadidaw.data.musdb import (
    MUSDB_ROOT,
    ROOT,
    SPLIT_MANIFEST_PATH,
    load_excerpt_stems_44k,
    load_split_manifest,
    render_gain_staged_mix,
)
from wadidaw.data.prompts import STEM_NAMES
from wadidaw.models.encoder_probe import load_encoder_probe_checkpoint
from wadidaw.training.evaluate import (
    _compute_mix_8band_and_64mel_db,
    compute_regression_and_spectral_metrics,
)
from scripts.train_production_ast import (
    DEFAULT_MEL_POWER_FILE,
    DEFAULT_OUT_DIR,
    DEFAULT_WAVEFORM_DIR,
    ProductionWaveformDataset,
    build_or_load_stem_mel_power,
    ensure_prompts_full_manifests,
    load_manifest_records,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _song_dirs() -> dict[str, Path]:
    if not SPLIT_MANIFEST_PATH.is_file() or not MUSDB_ROOT.is_dir():
        return {}
    manifest = load_split_manifest(SPLIT_MANIFEST_PATH)
    mapping: dict[str, Path] = {}
    for members in manifest["splits"].values():
        for member in members:
            candidate = MUSDB_ROOT / str(member["relative_dir"])
            if candidate.is_dir():
                mapping[str(member["song"])] = candidate
    return mapping


@torch.no_grad()
def evaluate_production_checkpoint(
    checkpoint_path: Path | str,
    *,
    splits: tuple[str, ...] = ("test_human", "test_synthetic"),
    waveform_dir: Path = DEFAULT_WAVEFORM_DIR,
    mel_power_file: Path = DEFAULT_MEL_POWER_FILE,
    out_dir: Path = DEFAULT_OUT_DIR / "eval",
    batch_size: int = 8,
    device: str = "auto",
    limit: int | None = None,
    target_peak_dbfs: float = -1.0,
) -> dict[str, Any]:
    """Run per-stem, per-prompt, per-song error analysis and optional 44.1 kHz clipping audit."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    model, payload = load_encoder_probe_checkpoint(checkpoint_path, device=dev)
    manifests = ensure_prompts_full_manifests()
    active_paths = [manifests[s] for s in splits if s in manifests and manifests[s].is_file()]
    mel_map = build_or_load_stem_mel_power(active_paths, waveform_dir, mel_power_file)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    song_dirs = _song_dirs()

    overall_rows: list[dict[str, Any]] = []
    stem_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    song_rows: list[dict[str, Any]] = []
    worst_rows: list[dict[str, Any]] = []
    clipping_summary_rows: list[dict[str, Any]] = []

    for split in splits:
        mpath = manifests.get(split)
        if mpath is None or not mpath.is_file():
            continue
        records = load_manifest_records(mpath)
        if limit is not None:
            records = records[:limit]

        ds = ProductionWaveformDataset(records, waveform_dir, mel_map, is_train=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        g_preds, g_trues, l_trues, r_trues, masks = [], [], [], [], []
        b8_preds, b8_trues, m64_preds, m64_trues = [], [], [], []

        for batch in loader:
            wf = batch["waveform"].to(device=dev, dtype=torch.float32)
            mask = batch["active_mask"].to(device=dev)
            out = model(wf, batch["prompt"], active_mask=mask, clamp_output=True)
            gp = out["gains_pred"].detach().cpu().numpy()
            gt = batch["gains_db"].numpy()
            mk = batch["active_mask"].numpy()
            mp = batch["stem_mel_power"].numpy()
            b8p, m64p = _compute_mix_8band_and_64mel_db(mp, gp, mk)
            b8t, m64t = _compute_mix_8band_and_64mel_db(mp, gt, mk)

            g_preds.append(gp)
            g_trues.append(gt)
            l_trues.append(batch["loudness_db"].numpy())
            r_trues.append(batch["balance_target"].numpy())
            masks.append(mk)
            b8_preds.append(b8p)
            b8_trues.append(b8t)
            m64_preds.append(m64p)
            m64_trues.append(m64t)

        gp_arr = np.concatenate(g_preds, axis=0)
        gt_arr = np.concatenate(g_trues, axis=0)
        lt_arr = np.concatenate(l_trues, axis=0)
        rt_arr = np.concatenate(r_trues, axis=0)
        mk_arr = np.concatenate(masks, axis=0)
        b8p_arr = np.concatenate(b8_preds, axis=0)
        b8t_arr = np.concatenate(b8_trues, axis=0)
        m64p_arr = np.concatenate(m64_preds, axis=0)
        m64t_arr = np.concatenate(m64_trues, axis=0)

        overall = compute_regression_and_spectral_metrics(
            gp_arr, gt_arr, lt_arr, rt_arr, mk_arr, b8p_arr, b8t_arr, m64p_arr, m64t_arr
        )
        sat = float(
            100.0
            * np.logical_and(
                np.isclose(gp_arr, GAIN_MIN_DB, atol=1e-6) | np.isclose(gp_arr, GAIN_MAX_DB, atol=1e-6),
                mk_arr,
            ).sum()
            / max(int(mk_arr.sum()), 1)
        )
        overall_rows.append({"split": split, "gain_saturation_pct": round(sat, 2), **overall})

        for stem_idx, stem_name in enumerate(STEM_NAMES):
            sm = mk_arr[:, stem_idx]
            err = np.abs(gp_arr[:, stem_idx] - gt_arr[:, stem_idx])[sm]
            stem_rows.append(
                {
                    "split": split,
                    "stem": stem_name,
                    "n_active": int(sm.sum()),
                    "mae_db": overall["mae_per_stem_db"][stem_name],
                    "rmse_db": overall["rmse_per_stem_db"][stem_name],
                    "success_rate_1db": round(float(100.0 * np.mean(err < 1.0)) if len(err) else 0.0, 2),
                }
            )

        # Per prompt template
        by_tpl: dict[str, list[int]] = defaultdict(list)
        by_song: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            by_tpl[str(rec.get("prompt_template", "unknown"))].append(idx)
            by_song[str(rec["song"])].append(idx)

        for tpl, idxs in sorted(by_tpl.items()):
            sel = np.asarray(idxs, dtype=int)
            m = compute_regression_and_spectral_metrics(
                gp_arr[sel], gt_arr[sel], lt_arr[sel], rt_arr[sel], mk_arr[sel],
                b8p_arr[sel], b8t_arr[sel], m64p_arr[sel], m64t_arr[sel],
            )
            prompt_rows.append({"split": split, "prompt_template": tpl, **m})

        for song, idxs in sorted(by_song.items()):
            sel = np.asarray(idxs, dtype=int)
            m = compute_regression_and_spectral_metrics(
                gp_arr[sel], gt_arr[sel], lt_arr[sel], rt_arr[sel], mk_arr[sel],
                b8p_arr[sel], b8t_arr[sel], m64p_arr[sel], m64t_arr[sel],
            )
            song_rows.append({"split": split, "song": song, **m})

        sample_mae = np.abs(gp_arr - gt_arr).sum(axis=1) / np.maximum(mk_arr.sum(axis=1), 1)
        for idx in np.argsort(sample_mae)[::-1][:15]:
            rec = records[int(idx)]
            worst_rows.append(
                {
                    "split": split,
                    "id": str(rec["id"]),
                    "song": str(rec["song"]),
                    "prompt_template": str(rec.get("prompt_template", "")),
                    "sample_mae_db": round(float(sample_mae[idx]), 4),
                    "prompt": str(rec["prompt"]),
                }
            )

        # Optional 44.1 kHz audio peak/clipping audit on `test_human` when raw MUSDB stems exist
        if split == "test_human" and song_dirs:
            per_cond: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for idx, rec in enumerate(records):
                sdir = song_dirs.get(str(rec["song"]))
                if sdir is None:
                    continue
                stems = load_excerpt_stems_44k(
                    sdir,
                    start_sec=float(rec["excerpt_start_sec"]),
                    duration_sec=float(rec.get("duration_sec", 8.0)),
                )
                mk = mk_arr[idx]
                for cond, gains in (
                    ("no_op", np.zeros(4, dtype=np.float32)),
                    ("pred_raw", gp_arr[idx]),
                    ("true_gain", gt_arr[idx]),
                ):
                    r = render_gain_staged_mix(stems, gains, active_mask=mk)
                    per_cond[cond].append(
                        (float(r["metrics"]["peak_dbfs"]), float(r["metrics"]["clipping_rate"]) * 100.0)
                    )
                    if cond == "pred_raw":
                        _, lim_m = apply_headroom_limiter(r["mix"], target_peak_dbfs=target_peak_dbfs)
                        per_cond["pred_limited"].append(
                            (float(lim_m["peak_dbfs"]), float(lim_m["clipping_rate"]) * 100.0)
                        )
            for cond, vals in sorted(per_cond.items()):
                peaks = [v[0] for v in vals]
                clips = [v[1] for v in vals]
                clipping_summary_rows.append(
                    {
                        "split": split,
                        "condition": cond,
                        "n_samples": len(vals),
                        "peak_dbfs_mean": round(mean(peaks), 3),
                        "peak_dbfs_max": round(max(peaks), 3),
                        "clipping_rate_mean_pct": round(mean(clips), 4),
                        "samples_clipped_pct": round(100.0 * sum(1 for c in clips if c > 0.0) / len(clips), 2),
                    }
                )

    _write_csv(out_dir / "error_overall.csv", overall_rows)
    _write_csv(out_dir / "error_per_stem.csv", stem_rows)
    _write_csv(out_dir / "error_per_prompt.csv", prompt_rows)
    _write_csv(out_dir / "error_per_song.csv", song_rows)
    _write_csv(out_dir / "error_worst_samples.csv", worst_rows)
    if clipping_summary_rows:
        _write_csv(out_dir / "clipping_summary.csv", clipping_summary_rows)

    summary = {
        "checkpoint": str(checkpoint_path),
        "encoder": payload.get("encoder"),
        "best_epoch": payload.get("best_epoch"),
        "overall": overall_rows,
        "clipping": clipping_summary_rows,
        "out_dir": str(out_dir),
    }
    (out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Error analysis & clipping audit for EncoderProbeModel.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["test_human", "test_synthetic"])
    parser.add_argument("--waveform-dir", type=Path, default=DEFAULT_WAVEFORM_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "eval")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    res = evaluate_production_checkpoint(
        args.checkpoint,
        splits=tuple(args.splits),
        waveform_dir=args.waveform_dir,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        device=args.device,
        limit=args.limit,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
