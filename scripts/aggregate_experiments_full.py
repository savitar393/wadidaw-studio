"""Aggregate completed Phase 1-3 outputs in outputs/experiments_full/ into summary/.

Replicates the notebook's `PHASE = "report_only"` aggregation logic locally without
running any training or modifying existing `m*_phase*` run directories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wadidaw.data.prompts import STEM_NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = ROOT / "outputs" / "experiments_full"
ENCODERS: tuple[str, ...] = ("cnn_scratch", "ast", "mert", "beats")
PROTOCOL_VERSION = "experiments_full_ofat_ep5_3d7e718839d417d8"
MAX_EPOCHS = 5
TUNING_SEED = 42
BASE_HYPERPARAMS = {
    "lr_scratch": 1e-3,
    "lr_audio": 1e-4,
    "wd_audio": 1e-4,
    "lr_text": 1e-4,
    "text_hidden": 128,
}


def _run_dirs(experiment_root: Path) -> list[Path]:
    valid_names = {
        f"m{m}_{phase}"
        for m in (1, 2, 3, 4)
        for phase in ("phase1", "phase2", "phase3", "auto")
    }
    return sorted(
        d for d in experiment_root.iterdir() if d.is_dir() and d.name in valid_names
    )


def _find_files(experiment_root: Path, subdir: str, pattern: str) -> list[Path]:
    seen: dict[str, Path] = {}
    for run_dir in _run_dirs(experiment_root):
        target = run_dir / subdir
        if not target.is_dir():
            continue
        for file_path in sorted(target.glob(pattern)):
            if file_path.is_file():
                seen[file_path.name] = file_path
    return [seen[name] for name in sorted(seen)]


def _find_file(experiment_root: Path, subdir: str, filename: str) -> Path | None:
    matches = _find_files(experiment_root, subdir, filename)
    return matches[-1] if matches else None


def aggregate_experiments_full(
    experiment_root: Path = DEFAULT_EXPERIMENT_ROOT,
    protocol_version: str = PROTOCOL_VERSION,
) -> dict[str, object]:
    """Build combined CSV tables and PNG figures in `<experiment_root>/summary/`."""
    summary_dir = experiment_root / "summary"
    report_dir = summary_dir / "reports"
    fig_dir = summary_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Check completeness across all stages and Phase 3 test ablations
    missing: list[str] = []
    for enc in ENCODERS:
        for name in (f"stage1_audio_unimodal_{enc}.json", f"stage3_bimodal_audio_{enc}.json"):
            if _find_file(experiment_root, "stages", name) is None:
                missing.append(name)
    if _find_file(experiment_root, "stages", "stage2_text_unimodal.json") is None:
        missing.append("stage2_text_unimodal.json")

    stage3_entries = []
    for enc in ENCODERS:
        p = _find_file(experiment_root, "stages", f"stage3_bimodal_audio_{enc}.json")
        if p is not None:
            d = json.loads(p.read_text())
            if d.get("protocol_version") == protocol_version:
                stage3_entries.append(d)
    stage3_entries.sort(key=lambda item: float(item["best_val_mae_db"]))
    top2 = stage3_entries[:2]

    stage4_entries = []
    for item in top2:
        name = f"stage4_bimodal_text_{item['encoder']}.json"
        p = _find_file(experiment_root, "stages", name)
        if p is None:
            missing.append(name)
        else:
            d = json.loads(p.read_text())
            if d.get("protocol_version") == protocol_version:
                stage4_entries.append(d)

    winner_encoder = None
    if stage4_entries:
        stage4_entries.sort(key=lambda item: float(item["best_val_mae_db"]))
        winner_encoder = str(stage4_entries[0]["encoder"])
        for name in (
            "test_ablation_unimodal_audio.json",
            "test_ablation_unimodal_text.json",
            "test_ablation_bimodal_baseline.json",
            f"test_ablation_bimodal_final_{winner_encoder}.json",
            f"test_ablation_bimodal_text_only_inference_{winner_encoder}.json",
            f"test_ablation_bimodal_audio_only_inference_{winner_encoder}.json",
        ):
            if _find_file(experiment_root, "test_ablation", name) is None:
                missing.append(name)

    # 1. Table 1: Baseline ablation (validation, seed 42)
    baseline_rows = []
    for p in _find_files(experiment_root, "baseline", "baseline_*.json"):
        d = json.loads(p.read_text())
        if d.get("protocol_version") != protocol_version:
            continue
        v = d["validation"]
        baseline_rows.append(
            {
                "mode": d["mode"],
                "encoder": d["encoder"],
                "val_mae_db": v["mae_db"],
                "val_rmse_db": v["rmse_db"],
                "val_band_mae_db": v["band_mae_db"],
                "val_balance_mae_db": v["balance_mae_db"],
                "val_adherence_pct": v["instruction_adherence"],
                "best_epoch": d["best_epoch"],
                "train_sec": d["train_sec"],
                "baseline_params": json.dumps(d["baseline_params"], sort_keys=True),
            }
        )
    df_baseline = pd.DataFrame(baseline_rows)
    if not df_baseline.empty:
        df_baseline = df_baseline.sort_values(["mode", "val_mae_db"]).reset_index(drop=True)
        df_baseline.to_csv(report_dir / "table1_baseline_ablation.csv", index=False)

    # 2. Table 2: All OFAT trials (Stage 1-4)
    all_trials = []
    stage_rows = []
    for p in _find_files(experiment_root, "stages", "stage*_*.json"):
        if p.name == "stage4_winner.json":
            continue
        d = json.loads(p.read_text())
        if d.get("protocol_version") != protocol_version:
            continue
        all_trials.extend(d.get("trials", []))
        stage_rows.append(
            {
                "stage": d["stage"],
                "encoder": d["encoder"],
                "mode": d["mode"],
                "baseline_val_mae": d["baseline_val_mae_db"],
                "tuned_val_mae": d["best_val_mae_db"],
                "delta_mae_db": d["delta_mae_db"],
                "best_tuned_params": json.dumps(d["best_tuned_params"], sort_keys=True),
                "best_full_params": json.dumps(d["best_full_params"], sort_keys=True),
            }
        )

    df_ofat = pd.DataFrame(all_trials)
    if not df_ofat.empty:
        df_ofat.to_csv(report_dir / "table2_ofat_all_stages.csv", index=False)

    # 3. Table 3: Stage winners (baseline vs tuned, validation)
    df_stages = pd.DataFrame(stage_rows)
    if not df_stages.empty:
        df_stages = df_stages.sort_values(["stage", "tuned_val_mae"]).reset_index(drop=True)
        df_stages.to_csv(report_dir / "table3_stage_winners_val.csv", index=False)

    # 4. Table 4: Final test ablation (3 seeds, mean +- std)
    test_order = [
        "test_ablation_unimodal_audio.json",
        "test_ablation_unimodal_text.json",
        "test_ablation_bimodal_baseline.json",
    ]
    for enc in ENCODERS:
        test_order.extend(
            [
                f"test_ablation_bimodal_final_{enc}.json",
                f"test_ablation_bimodal_text_only_inference_{enc}.json",
                f"test_ablation_bimodal_audio_only_inference_{enc}.json",
            ]
        )
    test_order.extend(
        p.name for p in _find_files(experiment_root, "test_ablation", "test_ablation_unimodal_audio_same_encoder_*.json")
    )

    test_rows = []
    avail_test_files: list[Path] = []
    for fname in test_order:
        p = _find_file(experiment_root, "test_ablation", fname)
        if p is None:
            continue
        d = json.loads(p.read_text())
        if d.get("protocol_version") != protocol_version:
            continue
        avail_test_files.append(p)
        th = d.get("test_human", {})
        ts = d.get("test_synthetic", {})
        test_rows.append(
            {
                "variant": d["name"],
                "encoder": d["encoder"],
                "mode": d["mode"],
                "n_seeds": d["n_seeds"],
                "test_human_mae_mean": th.get("mae_db_mean"),
                "test_human_mae_std": th.get("mae_db_std"),
                "test_human_rmse_mean": th.get("rmse_db_mean"),
                "test_human_band_mae": th.get("band_mae_db_mean"),
                "test_human_success_1db": th.get("success_rate_1db_mean"),
                "test_human_adherence": th.get("instruction_adherence_mean"),
                "test_synth_mae_mean": ts.get("mae_db_mean"),
                "test_synth_mae_std": ts.get("mae_db_std"),
                "test_synth_band_mae": ts.get("band_mae_db_mean"),
                "test_synth_adherence": ts.get("instruction_adherence_mean"),
                **{
                    f"test_{split}_{metric}_{stat}": values.get(f"{metric}_{stat}")
                    for split, values in (("human", th), ("synth", ts))
                    for metric in ("balance_mae_db", "intent_direction_acc")
                    for stat in ("mean", "std")
                },
                "params": json.dumps(d.get("params", {}), sort_keys=True),
            }
        )

    df_test = pd.DataFrame(test_rows)
    if not df_test.empty:
        df_test.to_csv(report_dir / "table4_final_test_ablation.csv", index=False)

    # Copy canonical stage4_winner.json into summary/metadata.json for reference
    summary_meta = {
        "protocol_version": protocol_version,
        "winner_encoder": winner_encoder,
        "missing_files": missing,
        "counts": {
            "table1_rows": int(len(df_baseline)),
            "table2_rows": int(len(df_ofat)),
            "table3_rows": int(len(df_stages)),
            "table4_rows": int(len(df_test)),
        },
    }
    (summary_dir / "summary_metadata.json").write_text(
        json.dumps(summary_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Figures (180 DPI)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    saved_figs: list[Path] = []

    # Figure 1: Baseline vs Tuned Validation MAE (Stage 1-3)
    if not df_stages.empty:
        s1_map = df_stages[df_stages["stage"] == "stage1_audio_unimodal"].set_index("encoder").to_dict("index")
        s3_map = df_stages[df_stages["stage"] == "stage3_bimodal_audio"].set_index("encoder").to_dict("index")
        s2_row = df_stages[df_stages["stage"] == "stage2_text_unimodal"]
        encs_present = [e for e in ENCODERS if e in s1_map or e in s3_map]
        if encs_present:
            fig, ax = plt.subplots(figsize=(10, 4.8))
            x = np.arange(len(encs_present))
            w = 0.20
            series = [
                ("Audio-Only Baseline", [s1_map[e]["baseline_val_mae"] if e in s1_map else np.nan for e in encs_present], "#94a3b8"),
                ("Audio-Only Tuned (S1)", [s1_map[e]["tuned_val_mae"] if e in s1_map else np.nan for e in encs_present], "#3b82f6"),
                ("Bimodal Baseline", [s3_map[e]["baseline_val_mae"] if e in s3_map else np.nan for e in encs_present], "#fbbf24"),
                ("Bimodal Audio-Tuned (S3)", [s3_map[e]["tuned_val_mae"] if e in s3_map else np.nan for e in encs_present], "#10b981"),
            ]
            for idx, (label, vals, color) in enumerate(series):
                bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=color, edgecolor="white")
                for b, v in zip(bars, vals):
                    if np.isfinite(v):
                        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
            if not s2_row.empty:
                t_val = float(s2_row.iloc[0]["tuned_val_mae"])
                ax.axhline(t_val, color="#ef4444", linestyle="--", linewidth=1.4, label=f"Text-Only Tuned S2 ({t_val:.2f} dB)")
            ax.set_xticks(x)
            ax.set_xticklabels(encs_present)
            ax.set_ylabel("Validation MAE (dB) - lebih rendah lebih baik")
            ax.set_title("Perbandingan Validation MAE: Baseline vs Tuned (Stage 1-3)")
            ax.legend(frameon=False, ncol=2, loc="upper right")
            fig.tight_layout()
            fig1_path = fig_dir / "fig1_baseline_vs_tuned_val.png"
            fig.savefig(fig1_path, dpi=180)
            plt.close(fig)
            saved_figs.append(fig1_path)

    # Figure 2: OFAT Sensitivity (Stage 1-4)
    if not df_ofat.empty:
        stage_knob_pairs = list(df_ofat[["stage", "knob"]].drop_duplicates().itertuples(index=False, name=None))
        n_panels = len(stage_knob_pairs)
        if n_panels > 0:
            ncols = min(4, n_panels)
            nrows = int(np.ceil(n_panels / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False)
            for i, (st, kn) in enumerate(stage_knob_pairs):
                ax = axes[i // ncols][i % ncols]
                sub = df_ofat[(df_ofat["stage"] == st) & (df_ofat["knob"] == kn)]
                for enc, grp in sub.groupby("encoder"):
                    grp = grp.sort_values("value")
                    ax.plot(grp["value"].astype(str), grp["val_mae_db"], marker="o", linewidth=2, label=enc)
                ax.set_title(f"{st.replace('_', ' ')}\nknob: {kn}", fontsize=9)
                ax.set_ylabel("Val MAE (dB)")
                ax.tick_params(axis="x", rotation=20)
                ax.legend(fontsize=8, frameon=False)
            for j in range(n_panels, nrows * ncols):
                axes[j // ncols][j % ncols].axis("off")
            fig.suptitle("Kurva Sensitivitas OFAT Hyperparameter Tuning", y=1.02, fontsize=12)
            fig.tight_layout()
            fig2_path = fig_dir / "fig2_ofat_sensitivity.png"
            fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            saved_figs.append(fig2_path)

    # Figure 3: Final Test Ablation (3 seeds, mean +- std)
    if not df_test.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, max(4.8, 2 + 0.43 * len(df_test))), sharey=True)
        y = np.arange(len(df_test))
        colors = ["#64748b", "#f97316", "#eab308", "#a855f7", "#3b82f6", "#10b981"][: len(df_test)]
        if len(colors) < len(df_test):
            colors += ["#0ea5e9"] * (len(df_test) - len(colors))

        for ax, mean_col, std_col, title in (
            (axes[0], "test_human_mae_mean", "test_human_mae_std", "Test Human (200 Sampel)"),
            (axes[1], "test_synth_mae_mean", "test_synth_mae_std", "Test Sintetis (4.000 Sampel)"),
        ):
            means = df_test[mean_col].astype(float).values
            stds = df_test[std_col].fillna(0.0).astype(float).values
            bars = ax.barh(y, means, xerr=stds, capsize=4, color=colors, edgecolor="white")
            for b, m, s in zip(bars, means, stds):
                if np.isfinite(m):
                    ax.text(m + s + 0.05, b.get_y() + b.get_height() / 2, f"{m:.3f} ± {s:.3f}", va="center", fontsize=8.5)
            ax.set_xlabel("Test MAE (dB) - lebih rendah lebih baik")
            ax.set_title(title)

        axes[0].set_yticks(y)
        axes[0].set_yticklabels(df_test["variant"])
        axes[0].invert_yaxis()
        fig.suptitle("Ablation Akhir Test (3 Seeds, Mean ± Std)", fontsize=12)
        fig.tight_layout()
        fig3_path = fig_dir / "fig3_final_test_ablation.png"
        fig.savefig(fig3_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_figs.append(fig3_path)

    # Figure 4: Per-Stem MAE (Test Human) & 5-Epoch Convergence
    cache_files = _find_files(experiment_root, "run_cache", "*.json")
    if avail_test_files or cache_files:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

        ax = axes[0]
        stem_plotted = False
        x_s = np.arange(len(STEM_NAMES))
        if avail_test_files:
            w = 0.8 / max(len(avail_test_files), 1)
            for i, tp in enumerate(avail_test_files):
                d = json.loads(tp.read_text())
                per_stem = d.get("test_human", {}).get("mae_per_stem_db", {})
                if not per_stem:
                    continue
                vals = [per_stem[s]["mean"] for s in STEM_NAMES]
                errs = [per_stem[s]["std"] for s in STEM_NAMES]
                ax.bar(
                    x_s + (i - (len(avail_test_files) - 1) / 2) * w,
                    vals,
                    width=w,
                    yerr=errs,
                    capsize=2,
                    label=d["name"],
                )
                stem_plotted = True
        if stem_plotted:
            ax.set_xticks(x_s)
            ax.set_xticklabels(STEM_NAMES)
            ax.set_ylabel("Test Human MAE (dB)")
            ax.set_title("Breakdown Error Per-Stem (Test Human)")
            ax.legend(fontsize=7.5, frameon=False)
        else:
            ax.text(0.5, 0.5, "Menunggu hasil Phase 3", ha="center", va="center", transform=ax.transAxes)
            ax.set_title("Breakdown Error Per-Stem")

        ax2 = axes[1]
        curve_plotted = False
        for cf in cache_files:
            d = json.loads(cf.read_text())
            if d.get("protocol_version") != protocol_version or int(d.get("seed", -1)) != TUNING_SEED:
                continue
            hist = d.get("history", [])
            if not hist:
                continue
            hp = d.get("cache_key_payload", {}).get("all_hyperparams", {})
            is_base_bimodal = (
                d["mode"] == "bimodal"
                and hp.get("wd_audio") == BASE_HYPERPARAMS["wd_audio"]
                and hp.get("lr_text") == BASE_HYPERPARAMS["lr_text"]
                and hp.get("text_hidden") == BASE_HYPERPARAMS["text_hidden"]
                and hp.get("lr_audio") == (BASE_HYPERPARAMS["lr_scratch"] if d["encoder"] == "cnn_scratch" else BASE_HYPERPARAMS["lr_audio"])
            )
            is_base_text = (
                d["mode"] == "text_only"
                and hp.get("lr_text") == BASE_HYPERPARAMS["lr_text"]
                and hp.get("text_hidden") == BASE_HYPERPARAMS["text_hidden"]
            )
            if is_base_bimodal or is_base_text:
                eps = [h["epoch"] for h in hist]
                maes = [h["val_mae_db"] for h in hist]
                lbl = "text_only (base)" if is_base_text else f"{d['encoder']} bimodal (base)"
                ax2.plot(eps, maes, marker="o", linewidth=2, label=lbl)
                curve_plotted = True
        if curve_plotted:
            ax2.set_xticks(range(1, MAX_EPOCHS + 1))
            ax2.set_xlabel("Epoch (Max 5)")
            ax2.set_ylabel("Validation MAE (dB)")
            ax2.set_title("Kurva Konvergensi 5 Epoch (Baseline)")
            ax2.legend(fontsize=8, frameon=False)
        else:
            ax2.text(0.5, 0.5, "Belum ada history kurva baseline", ha="center", va="center", transform=ax2.transAxes)
            ax2.set_title("Kurva Konvergensi 5 Epoch")

        fig.tight_layout()
        fig4_path = fig_dir / "fig4_per_stem_and_convergence.png"
        fig.savefig(fig4_path, dpi=180)
        plt.close(fig)
        saved_figs.append(fig4_path)

    return {
        "summary_dir": str(summary_dir),
        "missing": missing,
        "winner_encoder": winner_encoder,
        "counts": summary_meta["counts"],
        "figures": [str(p) for p in saved_figs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate outputs/experiments_full into summary/.")
    parser.add_argument("--root", type=Path, default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--protocol", default=PROTOCOL_VERSION)
    args = parser.parse_args()

    result = aggregate_experiments_full(args.root, args.protocol)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["missing"]:
        print("PERINGATAN: ada berkas yang belum lengkap:", ", ".join(result["missing"]))
    else:
        print("Lengkap: 0 berkas hilang. Semua tabel dan grafik gabungan tersimpan di", result["summary_dir"])


if __name__ == "__main__":
    main()
