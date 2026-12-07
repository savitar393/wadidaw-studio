"""Automated tests for EncoderProbeModel, leak-free prompt augmentation, retrain smoke test, and FastAPI."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from wadidaw.api.db import AppDatabase
from wadidaw.api.main import create_app
from wadidaw.api.service import MixSessionStore, ModelRegistry
from wadidaw.app.inference import (
    apply_headroom_limiter,
    clear_model_cache,
    predict_and_render_mix,
    select_analysis_windows,
)
from wadidaw.data.features import (
    EXCERPT_FRAMES_16K,
    SAMPLE_RATE_MODEL,
    SAMPLE_RATE_RAW,
    compute_gain_targets,
    measure_loudness_db,
)
from wadidaw.data.musdb import ROOT
from wadidaw.data.prompt_augmentation import (
    HoldoutGuard,
    generate_compositional_train_prompt,
    sample_valid_g0_db,
)
from wadidaw.data.prompts import STEM_NAMES
from wadidaw.models.encoder_probe import (
    DEFAULT_BEATS_CFG,
    EncoderProbeModel,
    _export_remote_code_files,
    compute_level_features,
    export_hf_assets,
    load_encoder_probe_checkpoint,
)
from scripts.train_production_ast import ensure_prompts_full_manifests, train_production_model


class _MockTextBranch(nn.Module):
    """Lightweight deterministic text branch for fast CPU unit tests without HF downloads."""

    is_pretrained = False

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU())
        self.head = nn.Linear(hidden_dim, 4)

    def forward(self, prompts, device: torch.device) -> torch.Tensor:
        feats = []
        for p in prompts:
            s = p.lower()
            feats.append(
                [
                    1.0 if "vokal" in s else 0.0,
                    1.0 if "drum" in s else 0.0,
                    1.0 if "bass" in s else 0.0,
                    1.0 if "pengiring" in s or "instrumen" in s else 0.0,
                    1.0 if "maju" in s or "menonjol" in s else 0.0,
                    1.0 if "mundur" in s or "pelan" in s else 0.0,
                    1.0 if "seimbang" in s else 0.0,
                    min(len(s) / 100.0, 1.0),
                ]
            )
        x = torch.tensor(feats, dtype=torch.float32, device=device)
        return 6.0 * torch.tanh(self.head(self.model(x)) / 6.0)


def _wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE_RAW) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class ProductionStackTests(unittest.TestCase):
    def tearDown(self) -> None:
        clear_model_cache()

    def test_compositional_augmentation_zero_holdout_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifests = ensure_prompts_full_manifests(full_dir=Path(tmp))
            guard = HoldoutGuard.from_manifests(
                manifests["train"], manifests["validation"],
                manifests["test_synthetic"], manifests["test_human"],
            )
        self.assertGreaterEqual(len(guard.forbidden_balance_targets), 5)
        self.assertGreater(len(guard.forbidden_prompts), 400)

        rng = np.random.default_rng(2026)
        unique_r = set()
        for _ in range(500):
            sample = generate_compositional_train_prompt(rng, guard=guard)
            r_vec = np.asarray(sample["balance_target"], dtype=np.float32)
            self.assertAlmostEqual(float(np.sum(r_vec)), 0.0, places=4)
            r_key = tuple(round(float(x), 3) for x in r_vec)
            self.assertNotIn(r_key, guard.forbidden_balance_targets)
            norm_prompt = " ".join(str(sample["prompt"]).casefold().split())
            self.assertNotIn(norm_prompt, guard.forbidden_prompts)
            unique_r.add(r_key)
        # Must cover way more than the original 16 static profiles
        self.assertGreater(len(unique_r), 100)

    def test_dynamic_g0_resampling_bounds(self) -> None:
        rng = np.random.default_rng(7)
        l_raw = np.array([-20.0, -24.0, -22.0, -26.0], dtype=np.float32)
        r_vec = np.array([3.5, 0.5, -1.5, -2.5], dtype=np.float32)
        mask = np.array([True, True, True, True], dtype=bool)
        targets = sample_valid_g0_db(l_raw, r_vec, mask, rng)
        gains = np.asarray(targets["gains_db"], dtype=np.float32)
        self.assertTrue(np.all(gains >= -18.0) and np.all(gains <= 12.0))

    def test_headroom_limiter_prevents_clipping_and_preserves_ratio(self) -> None:
        t = np.linspace(0, 1, 4410, dtype=np.float32)
        hot_mix = np.column_stack((1.8 * np.sin(2 * np.pi * 440 * t), 0.9 * np.sin(2 * np.pi * 440 * t)))
        limited, metrics = apply_headroom_limiter(hot_mix, target_peak_dbfs=-1.0)
        self.assertTrue(metrics["limiter_applied"])
        self.assertEqual(metrics["clipping_rate"], 0.0)
        self.assertLessEqual(metrics["peak_dbfs"], -0.99)
        self.assertGreater(metrics["raw_peak_dbfs"], 0.0)
        self.assertLess(metrics["limiter_gain_reduction_db"], 0.0)
        # Uniform scaling must preserve exact L/R amplitude ratio (2.0)
        ratio = float(np.max(np.abs(limited[:, 0])) / np.max(np.abs(limited[:, 1])))
        self.assertAlmostEqual(ratio, 2.0, places=4)

    def test_encoder_probe_scratch_forward_and_checkpoint_roundtrip(self) -> None:
        cfg = {"d_model": 64, "text_hidden": 32, "dropout_text": 0.1}
        model = EncoderProbeModel(
            encoder_name="cnn_scratch",
            mode="audio_only",
            config=cfg,
        ).eval()
        wf = torch.randn(2, 4, 16000) * 0.05
        mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
        level = compute_level_features(wf)
        self.assertEqual(tuple(level.shape), (2, 4, 7))

        out = model(wf, ["vokal maju", "drum maju"], active_mask=mask, clamp_output=True)
        self.assertEqual(tuple(out["gains_pred"].shape), (2, 4))
        self.assertAlmostEqual(float(out["gains_pred"][0, 3].item()), 0.0, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test_probe_scratch.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": cfg,
                    "encoder": "cnn_scratch",
                    "mode": "audio_only",
                    "seed": 42,
                },
                ckpt_path,
            )
            reloaded, payload = load_encoder_probe_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(payload["encoder"], "cnn_scratch")
            out2 = reloaded(wf, ["vokal maju", "drum maju"], active_mask=mask, clamp_output=True)
            torch.testing.assert_close(out["gains_pred"], out2["gains_pred"])

            # Verify inference.py end-to-end with EncoderProbeModel checkpoint
            rng = np.random.default_rng(123)
            dummy_stems = {
                name: rng.normal(0.0, 0.08, size=(SAMPLE_RATE_RAW * 2, 2)).astype(np.float32)
                for name in STEM_NAMES
            }
            inf = predict_and_render_mix(
                stem_sources=dummy_stems,
                prompt="vokal paling menonjol, bass agak mundur, drum seimbang",
                checkpoint_path=ckpt_path,
                device="cpu",
                enable_limiter=True,
                include_original_mix=True,
            )
            self.assertEqual(inf["model_used"], "encoder_probe_cnn_scratch")
            self.assertIn("original_mix", inf)
            self.assertEqual(inf["metrics"]["clipping_rate"], 0.0)

    def test_analysis_modes_auto_full_sliding_and_manual_interval(self) -> None:
        sr = SAMPLE_RATE_MODEL  # 16 kHz for fast synthetic test
        total_sec = 24
        n_frames = sr * total_sec
        rng = np.random.default_rng(77)

        # Build a 24s stereo track:
        # [0..8s]   silent intro (all stems silent)
        # [8..16s]  loudest active chorus (all 4 stems loud)
        # [16..24s] softer active verse (all 4 stems audible but lower)
        stems: dict[str, np.ndarray] = {}
        for name in STEM_NAMES:
            arr = np.zeros((n_frames, 2), dtype=np.float32)
            arr[sr * 8 : sr * 16] = rng.normal(0.0, 0.25, size=(sr * 8, 2)).astype(np.float32)
            arr[sr * 16 : sr * 24] = rng.normal(0.0, 0.05, size=(sr * 8, 2)).astype(np.float32)
            stems[name] = arr

        # 1. Auto mode picks the loudest active window (~8s)
        auto_starts = select_analysis_windows(stems, sr, analysis_mode="auto_active")
        self.assertEqual(len(auto_starts), 1)
        self.assertAlmostEqual(auto_starts[0] / sr, 8.0, delta=0.5)

        # 2. Full Sliding (Opsi A) skips silent [0..8s] and keeps active [8..16s] & [16..24s]
        full_starts = select_analysis_windows(stems, sr, analysis_mode="full_sliding")
        self.assertEqual([round(s / sr, 1) for s in full_starts], [8.0, 16.0])

        # 3. Manual interval slider supports single-window and multi-window spans
        manual_single = select_analysis_windows(
            stems, sr, analysis_mode="manual", analysis_start_sec=4.0, analysis_end_sec=10.0
        )
        self.assertEqual([round(s / sr, 1) for s in manual_single], [4.0])

        manual_multi = select_analysis_windows(
            stems, sr, analysis_mode="manual", analysis_start_sec=4.0, analysis_end_sec=20.0
        )
        self.assertEqual([round(s / sr, 1) for s in manual_multi], [4.0, 12.0])

        manual_tail = select_analysis_windows(
            stems, sr, analysis_mode="manual", analysis_start_sec=4.0, analysis_end_sec=22.0
        )
        self.assertEqual([round(s / sr, 1) for s in manual_tail], [4.0, 12.0, 14.0])

        # 3b. Disjoint multi-segment manual intervals (e.g., [0..8] + [16..24] skipping [8..16])
        manual_disjoint = select_analysis_windows(
            stems,
            sr,
            analysis_mode="manual",
            analysis_intervals_sec=[(16.0, 24.0), (0.0, 8.0)],
        )
        self.assertEqual([round(s / sr, 1) for s in manual_disjoint], [0.0, 16.0])

        # 4. Removed mode 'multi_window' must raise ValueError
        with self.assertRaises(ValueError):
            select_analysis_windows(stems, sr, analysis_mode="multi_window")

        # 5. Bugfix verification: explicit analysis_mode="auto_active" MUST NOT be overridden
        #    by a stale analysis_start_sec > 0, and repeated calls must be deterministic.
        wav_bytes_map = {name: _wav_bytes(arr, sr=sr) for name, arr in stems.items()}

        def _stem_streams() -> dict[str, io.BytesIO]:
            return {name: io.BytesIO(raw) for name, raw in wav_bytes_map.items()}

        res_auto_stale = predict_and_render_mix(
            stem_sources=_stem_streams(),
            prompt="vokal maju, bass sedikit mundur",
            checkpoint_path=None,
            device="cpu",
            analysis_mode="auto_active",
            analysis_start_sec=16.0,
            max_render_duration_sec=24.0,
        )
        res_auto_clean = predict_and_render_mix(
            stem_sources=_stem_streams(),
            prompt="vokal maju, bass sedikit mundur",
            checkpoint_path=None,
            device="cpu",
            analysis_mode="auto_active",
            analysis_start_sec=0.0,
            max_render_duration_sec=24.0,
        )
        self.assertEqual(res_auto_stale["analysis_mode"], "auto_active")
        self.assertEqual(res_auto_stale["analysis_windows_sec"], res_auto_clean["analysis_windows_sec"])
        self.assertEqual(res_auto_stale["gains_db"], res_auto_clean["gains_db"])

        # 6. EncoderProbeModel multi-window cached text branch parity & determinism
        cfg = {"d_model": 64, "text_hidden": 32, "dropout_text": 0.1}
        model = EncoderProbeModel(encoder_name="cnn_scratch", mode="audio_only", config=cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "probe_multiwin.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": cfg,
                    "encoder": "cnn_scratch",
                    "mode": "audio_only",
                    "seed": 42,
                },
                ckpt_path,
            )
            r1 = predict_and_render_mix(
                stem_sources=_stem_streams(),
                prompt="vokal paling menonjol, drum seimbang",
                checkpoint_path=ckpt_path,
                device="cpu",
                analysis_mode="full_sliding",
                max_render_duration_sec=24.0,
            )
            r2 = predict_and_render_mix(
                stem_sources=_stem_streams(),
                prompt="vokal paling menonjol, drum seimbang",
                checkpoint_path=ckpt_path,
                device="cpu",
                analysis_mode="full_sliding",
                max_render_duration_sec=24.0,
            )
            self.assertEqual(r1["analysis_mode"], "full_sliding")
            self.assertEqual(r1["analysis_windows_sec"], [8.0, 16.0])
            self.assertEqual(r1["gains_db"], r2["gains_db"])

            r_man = predict_and_render_mix(
                stem_sources=_stem_streams(),
                prompt="vokal paling menonjol, drum seimbang",
                checkpoint_path=ckpt_path,
                device="cpu",
                analysis_mode="manual",
                analysis_start_sec=8.0,
                analysis_end_sec=24.0,
                max_render_duration_sec=24.0,
            )
            self.assertEqual(r_man["analysis_mode"], "manual")
            self.assertEqual(r_man["analysis_windows_sec"], [8.0, 16.0])
            for name in STEM_NAMES:
                self.assertAlmostEqual(r_man["gains_db"][name], r1["gains_db"][name], places=4)

    def test_production_retrain_smoke_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wf_dir = tmp_dir / "wf16k" / "train"
            wf_val_dir = tmp_dir / "wf16k" / "validation"
            wf_dir.mkdir(parents=True)
            wf_val_dir.mkdir(parents=True)

            rng = np.random.default_rng(99)
            train_rows = []
            val_rows = []
            for idx in range(4):
                wf = (rng.normal(0.0, 0.08, size=(4, EXCERPT_FRAMES_16K))).astype(np.float32)
                np.save(wf_dir / f"tr_{idx:02d}.npy", wf)
                l_raw = measure_loudness_db(wf)
                r = np.array([2.5, 0.5, -1.5, -1.5], dtype=np.float32)
                t = compute_gain_targets(l_raw, r, g0_db=np.zeros(4, dtype=np.float32))
                train_rows.append(
                    {
                        "id": f"tr_{idx}",
                        "song": f"ArtistA - Song{idx}",
                        "split": "train",
                        "audio_path": f"data/cache/logmel/train/tr_{idx:02d}.npy",
                        "prompt": "vokal lebih maju, bass agak mundur, drum seimbang",
                        "prompt_template": "t1",
                        "g0_db": [0.0, 0.0, 0.0, 0.0],
                        "loudness_raw_db": l_raw.tolist(),
                        "loudness_db": t["loudness_db"].tolist(),
                        "balance_target": t["balance_target"].tolist(),
                        "gains_db": t["gains_db"].tolist(),
                        "active_mask": t["active_mask"].tolist(),
                    }
                )
            for idx in range(2):
                wf = (rng.normal(0.0, 0.08, size=(4, EXCERPT_FRAMES_16K))).astype(np.float32)
                np.save(wf_val_dir / f"va_{idx:02d}.npy", wf)
                l_raw = measure_loudness_db(wf)
                r = np.array([0.0, 2.0, -1.0, -1.0], dtype=np.float32)
                t = compute_gain_targets(l_raw, r, g0_db=np.zeros(4, dtype=np.float32))
                val_rows.append(
                    {
                        "id": f"va_{idx}",
                        "song": f"ArtistB - ValSong{idx}",
                        "split": "validation",
                        "audio_path": f"data/cache/logmel/validation/va_{idx:02d}.npy",
                        "prompt": "drum cukup menonjol, bass turun tipis",
                        "prompt_template": "v1",
                        "g0_db": [0.0, 0.0, 0.0, 0.0],
                        "loudness_raw_db": l_raw.tolist(),
                        "loudness_db": t["loudness_db"].tolist(),
                        "balance_target": t["balance_target"].tolist(),
                        "gains_db": t["gains_db"].tolist(),
                        "active_mask": t["active_mask"].tolist(),
                    }
                )

            tr_json = tmp_dir / "train.json"
            va_json = tmp_dir / "val.json"
            tr_json.write_text(json.dumps(train_rows))
            va_json.write_text(json.dumps(val_rows))

            out_dir = tmp_dir / "prod_out"
            summary = train_production_model(
                encoder="cnn_scratch",
                epochs=1,
                patience=2,
                batch_size=2,
                effective_batch=2,
                aug_prompt_prob=0.5,
                dynamic_g0=True,
                use_amp=False,
                num_workers=0,
                waveform_dir=tmp_dir / "wf16k",
                mel_power_file=tmp_dir / "mel_power.npz",
                out_dir=out_dir,
                train_manifest=tr_json,
                val_manifest=va_json,
                skip_test_eval=True,
                text_branch_override=_MockTextBranch(hidden_dim=32),
            )
            self.assertEqual(summary["epochs_run"], 1)
            self.assertIn("train_loss", summary["history"][0])
            self.assertIn("train_gain_mae_db", summary["history"][0])
            self.assertIn("val_mae_db", summary["history"][0])
            self.assertTrue((out_dir / "cnn_scratch_indobert_prod_best.pt").is_file())
            self.assertTrue((out_dir / "train_history.csv").is_file())

    def test_fastapi_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            registry = ModelRegistry(
                production_dir=tmp_dir / "prod",
                experiments_dir=tmp_dir / "exp",
                legacy_dir=tmp_dir / "legacy",
            )
            store = MixSessionStore(max_sessions=4, ttl_seconds=60.0)
            db = AppDatabase(tmp_dir / "studio_test.db")
            app = create_app(
                registry=registry,
                session_store=store,
                musdb_root=tmp_dir / "musdb",
                database=db,
                auth_secret=b"unit-test-secret-key-at-least-32-bytes!",
                preload_model=False,
            )

            with TestClient(app) as client:
                # 1. Health, models, presets
                h = client.get("/api/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["active_model_id"], "dsp_fallback")

                m = client.get("/api/models")
                self.assertEqual(m.status_code, 200)
                self.assertEqual(m.json()[0]["id"], "dsp_fallback")

                p = client.get("/api/presets")
                self.assertEqual(p.status_code, 200)
                self.assertGreaterEqual(len(p.json()["prompts"]), 5)
                self.assertGreaterEqual(len(p.json()["prompt_recipes"]), 5)
                self.assertIn("demo_tracks", p.json())

                # 2. Validation error when stems missing or removed analysis_mode used
                bad = client.post("/api/mix", data={"prompt": "vokal maju"})
                self.assertEqual(bad.status_code, 400)

                bad_mode = client.post(
                    "/api/mix",
                    data={"prompt": "vokal maju", "analysis_mode": "multi_window"},
                )
                self.assertEqual(bad_mode.status_code, 400)

                # 3. Full 4-stem WAV upload -> mix -> audio stream -> rerender
                rng = np.random.default_rng(42)
                raw_wavs = {}
                for stem in STEM_NAMES:
                    arr = (rng.normal(0.0, 0.2, size=(SAMPLE_RATE_MODEL * 18, 2))).astype(np.float32)
                    raw_wavs[stem] = _wav_bytes(arr, sr=SAMPLE_RATE_MODEL)

                def _upload_files() -> dict[str, tuple[str, bytes, str]]:
                    return {s: (f"{s}.wav", raw_wavs[s], "audio/wav") for s in STEM_NAMES}

                resp = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal paling menonjol, bass agak mundur, drum seimbang",
                        "model_id": "dsp_fallback",
                        "analysis_mode": "auto_active",
                        "analysis_start_sec": "10.0",
                        "enable_limiter": "true",
                        "target_peak_dbfs": "-1.0",
                    },
                    files=_upload_files(),
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                mix_id = body["mix_id"]
                self.assertEqual(body["analysis_mode"], "auto_active")
                self.assertEqual(set(body["gains_db"].keys()), set(STEM_NAMES))
                self.assertEqual(body["metrics"]["clipping_rate"], 0.0)
                self.assertLessEqual(body["metrics"]["peak_dbfs"], -0.95)
                self.assertIsNone(body["saved_history_id"])

                # 4. Full sliding (Opsi A) & Manual multi-window interval endpoints
                resp_full = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal maju, drum seimbang",
                        "model_id": "dsp_fallback",
                        "analysis_mode": "full_sliding",
                    },
                    files=_upload_files(),
                )
                self.assertEqual(resp_full.status_code, 200, resp_full.text)
                self.assertEqual(resp_full.json()["analysis_mode"], "full_sliding")
                self.assertGreaterEqual(len(resp_full.json()["analysis_windows_sec"]), 2)

                resp_manual = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal maju, drum seimbang",
                        "model_id": "dsp_fallback",
                        "analysis_mode": "manual",
                        "analysis_start_sec": "1.0",
                        "analysis_end_sec": "17.0",
                    },
                    files=_upload_files(),
                )
                self.assertEqual(resp_manual.status_code, 200, resp_manual.text)
                self.assertEqual(resp_manual.json()["analysis_mode"], "manual")
                self.assertEqual(resp_manual.json()["analysis_windows_sec"], [1.0, 9.0])

                # Disjoint multi-segment manual intervals via analysis_intervals_json
                resp_disjoint = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal maju, drum seimbang",
                        "model_id": "dsp_fallback",
                        "analysis_mode": "manual",
                        "analysis_start_sec": "0.0",
                        "analysis_intervals_json": json.dumps([[0.0, 8.0], [10.0, 18.0]]),
                    },
                    files=_upload_files(),
                )
                self.assertEqual(resp_disjoint.status_code, 200, resp_disjoint.text)
                self.assertEqual(resp_disjoint.json()["analysis_mode"], "manual")
                self.assertEqual(resp_disjoint.json()["analysis_windows_sec"], [0.0, 10.0])

                # Invalid disjoint intervals JSON rejected with 400
                resp_bad_int = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal maju",
                        "model_id": "dsp_fallback",
                        "analysis_mode": "manual",
                        "analysis_intervals_json": json.dumps([[12.0, 4.0]]),
                    },
                    files=_upload_files(),
                )
                self.assertEqual(resp_bad_int.status_code, 400)

                # Stream both mixed and original WAV
                w_mix = client.get(body["mixed_audio_url"])
                self.assertEqual(w_mix.status_code, 200)
                self.assertEqual(w_mix.headers["content-type"], "audio/wav")
                self.assertGreater(len(w_mix.content), 1000)

                w_orig = client.get(body["original_audio_url"])
                self.assertEqual(w_orig.status_code, 200)
                self.assertGreater(len(w_orig.content), 1000)

                # Manual fader rerender
                re = client.post(
                    f"/api/mix/{mix_id}/rerender",
                    json={
                        "gains_db": {"vocals": 3.0, "drums": -1.5, "bass": -2.0, "other": 0.5},
                        "enable_limiter": True,
                        "target_peak_dbfs": -1.0,
                    },
                )
                self.assertEqual(re.status_code, 200, re.text)
                re_body = re.json()
                self.assertEqual(re_body["version"], 2)
                self.assertAlmostEqual(re_body["gains_db"]["vocals"], 3.0, places=3)

    def test_auth_rbac_and_library_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            registry = ModelRegistry(
                production_dir=tmp_dir / "prod",
                experiments_dir=tmp_dir / "exp",
                legacy_dir=tmp_dir / "legacy",
            )
            store = MixSessionStore(max_sessions=6, ttl_seconds=60.0)
            db = AppDatabase(tmp_dir / "rbac_test.db")
            app = create_app(
                registry=registry,
                session_store=store,
                musdb_root=tmp_dir / "musdb",
                database=db,
                auth_secret=b"rbac-test-secret-key-at-least-32-bytes!",
                preload_model=False,
            )

            rng = np.random.default_rng(7)
            raw_wavs = {
                stem: _wav_bytes(
                    rng.normal(0.0, 0.15, size=(SAMPLE_RATE_MODEL * 4, 2)).astype(np.float32),
                    sr=SAMPLE_RATE_MODEL,
                )
                for stem in STEM_NAMES
            }

            def _files() -> dict[str, tuple[str, bytes, str]]:
                return {s: (f"{s}.wav", raw_wavs[s], "audio/wav") for s in STEM_NAMES}

            with TestClient(app) as client:
                # 1. Protected routes reject unauthenticated callers with 401
                self.assertEqual(client.get("/api/auth/me").status_code, 401)
                self.assertEqual(client.get("/api/library").status_code, 401)
                self.assertEqual(client.get("/api/admin/users").status_code, 401)
                self.assertEqual(client.get("/api/admin/overview").status_code, 401)

                # 2. First registered account automatically receives ADMIN role
                r_admin = client.post(
                    "/api/auth/register",
                    json={
                        "email": "admin@studio.id",
                        "display_name": "Kepala Studio",
                        "password": "password123",
                    },
                )
                self.assertEqual(r_admin.status_code, 200, r_admin.text)
                admin_body = r_admin.json()
                self.assertEqual(admin_body["user"]["role"], "admin")
                admin_id = admin_body["user"]["id"]
                admin_headers = {"Authorization": f"Bearer {admin_body['access_token']}"}

                # Duplicate email rejected
                dup = client.post(
                    "/api/auth/register",
                    json={
                        "email": "ADMIN@studio.id",
                        "display_name": "Duplikat",
                        "password": "password123",
                    },
                )
                self.assertEqual(dup.status_code, 400)

                # 3. Second registered account receives standard USER role
                r_user = client.post(
                    "/api/auth/register",
                    json={
                        "email": "engineer@studio.id",
                        "display_name": "Mix Engineer",
                        "password": "password456",
                    },
                )
                self.assertEqual(r_user.status_code, 200, r_user.text)
                user_body = r_user.json()
                self.assertEqual(user_body["user"]["role"], "user")
                user_id = user_body["user"]["id"]
                user_headers = {"Authorization": f"Bearer {user_body['access_token']}"}

                # Wrong password -> 401; correct password -> 200
                self.assertEqual(
                    client.post(
                        "/api/auth/login",
                        json={"email": "engineer@studio.id", "password": "wrongpassword"},
                    ).status_code,
                    401,
                )
                login_ok = client.post(
                    "/api/auth/login",
                    json={"email": "engineer@studio.id", "password": "password456"},
                )
                self.assertEqual(login_ok.status_code, 200)
                self.assertEqual(client.get("/api/auth/me", headers=user_headers).json()["role"], "user")

                # 4. Standard USER cannot access ADMIN endpoints or scope=all
                self.assertEqual(client.get("/api/admin/overview", headers=user_headers).status_code, 403)
                self.assertEqual(client.get("/api/admin/users", headers=user_headers).status_code, 403)
                self.assertEqual(
                    client.get("/api/library?scope=all", headers=user_headers).status_code,
                    403,
                )

                # 5. Authenticated mixes automatically persist into user's Library
                mix_admin = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal maju dan jernih",
                        "model_id": "dsp_fallback",
                        "track_title": "Admin Master Track",
                    },
                    files=_files(),
                    headers=admin_headers,
                )
                self.assertEqual(mix_admin.status_code, 200, mix_admin.text)
                admin_hist_id = mix_admin.json()["saved_history_id"]
                self.assertIsNotNone(admin_hist_id)

                mix_user = client.post(
                    "/api/mix",
                    data={
                        "prompt": "drum dan bass tebal",
                        "model_id": "dsp_fallback",
                        "track_title": "User Groove Track",
                    },
                    files=_files(),
                    headers=user_headers,
                )
                self.assertEqual(mix_user.status_code, 200, mix_user.text)
                user_hist_id = mix_user.json()["saved_history_id"]
                self.assertIsNotNone(user_hist_id)

                # Library isolation: user only sees own mix; admin scope=all sees both
                u_lib = client.get("/api/library?scope=mine", headers=user_headers).json()
                self.assertEqual(len(u_lib), 1)
                self.assertEqual(u_lib[0]["track_title"], "User Groove Track")

                all_lib = client.get("/api/library?scope=all", headers=admin_headers).json()
                self.assertEqual(len(all_lib), 2)

                self.assertFalse(u_lib[0]["is_favorite"])
                favorite_url = f"/api/library/{user_hist_id}/favorite"
                self.assertEqual(
                    client.put(favorite_url, headers=admin_headers, json={"is_favorite": True}).status_code,
                    404,
                )
                favorite = client.put(favorite_url, headers=user_headers, json={"is_favorite": True})
                self.assertEqual(favorite.status_code, 200, favorite.text)
                self.assertTrue(favorite.json()["is_favorite"])
                favorites = client.get("/api/library?favorites_only=true", headers=user_headers)
                self.assertEqual([item["id"] for item in favorites.json()], [user_hist_id])
                admin_favorites = client.get("/api/library?scope=all&favorites_only=true", headers=admin_headers)
                self.assertEqual(admin_favorites.json(), [])
                self.assertFalse(client.put(
                    favorite_url, headers=user_headers, json={"is_favorite": False}
                ).json()["is_favorite"])

                # Ownership check: standard user cannot delete admin's mix (403)
                self.assertEqual(
                    client.delete(f"/api/library/{admin_hist_id}", headers=user_headers).status_code,
                    403,
                )
                # Standard user can delete own mix (200)
                self.assertEqual(
                    client.delete(f"/api/library/{user_hist_id}", headers=user_headers).status_code,
                    200,
                )

                # 6. Admin RBAC management & last-active-admin anti-lockout guard
                overview = client.get("/api/admin/overview", headers=admin_headers).json()
                self.assertEqual(overview["total_users"], 2)
                self.assertEqual(overview["admin_users"], 1)
                self.assertEqual(overview["total_mixes"], 1)

                # Demoting the sole active admin must fail with 400
                self.assertEqual(
                    client.patch(
                        f"/api/admin/users/{admin_id}",
                        json={"role": "user"},
                        headers=admin_headers,
                    ).status_code,
                    400,
                )

                # Promote user -> admin, then demote back -> user, then deactivate
                promoted = client.patch(
                    f"/api/admin/users/{user_id}",
                    json={"role": "admin"},
                    headers=admin_headers,
                )
                self.assertEqual(promoted.status_code, 200)
                self.assertEqual(promoted.json()["role"], "admin")

                deactivated = client.patch(
                    f"/api/admin/users/{user_id}",
                    json={"role": "user", "is_active": False},
                    headers=admin_headers,
                )
                self.assertEqual(deactivated.status_code, 200)
                self.assertFalse(deactivated.json()["is_active"])

                # Suspended user is blocked on both existing token and fresh login
                self.assertEqual(client.get("/api/auth/me", headers=user_headers).status_code, 403)
                self.assertEqual(
                    client.post(
                        "/api/auth/login",
                        json={"email": "engineer@studio.id", "password": "password456"},
                    ).status_code,
                    403,
                )

                # Admin cannot delete self (400), but can delete another user (200)
                self.assertEqual(
                    client.delete(f"/api/admin/users/{admin_id}", headers=admin_headers).status_code,
                    400,
                )
                self.assertEqual(
                    client.delete(f"/api/admin/users/{user_id}", headers=admin_headers).status_code,
                    200,
                )
                self.assertEqual(len(client.get("/api/admin/users", headers=admin_headers).json()), 1)

    def test_result_feedback_mix_and_split_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from wadidaw.api.db import AppDatabase
        from wadidaw.api.main import create_app
        from wadidaw.api.service import MixSessionStore, ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = AppDatabase(db_path=tmp_path / "feedback.db")
            sessions = MixSessionStore(max_sessions=6, ttl_seconds=60.0)
            registry = ModelRegistry(
                production_dir=tmp_path / "prod",
                experiments_dir=tmp_path / "exp",
                legacy_dir=tmp_path / "legacy",
            )
            app = create_app(
                registry=registry,
                session_store=sessions,
                database=db,
                auth_secret=b"unit-test-secret-key-feedback",
                musdb_root=tmp_path / "no_musdb",
                preload_model=False,
            )

            sr = SAMPLE_RATE_MODEL
            rng = np.random.default_rng(7)
            stem_files = {
                name: (f"{name}.wav", _wav_bytes(rng.normal(0.0, 0.08, size=(sr * 2, 2)), sr=sr), "audio/wav")
                for name in STEM_NAMES
            }

            with TestClient(app) as client:
                reg = client.post(
                    "/api/auth/register",
                    json={"email": "rater@studio.id", "display_name": "Rater", "password": "password123"},
                )
                self.assertEqual(reg.status_code, 200)
                headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

                mix_resp = client.post(
                    "/api/mix",
                    data={"prompt": "vokal maju, bass mundur", "model_id": "dsp_fallback"},
                    files=stem_files,
                    headers=headers,
                )
                self.assertEqual(mix_resp.status_code, 200)
                mix_data = mix_resp.json()
                hist_id = mix_data["saved_history_id"]
                self.assertIsNotNone(hist_id)
                self.assertIsNone(mix_data["feedback_rating"])

                # 1. Thumbs up on mix persists to result_feedback and syncs mix_history
                r_up = client.put(
                    "/api/feedback",
                    json={
                        "target_type": "mix",
                        "target_id": mix_data["mix_id"],
                        "rating": 1,
                        "history_id": hist_id,
                    },
                    headers=headers,
                )
                self.assertEqual(r_up.status_code, 200)
                self.assertEqual(r_up.json()["rating"], 1)

                lib = client.get("/api/library?scope=mine", headers=headers).json()
                self.assertEqual(lib[0]["feedback_rating"], 1)

                # 2. Switch to thumbs down, then toggle off (0 -> None in library)
                r_down = client.put(
                    "/api/feedback",
                    json={
                        "target_type": "mix",
                        "target_id": mix_data["mix_id"],
                        "rating": -1,
                        "history_id": hist_id,
                    },
                    headers=headers,
                )
                self.assertEqual(r_down.status_code, 200)
                self.assertEqual(client.get("/api/library?scope=mine", headers=headers).json()[0]["feedback_rating"], -1)

                r_clear = client.put(
                    "/api/feedback",
                    json={
                        "target_type": "mix",
                        "target_id": mix_data["mix_id"],
                        "rating": 0,
                        "history_id": hist_id,
                    },
                    headers=headers,
                )
                self.assertEqual(r_clear.status_code, 200)
                self.assertIsNone(client.get("/api/library?scope=mine", headers=headers).json()[0]["feedback_rating"])

                # 3. Guest split feedback works without authentication
                r_split = client.put(
                    "/api/feedback",
                    json={
                        "target_type": "split",
                        "target_id": "sep-demo-001",
                        "rating": 1,
                        "client_id": "guest-browser-1",
                    },
                )
                self.assertEqual(r_split.status_code, 200)
                self.assertEqual(r_split.json()["target_type"], "split")
                self.assertEqual(r_split.json()["rating"], 1)

    def test_manual_preview_render_start_sec(self) -> None:
        sr = SAMPLE_RATE_MODEL
        total_sec = 20
        n_frames = sr * total_sec
        rng = np.random.default_rng(19)
        stems = {
            name: io.BytesIO(_wav_bytes(rng.normal(0.0, 0.08, size=(n_frames, 2)).astype(np.float32), sr=sr))
            for name in STEM_NAMES
        }
        res = predict_and_render_mix(
            stem_sources=stems,
            prompt="vokal maju, drum seimbang",
            checkpoint_path=None,
            device="cpu",
            analysis_mode="auto_active",
            max_render_duration_sec=8.0,
            render_start_sec=6.0,
        )
        self.assertEqual(res["render_start_frame"], 6 * sr)
        self.assertAlmostEqual(res["duration_sec"], 8.0, places=2)

    def test_social_profile_mutuals_avatar_and_notifications(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            registry = ModelRegistry(
                production_dir=tmp_dir / "prod",
                experiments_dir=tmp_dir / "exp",
                legacy_dir=tmp_dir / "legacy",
            )
            db = AppDatabase(tmp_dir / "social_test.db")
            app = create_app(
                registry=registry,
                session_store=MixSessionStore(max_sessions=2, ttl_seconds=60.0),
                musdb_root=tmp_dir / "musdb",
                database=db,
                auth_secret=b"unit-test-social-secret-key-32bytes!",
                preload_model=False,
            )

            with TestClient(app) as client:
                # 1. Register two creators (usernames auto-generated)
                reg_a = client.post(
                    "/api/auth/register",
                    json={"email": "alice@studio.id", "display_name": "Alice Mix", "password": "password123"},
                )
                self.assertEqual(reg_a.status_code, 200, reg_a.text)
                user_a = reg_a.json()["user"]
                tok_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}
                self.assertEqual(user_a["username"], "alice_mix")

                reg_b = client.post(
                    "/api/auth/register",
                    json={"email": "bob@studio.id", "display_name": "Bob Beats", "password": "password123"},
                )
                self.assertEqual(reg_b.status_code, 200, reg_b.text)
                user_b = reg_b.json()["user"]
                tok_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}
                self.assertEqual(user_b["username"], "bob_beats")

                # 2. Update Alice's profile (username, bio, tags, color) + login via @username
                upd = client.patch(
                    "/api/profile/me",
                    json={
                        "username": "@alice.sound",
                        "bio": "Suka vocal-forward dan low-end rapi.",
                        "style_tags": ["Pop", "Vocal-Forward", "Lo-Fi", "ExtraIgnored"],
                        "avatar_color": "indigo",
                    },
                    headers=tok_a,
                )
                self.assertEqual(upd.status_code, 200, upd.text)
                self.assertEqual(upd.json()["username"], "alice.sound")
                self.assertEqual(upd.json()["style_tags"], ["Pop", "Vocal-Forward", "Lo-Fi"])
                self.assertEqual(upd.json()["avatar_color"], "indigo")

                # Login using @username works seamlessly
                login_u = client.post(
                    "/api/auth/login",
                    json={"email": "@alice.sound", "password": "password123"},
                )
                self.assertEqual(login_u.status_code, 200, login_u.text)

                # Duplicate username rejected cleanly
                dup = client.patch("/api/profile/me", json={"username": "alice.sound"}, headers=tok_b)
                self.assertEqual(dup.status_code, 400)

                # 3. Upload & serve cropped 256x256 WebP avatar, then delete
                img_buf = io.BytesIO()
                Image.new("RGB", (400, 200), color=(37, 99, 235)).save(img_buf, format="PNG")
                av_res = client.post(
                    "/api/profile/me/avatar",
                    files={"avatar": ("pic.png", img_buf.getvalue(), "image/png")},
                    headers=tok_a,
                )
                self.assertEqual(av_res.status_code, 200, av_res.text)
                av_url = av_res.json()["avatar_url"]
                self.assertIsNotNone(av_url)
                served = client.get(av_url)
                self.assertEqual(served.status_code, 200)
                self.assertEqual(served.headers["content-type"], "image/webp")
                with Image.open(io.BytesIO(served.content)) as cropped:
                    self.assertEqual(cropped.size, (256, 256))

                del_av = client.delete("/api/profile/me/avatar", headers=tok_a)
                self.assertEqual(del_av.status_code, 200)
                self.assertIsNone(del_av.json()["avatar_url"])

                # 4. Guest read-only Explore & Public Profile NEVER expose email
                guest_list = client.get("/api/creators?q=vocal-forward")
                self.assertEqual(guest_list.status_code, 200)
                self.assertEqual(len(guest_list.json()), 1)
                self.assertNotIn("email", guest_list.json()[0])

                guest_pub = client.get("/api/users/alice.sound")
                self.assertEqual(guest_pub.status_code, 200)
                self.assertNotIn("email", guest_pub.json())
                self.assertEqual(guest_pub.json()["username"], "alice.sound")

                # Guest cannot follow
                self.assertEqual(client.post("/api/users/alice.sound/follow").status_code, 401)

                # 5. Follow -> Mutual + persistent notifications
                f1 = client.post("/api/users/bob_beats/follow", headers=tok_a)
                self.assertEqual(f1.status_code, 200)
                self.assertTrue(f1.json()["is_following"])
                self.assertFalse(f1.json()["is_mutual"])

                bob_notifs = client.get("/api/notifications", headers=tok_b).json()
                self.assertEqual(len(bob_notifs), 1)
                self.assertEqual(bob_notifs[0]["kind"], "follow")
                self.assertEqual(bob_notifs[0]["actor_username"], "alice.sound")
                self.assertFalse(bob_notifs[0]["is_read"])

                # Bob follows Alice back -> Mutual!
                f2 = client.post("/api/users/alice.sound/follow", headers=tok_b)
                self.assertEqual(f2.status_code, 200)
                self.assertTrue(f2.json()["is_mutual"])
                self.assertEqual(f2.json()["mutuals_count"], 1)

                alice_notifs = client.get("/api/notifications", headers=tok_a).json()
                self.assertEqual(len(alice_notifs), 1)
                self.assertEqual(alice_notifs[0]["kind"], "mutual")

                # Connections & Explore scope=mutuals
                mutuals = client.get("/api/creators?scope=mutuals", headers=tok_a).json()
                self.assertEqual([c["username"] for c in mutuals], ["bob_beats"])
                conns = client.get("/api/users/alice.sound/connections?kind=mutuals", headers=tok_a).json()
                self.assertEqual([c["username"] for c in conns], ["bob_beats"])

                # Mark notifications read & dismiss
                rd = client.post("/api/notifications/read", headers=tok_a)
                self.assertEqual(rd.status_code, 200)
                self.assertEqual(rd.json()["updated"], 1)
                self.assertTrue(client.get("/api/notifications", headers=tok_a).json()[0]["is_read"])

                # Change password works & authenticates with new password
                pw = client.post(
                    "/api/profile/me/password",
                    json={"current_password": "password123", "new_password": "newpassword456"},
                    headers=tok_a,
                )
                self.assertEqual(pw.status_code, 200)
                self.assertEqual(
                    client.post("/api/auth/login", json={"email": "alice.sound", "password": "newpassword456"}).status_code,
                    200,
                )

                # Remove follower breaks mutual cleanly
                rem = client.delete("/api/users/bob_beats/follower", headers=tok_a)
                self.assertEqual(rem.status_code, 200)
                self.assertFalse(rem.json()["is_mutual"])
                self.assertFalse(rem.json()["is_followed_by"])
                self.assertTrue(rem.json()["is_following"])

    def test_shared_mix_publish_visibility_feed_audio_and_reactions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            registry = ModelRegistry(
                production_dir=tmp_dir / "prod",
                experiments_dir=tmp_dir / "exp",
                legacy_dir=tmp_dir / "legacy",
            )
            db = AppDatabase(tmp_dir / "feed_test.db")
            app = create_app(
                registry=registry,
                session_store=MixSessionStore(max_sessions=4, ttl_seconds=60.0),
                musdb_root=tmp_dir / "musdb",
                database=db,
                auth_secret=b"unit-test-feed-secret-key-32-bytes!!",
                preload_model=False,
            )

            rng = np.random.default_rng(77)
            sr = SAMPLE_RATE_MODEL
            files = {
                stem: (f"{stem}.wav", _wav_bytes(rng.normal(0.0, 0.05, size=(sr * 4, 2)).astype(np.float32), sr=sr), "audio/wav")
                for stem in STEM_NAMES
            }

            with TestClient(app) as client:
                reg_a = client.post(
                    "/api/auth/register",
                    json={"email": "alice_feed@studio.id", "display_name": "Alice Feed", "password": "password123"},
                )
                tok_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}
                uname_a = reg_a.json()["user"]["username"]

                reg_b = client.post(
                    "/api/auth/register",
                    json={"email": "bob_feed@studio.id", "display_name": "Bob Feed", "password": "password123"},
                )
                tok_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}
                uname_b = reg_b.json()["user"]["username"]

                # Alice creates a mix in Studio
                mix_res = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal paling menonjol, drum seimbang",
                        "model_id": "dsp_fallback",
                        "enable_eq": "true",
                        "enable_pan": "true",
                        "pan_model_id": "dsp",
                        "track_title": "Sunset Vocal Mix",
                    },
                    files=files,
                    headers=tok_a,
                )
                self.assertEqual(mix_res.status_code, 200, mix_res.text)
                mix_data = mix_res.json()

                # Bob cannot publish Alice's mix_id
                stolen = client.post(
                    "/api/explore/posts",
                    json={"mix_id": mix_data["mix_id"], "title": "Stolen", "visibility": "public"},
                    headers=tok_b,
                )
                self.assertEqual(stolen.status_code, 403)

                # 1. Alice publishes a PUBLIC mix preview
                pub_res = client.post(
                    "/api/explore/posts",
                    json={
                        "mix_id": mix_data["mix_id"],
                        "title": "Sunset Vocal Mix",
                        "caption": "Vokal hangat dan depan.",
                        "visibility": "public",
                        "history_id": mix_data["saved_history_id"],
                    },
                    headers=tok_a,
                )
                self.assertEqual(pub_res.status_code, 200, pub_res.text)
                pub = pub_res.json()
                self.assertEqual(pub["visibility"], "public")
                self.assertEqual(len(pub["peaks"]), 48)
                self.assertGreater(pub["duration_sec"], 0)

                # Guest sees public post in Explore and can stream both mixed & original MP3 previews
                guest_feed = client.get("/api/explore/feed?tab=for_you")
                self.assertEqual(guest_feed.status_code, 200)
                self.assertEqual([p["id"] for p in guest_feed.json()], [pub["id"]])
                for url in (pub["mixed_audio_url"], pub["original_audio_url"]):
                    audio_r = client.get(url)
                    self.assertEqual(audio_r.status_code, 200)
                    self.assertEqual(audio_r.headers["content-type"], "audio/mpeg")
                    self.assertGreater(len(audio_r.content), 1000)

                # 2. Alice publishes a MUTUALS-only mix preview
                mut_res = client.post(
                    "/api/explore/posts",
                    json={
                        "mix_id": mix_data["mix_id"],
                        "title": "Secret Mutual Demo",
                        "caption": "Khusus teman mutual.",
                        "visibility": "mutuals",
                    },
                    headers=tok_a,
                )
                self.assertEqual(mut_res.status_code, 200, mut_res.text)
                mut_post = mut_res.json()

                # Neither Guest nor non-mutual Bob can access mutuals-only post or its audio
                self.assertEqual(client.get(f"/api/explore/posts/{mut_post['id']}").status_code, 403)
                self.assertEqual(client.get(mut_post["mixed_audio_url"]).status_code, 403)
                self.assertEqual(client.get(f"/api/explore/posts/{mut_post['id']}", headers=tok_b).status_code, 403)
                self.assertEqual(client.get(mut_post["mixed_audio_url"], headers=tok_b).status_code, 403)
                self.assertEqual(len(client.get(f"/api/users/{uname_a}/posts", headers=tok_b).json()), 1)

                # Become Mutual -> Bob can now view & stream mutuals-only mix!
                client.post(f"/api/users/{uname_b}/follow", headers=tok_a)
                client.post(f"/api/users/{uname_a}/follow", headers=tok_b)
                self.assertEqual(client.get(f"/api/explore/posts/{mut_post['id']}", headers=tok_b).status_code, 200)
                self.assertEqual(client.get(mut_post["mixed_audio_url"], headers=tok_b).status_code, 200)
                following_feed = client.get("/api/explore/feed?tab=following", headers=tok_b).json()
                self.assertEqual({p["id"] for p in following_feed}, {pub["id"], mut_post["id"]})

                # 3. Bob likes & saves Alice's public mix -> Alice gets like & save notifications
                lk = client.put(f"/api/explore/posts/{pub['id']}/like", json={"active": True}, headers=tok_b)
                self.assertEqual(lk.status_code, 200)
                self.assertEqual(lk.json()["likes_count"], 1)
                self.assertTrue(lk.json()["is_liked"])

                sv = client.put(f"/api/explore/posts/{pub['id']}/save", json={"active": True}, headers=tok_b)
                self.assertEqual(sv.status_code, 200)
                self.assertEqual(sv.json()["saves_count"], 1)
                self.assertTrue(sv.json()["is_saved"])

                bob_saved = client.get("/api/explore/feed?tab=saved", headers=tok_b).json()
                self.assertEqual([p["id"] for p in bob_saved], [pub["id"]])
                bob_liked = client.get(f"/api/users/{uname_b}/posts?kind=liked", headers=tok_b).json()
                self.assertEqual([p["id"] for p in bob_liked], [pub["id"]])

                alice_notif_kinds = {n["kind"] for n in client.get("/api/notifications", headers=tok_a).json()}
                self.assertTrue({"mutual", "like", "save"} <= alice_notif_kinds)

                # 4. Pinning puts post first in creator's profile showcase
                pin_res = client.patch(
                    f"/api/explore/posts/{pub['id']}",
                    json={"is_pinned": True},
                    headers=tok_a,
                )
                self.assertEqual(pin_res.status_code, 200)
                alice_posts = client.get(f"/api/users/{uname_a}/posts", headers=tok_a).json()
                self.assertEqual(alice_posts[0]["id"], pub["id"])
                self.assertTrue(alice_posts[0]["is_pinned"])

                # 5. Deleting a shared post cleans up its MP3 files on disk
                mp3_before = list(db.published_audio_dir.glob("*.mp3"))
                self.assertEqual(len(mp3_before), 4)
                del_res = client.delete(f"/api/explore/posts/{mut_post['id']}", headers=tok_a)
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(len(list(db.published_audio_dir.glob("*.mp3"))), 2)

    def test_multi_encoder_registry_discovery_labels_and_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prod = Path(tmp) / "production"
            gain = prod / "gain"
            for enc in ("mert", "beats", "cnn_scratch", "ast"):
                enc_dir = gain / enc
                enc_dir.mkdir(parents=True)
                (enc_dir / f"{enc}_indobert_prod_best.pt").write_bytes(b"stub")
                # Resume checkpoints must be excluded from discovery
                (enc_dir / f"{enc}_indobert_prod_resume.pt").write_bytes(b"resume")
            # Folder name containing 'ast' as substring ('fast_custom') must not falsely match 'ast'
            fast_dir = gain / "fast_custom"
            fast_dir.mkdir(parents=True)
            (fast_dir / "custom_prod_best.pt").write_bytes(b"stub")

            registry = ModelRegistry(
                production_dir=prod,
                experiments_dir=Path(tmp) / "exp",
                legacy_dir=Path(tmp) / "legacy",
            )
            models = registry.list_models()
            ids = [m.id for m in models]
            self.assertEqual(
                ids[:4],
                [
                    "production:cnn_scratch_indobert_prod_best",
                    "production:mert_indobert_prod_best",
                    "production:ast_indobert_prod_best",
                    "production:beats_indobert_prod_best",
                ],
            )
            self.assertEqual(
                [m.label for m in models[:4]],
                [
                    "CNN Scratch + IndoBERT",
                    "MERT + IndoBERT",
                    "AST + IndoBERT",
                    "BEATs + IndoBERT",
                ],
            )
            self.assertEqual([m.encoder for m in models[:4]], ["cnn_scratch", "mert", "ast", "beats"])
            self.assertTrue(all("_resume" not in mid for mid in ids))
            custom_entry = next(m for m in models if m.id == "production:custom_prod_best")
            self.assertIsNone(custom_entry.encoder)
            self.assertEqual(models[-1].id, "dsp_fallback")

            # Verify generic `best.pt` names under distinct encoder folders do not collide
            prod2 = Path(tmp) / "prod2"
            for enc in ("beats", "mert"):
                d = prod2 / "gain" / enc
                d.mkdir(parents=True)
                (d / "best.pt").write_bytes(b"stub")
            reg2 = ModelRegistry(production_dir=prod2, experiments_dir=Path(tmp) / "e2", legacy_dir=Path(tmp) / "l2")
            ids2 = [m.id for m in reg2.list_models()]
            self.assertIn("production:beats_best", ids2)
            self.assertIn("production:mert_best", ids2)

    def test_beats_offline_export_and_checkpoint_roundtrip(self) -> None:
        tiny_beats_cfg = {
            **DEFAULT_BEATS_CFG,
            "embed_dim": 32,
            "encoder_layers": 1,
            "encoder_embed_dim": 32,
            "encoder_ffn_embed_dim": 64,
            "encoder_attention_heads": 2,
            "conv_pos": 8,
            "conv_pos_groups": 4,
            "num_buckets": 32,
            "max_distance": 64,
        }
        torch.manual_seed(7)
        model = EncoderProbeModel(
            encoder_name="beats",
            mode="audio_only",
            config={"d_model": 32, "beats_cfg": tiny_beats_cfg},
            load_pretrained_weights=False,
        ).eval()
        self.assertEqual(model.config["beats_cfg"]["encoder_layers"], 1)

        wf = torch.randn(1, 4, SAMPLE_RATE_MODEL)
        with torch.no_grad():
            expected = model(wf, [""])["gains_pred"]

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "beats"
            run_dir.mkdir(parents=True)
            export_hf_assets(model, run_dir / "hf_assets")
            cfg_file = run_dir / "hf_assets" / "beats" / "config.json"
            self.assertTrue(cfg_file.is_file())
            self.assertEqual(json.loads(cfg_file.read_text(encoding="utf-8"))["encoder_embed_dim"], 32)

            # 1. Reload via embedded `config["beats_cfg"]`
            ckpt_with_cfg = run_dir / "beats_indobert_prod_best.pt"
            torch.save(
                {"state_dict": model.state_dict(), "config": model.config, "encoder": "beats", "mode": "audio_only"},
                ckpt_with_cfg,
            )
            reloaded, _ = load_encoder_probe_checkpoint(ckpt_with_cfg, device="cpu")
            with torch.no_grad():
                actual = reloaded(wf, [""])["gains_pred"]
            self.assertTrue(torch.allclose(expected, actual, atol=1e-5))

            # 2. Reload via sibling `hf_assets/beats/config.json` when `beats_cfg` is omitted from checkpoint config
            cfg_without_beats = {k: v for k, v in model.config.items() if k != "beats_cfg"}
            ckpt_assets_only = run_dir / "beats_assets_only.pt"
            torch.save(
                {"state_dict": model.state_dict(), "config": cfg_without_beats, "encoder": "beats", "mode": "audio_only"},
                ckpt_assets_only,
            )
            reloaded2, _ = load_encoder_probe_checkpoint(ckpt_assets_only, device="cpu")
            with torch.no_grad():
                actual2 = reloaded2(wf, [""])["gains_pred"]
            self.assertTrue(torch.allclose(expected, actual2, atol=1e-5))

    def test_export_remote_code_files_normalizes_auto_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            enc_dir = Path(tmp) / "mert"
            enc_dir.mkdir(parents=True)
            cfg_path = enc_dir / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "model_type": "mert_model",
                        "auto_map": {
                            "AutoConfig": "m-a-p/MERT-v1-95M--configuration_MERT.MERTConfig",
                            "AutoModel": "m-a-p/MERT-v1-95M--modeling_MERT.MERTModel",
                        },
                    }
                ),
                encoding="utf-8",
            )
            _export_remote_code_files(enc_dir, (_MockTextBranch(),))
            updated = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(
                updated["auto_map"],
                {
                    "AutoConfig": "configuration_MERT.MERTConfig",
                    "AutoModel": "modeling_MERT.MERTModel",
                },
            )
            self.assertTrue((enc_dir / Path(__file__).name).is_file())

    def test_production_retrain_resume_and_skip_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wf_dir = tmp_dir / "wf16k" / "train"
            wf_val_dir = tmp_dir / "wf16k" / "validation"
            wf_dir.mkdir(parents=True)
            wf_val_dir.mkdir(parents=True)

            rng = np.random.default_rng(123)
            train_rows, val_rows = [], []
            for idx in range(2):
                wf = (rng.normal(0.0, 0.08, size=(4, EXCERPT_FRAMES_16K))).astype(np.float32)
                np.save(wf_dir / f"tr_{idx:02d}.npy", wf)
                l_raw = measure_loudness_db(wf)
                r = np.array([2.0, 0.0, -1.0, -1.0], dtype=np.float32)
                t = compute_gain_targets(l_raw, r, g0_db=np.zeros(4, dtype=np.float32))
                train_rows.append(
                    {
                        "id": f"tr_{idx}",
                        "song": f"ArtistA - Song{idx}",
                        "split": "train",
                        "audio_path": f"data/cache/logmel/train/tr_{idx:02d}.npy",
                        "prompt": "vokal lebih maju",
                        "prompt_template": "t1",
                        "g0_db": [0.0, 0.0, 0.0, 0.0],
                        "loudness_raw_db": l_raw.tolist(),
                        "loudness_db": t["loudness_db"].tolist(),
                        "balance_target": t["balance_target"].tolist(),
                        "gains_db": t["gains_db"].tolist(),
                        "active_mask": t["active_mask"].tolist(),
                    }
                )
                np.save(wf_val_dir / f"va_{idx:02d}.npy", wf)
                val_rows.append(
                    {
                        "id": f"va_{idx}",
                        "song": f"ArtistB - Val{idx}",
                        "split": "validation",
                        "audio_path": f"data/cache/logmel/validation/va_{idx:02d}.npy",
                        "prompt": "drum lebih maju",
                        "prompt_template": "v1",
                        "g0_db": [0.0, 0.0, 0.0, 0.0],
                        "loudness_raw_db": l_raw.tolist(),
                        "loudness_db": t["loudness_db"].tolist(),
                        "balance_target": t["balance_target"].tolist(),
                        "gains_db": t["gains_db"].tolist(),
                        "active_mask": t["active_mask"].tolist(),
                    }
                )

            tr_json = tmp_dir / "train.json"
            va_json = tmp_dir / "val.json"
            tr_json.write_text(json.dumps(train_rows))
            va_json.write_text(json.dumps(val_rows))

            out_dir = tmp_dir / "gain_cnn"
            common_kwargs = dict(
                encoder="cnn_scratch",
                patience=4,
                batch_size=2,
                effective_batch=2,
                aug_prompt_prob=0.0,
                dynamic_g0=False,
                use_amp=False,
                num_workers=0,
                waveform_dir=tmp_dir / "wf16k",
                mel_power_file=tmp_dir / "mel.npz",
                out_dir=out_dir,
                train_manifest=tr_json,
                val_manifest=va_json,
                skip_test_eval=True,
                text_branch_override=_MockTextBranch(hidden_dim=32),
            )
            # First run 1 epoch and verify clean completion + resume cleanup
            s1 = train_production_model(epochs=1, **common_kwargs)
            self.assertEqual(s1["epochs_run"], 1)
            self.assertTrue((out_dir / "cnn_scratch_indobert_prod_best.pt").is_file())
            self.assertTrue((out_dir / "hf_assets").is_dir())
            self.assertFalse((out_dir / "cnn_scratch_indobert_prod_resume.pt").is_file())

            # Calling again with resume=True and same epochs skips immediately
            s_skip = train_production_model(epochs=1, resume=True, **common_kwargs)
            self.assertEqual(s_skip["epochs_run"], 1)
            self.assertEqual(s_skip["best_epoch"], s1["best_epoch"])

            # Simulate an interrupted run at epoch 1 (remove summary, craft resume state) -> resume to epoch 2
            (out_dir / "production_summary.json").unlink()
            best_ckpt = torch.load(out_dir / "cnn_scratch_indobert_prod_best.pt", map_location="cpu", weights_only=False)
            dummy_model = EncoderProbeModel(
                encoder_name="cnn_scratch",
                mode="bimodal",
                config=best_ckpt["config"],
                load_pretrained_weights=False,
                text_branch_override=_MockTextBranch(hidden_dim=32),
            )
            dummy_model.load_state_dict(best_ckpt["state_dict"], strict=True)
            dummy_opt = torch.optim.AdamW(dummy_model.build_param_groups(best_ckpt["config"]), weight_decay=0.0)
            dummy_sched = torch.optim.lr_scheduler.LambdaLR(dummy_opt, lambda _: 1.0)
            torch.save(
                {
                    "encoder": "cnn_scratch",
                    "epoch": 1,
                    "model_state_dict": best_ckpt["state_dict"],
                    "optimizer_state_dict": dummy_opt.state_dict(),
                    "scheduler_state_dict": dummy_sched.state_dict(),
                    "scaler_state_dict": None,
                    "best_val_mae": best_ckpt["validation"]["mae_db"],
                    "best_epoch": 1,
                    "best_metrics": best_ckpt["validation"],
                    "history": s1["history"],
                    "elapsed_sec": 1.0,
                    "early_stopped": False,
                },
                out_dir / "cnn_scratch_indobert_prod_resume.pt",
            )
            s2 = train_production_model(epochs=2, resume=True, **common_kwargs)
            self.assertEqual(s2["epochs_run"], 2)
            self.assertEqual([h["epoch"] for h in s2["history"]], [1, 2])
            self.assertFalse((out_dir / "cnn_scratch_indobert_prod_resume.pt").is_file())

    def test_deployment_hardening_wal_privacy_gzip_and_cache_headers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prod = tmp_dir / "prod"
            (prod / "gain" / "cnn_scratch").mkdir(parents=True)
            (prod / "gain" / "cnn_scratch" / "cnn_scratch_indobert_prod_best.pt").write_bytes(b"stub")
            (prod / "eq" / "spectral_cnn").mkdir(parents=True)
            (prod / "eq" / "spectral_cnn" / "spectral_cnn_indobert_eq_best.pt").write_bytes(b"stub")

            db = AppDatabase(tmp_dir / "wal_test.db")
            with db._connect() as conn:
                journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(journal_mode).lower(), "wal")

            registry = ModelRegistry(
                production_dir=prod,
                experiments_dir=tmp_dir / "exp",
                legacy_dir=tmp_dir / "legacy",
            )
            app = create_app(
                registry=registry,
                session_store=MixSessionStore(max_sessions=2, ttl_seconds=60.0),
                musdb_root=tmp_dir / "musdb",
                database=db,
                auth_secret=b"unit-test-secret-key-at-least-32-bytes!",
                preload_model=False,
            )
            with TestClient(app) as client:
                # 1. Public model listings must not disclose absolute server filesystem paths
                for ep in ("/api/models", "/api/eq-models", "/api/pan-models"):
                    r = client.get(ep)
                    self.assertEqual(r.status_code, 200)
                    for item in r.json():
                        self.assertIsNone(item.get("path"), f"{ep} leaked path: {item}")

                # 2. Large JSON response should be GZip-compressed when client accepts gzip
                rp = client.get("/api/presets", headers={"Accept-Encoding": "gzip"})
                self.assertEqual(rp.status_code, 200)
                self.assertEqual(rp.headers.get("content-encoding"), "gzip")

                # 3. Built frontend static assets should carry proper Cache-Control headers if dist exists
                if (ROOT / "frontend" / "dist" / "index.html").is_file():
                    ri = client.get("/")
                    self.assertEqual(ri.status_code, 200)
                    self.assertEqual(ri.headers.get("cache-control"), "no-cache")
                    asset = next((ROOT / "frontend" / "dist" / "assets").glob("*.js"), None)
                    if asset is not None:
                        ra = client.get(f"/assets/{asset.name}")
                        self.assertEqual(ra.status_code, 200)
                        self.assertIn("immutable", ra.headers.get("cache-control", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
