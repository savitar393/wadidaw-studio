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
    EncoderProbeModel,
    compute_level_features,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
