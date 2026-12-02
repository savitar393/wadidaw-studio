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

from wadidaw.api.main import create_app
from wadidaw.api.service import MixSessionStore, ModelRegistry
from wadidaw.app.inference import (
    apply_headroom_limiter,
    clear_model_cache,
    predict_and_render_mix,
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
from scripts.train_production_ast import train_production_model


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
        train_m = ROOT / "data" / "cache" / "prompts_full" / "train_samples.json"
        val_m = ROOT / "data" / "cache" / "prompts_full" / "validation_samples.json"
        ts_m = ROOT / "data" / "cache" / "prompts_full" / "test_synthetic_samples.json"
        th_m = ROOT / "data" / "prompts" / "test_human_samples.json"

        guard = HoldoutGuard.from_manifests(train_m, val_m, ts_m, th_m)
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
            app = create_app(registry=registry, session_store=store, musdb_root=tmp_dir / "musdb", preload_model=False)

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

                # 2. Validation error when stems missing
                bad = client.post("/api/mix", data={"prompt": "vokal maju"})
                self.assertEqual(bad.status_code, 400)

                # 3. Full 4-stem WAV upload -> mix -> audio stream -> rerender
                rng = np.random.default_rng(42)
                files = {}
                for stem in STEM_NAMES:
                    arr = (rng.normal(0.0, 0.2, size=(SAMPLE_RATE_MODEL * 2, 2))).astype(np.float32)
                    files[stem] = (f"{stem}.wav", _wav_bytes(arr, sr=SAMPLE_RATE_MODEL), "audio/wav")

                resp = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal paling menonjol, bass agak mundur, drum seimbang",
                        "model_id": "dsp_fallback",
                        "analysis_mode": "auto_active",
                        "enable_limiter": "true",
                        "target_peak_dbfs": "-1.0",
                    },
                    files=files,
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                mix_id = body["mix_id"]
                self.assertEqual(set(body["gains_db"].keys()), set(STEM_NAMES))
                self.assertEqual(body["metrics"]["clipping_rate"], 0.0)
                self.assertLessEqual(body["metrics"]["peak_dbfs"], -0.95)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
