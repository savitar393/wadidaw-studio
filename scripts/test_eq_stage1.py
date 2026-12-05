"""Automated unittest suite and offline smoke tests for Stage 1 Text-Guided 3-Band EQ v2."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scripts.train_eq_model import (
    EQ_PROTOCOL_VERSION,
    evaluate_eq_rule_baseline,
    train_eq_model,
)
from wadidaw.data.eq_prompts import (
    EQ_BAND_ADJ_PHRASES,
    EQ_BAND_LABELS,
    EQ_SENTENCE_FRAMES,
    EQ_TONE_PHRASES,
    EQ_TONE_PROFILES,
    EQHoldoutGuard,
    build_eq_split_records,
    generate_compositional_train_eq_prompt,
    generate_human_eq_test_prompts,
    parse_prompt_to_eq_db,
)
from wadidaw.data.musdb import ROOT, render_gain_staged_mix
from wadidaw.dsp_eq import (
    N_EQ_BANDS,
    N_SPECTRAL_EQ_FEATS,
    apply_3band_eq_fft_torch,
    apply_3band_eq_sos,
    apply_eq_guardrail_torch,
    center_eq_bands_torch,
    compute_3band_profile_torch,
    compute_8band_log_energy_torch,
    compute_eq_v2_target_torch,
    compute_spectral_eq_features,
)
from wadidaw.models.eq_probe import (
    CLAPHTSATAudioEncoder,
    EQProbeModel,
    compute_eq_loss,
    export_eq_hf_assets,
    is_eq_probe_payload,
)


class _DummyEQTextBranch(nn.Module):
    """Lightweight offline deterministic hash-embedding text branch for unit/smoke tests."""

    is_pretrained = False

    def __init__(self, vocab_size: int = 64, hidden_dim: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4 * N_EQ_BANDS),
        )

    def forward(self, prompts, device: torch.device) -> torch.Tensor:
        rows = []
        for p in prompts:
            toks = [sum(ord(ch) for ch in w) % self.vocab_size for w in str(p).lower().split()][:16]
            if not toks:
                toks = [0]
            idx = torch.tensor(toks, dtype=torch.long, device=device)
            rows.append(self.embed(idx).mean(dim=0))
        pooled = torch.stack(rows, dim=0)
        raw = self.head(pooled).reshape(-1, 4, N_EQ_BANDS)
        return center_eq_bands_torch(6.0 * torch.tanh(center_eq_bands_torch(raw) / 6.0))


class TestEQStage1(unittest.TestCase):
    def test_3band_eq_identity_and_band_response(self) -> None:
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        mono = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        stereo = np.stack([mono, 0.5 * mono], axis=-1)

        out_mono = apply_3band_eq_sos(mono, [0.0, 0.0, 0.0], sample_rate=sr)
        out_stereo = apply_3band_eq_sos(stereo, [0.0, 0.0, 0.0], sample_rate=sr)
        self.assertTrue(np.allclose(out_mono, mono, atol=1e-6))
        self.assertTrue(np.allclose(out_stereo, stereo, atol=1e-6))

        fft_zero = apply_3band_eq_fft_torch(
            torch.from_numpy(mono).unsqueeze(0),
            torch.zeros((1, 3), dtype=torch.float32),
            sample_rate=sr,
        )
        self.assertTrue(torch.allclose(fft_zero.squeeze(0), torch.from_numpy(mono), atol=1e-5))

        for freq, band_idx in ((80.0, 0), (1000.0, 1), (6000.0, 2)):
            tone = 0.2 * np.sin(2.0 * np.pi * freq * t)
            eq = [0.0, 0.0, 0.0]
            eq[band_idx] = 6.0
            boosted = apply_3band_eq_sos(tone, eq, sample_rate=sr)
            rms_in = np.sqrt(np.mean(tone[4000:] ** 2))
            rms_out = np.sqrt(np.mean(boosted[4000:] ** 2))
            gain_measured_db = 20.0 * np.log10(rms_out / rms_in)
            self.assertGreaterEqual(gain_measured_db, 4.5)
            self.assertLessEqual(gain_measured_db, 6.5)

    def test_3band_eq_sos_vs_fft_torch_parity_and_gradients(self) -> None:
        rng = np.random.default_rng(123)
        sr = 16000
        x = rng.normal(0.0, 0.1, size=sr * 4).astype(np.float32)
        eq_vals = np.array([3.5, -2.0, -1.5], dtype=np.float32)

        y_sos = apply_3band_eq_sos(x, eq_vals, sample_rate=sr)
        eq_t = torch.tensor(eq_vals, dtype=torch.float32, requires_grad=True)
        y_fft = apply_3band_eq_fft_torch(torch.from_numpy(x), eq_t, sample_rate=sr)

        e_sos = compute_8band_log_energy_torch(torch.from_numpy(y_sos), sample_rate=sr)
        e_fft = compute_8band_log_energy_torch(y_fft.detach(), sample_rate=sr)
        max_band_diff = float(torch.max(torch.abs(e_sos - e_fft)).item())
        self.assertLess(max_band_diff, 0.25)

        loss = y_fft.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(eq_t.grad)
        assert eq_t.grad is not None
        self.assertTrue(bool(torch.isfinite(eq_t.grad).all()))
        self.assertGreater(float(eq_t.grad.abs().sum().item()), 1e-6)

    def test_3band_profile_gain_invariance_and_spectral_guardrail(self) -> None:
        rng = np.random.default_rng(21)
        x = torch.from_numpy(rng.normal(0.0, 0.08, size=(2, 4, 32000)).astype(np.float32))
        b_orig = compute_3band_profile_torch(x, sample_rate=16000)
        b_scaled = compute_3band_profile_torch(x * (10.0 ** (6.0 / 20.0)), sample_rate=16000)
        self.assertEqual(tuple(b_orig.shape), (2, 4, 3))
        self.assertTrue(torch.allclose(b_orig.mean(dim=-1), torch.zeros(2, 4), atol=1e-5))
        self.assertTrue(torch.allclose(b_orig, b_scaled, atol=1e-4))

        # Guardrail invariants
        mu = torch.zeros((1, 4, 3))
        sigma = torch.full((1, 4, 3), 2.0)  # safe zone [-5, +5] with k=2.5
        b_extreme_bright = torch.tensor([[[-3.0, -3.0, 6.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])

        # 1) Zero raw EQ must remain exactly zero even if input is outside safe zone
        out_zero = apply_eq_guardrail_torch(torch.zeros_like(b_extreme_bright), b_extreme_bright, mu, sigma, guardrail_sigma=2.5)
        self.assertTrue(torch.allclose(out_zero, torch.zeros_like(out_zero), atol=1e-6))

        # 2) Pushing high band even further past +5 must be damped compared to raw +4 boost
        eq_boost_high = torch.tensor([[[-2.0, -2.0, 4.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        out_boost = apply_eq_guardrail_torch(eq_boost_high, b_extreme_bright, mu, sigma, guardrail_sigma=2.5)
        self.assertLess(float(out_boost[0, 0, 2].item()), 2.0)
        self.assertTrue(torch.allclose(out_boost.mean(dim=-1), torch.zeros(1, 4), atol=1e-5))

        # 3) Cutting high band (moving back toward safe zone) must pass through untouched
        eq_cut_high = torch.tensor([[[1.5, 1.5, -3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        out_cut = apply_eq_guardrail_torch(eq_cut_high, b_extreme_bright, mu, sigma, guardrail_sigma=2.5)
        self.assertTrue(torch.allclose(out_cut, eq_cut_high, atol=1e-5))

    def test_spectral_eq_features_shape_and_activity(self) -> None:
        rng = np.random.default_rng(7)
        wf = np.zeros((2, 4, 32000), dtype=np.float32)
        wf[:, :3, :] = rng.normal(0.0, 0.08, size=(2, 3, 32000)).astype(np.float32)
        feats = compute_spectral_eq_features(torch.from_numpy(wf), sample_rate=16000)
        self.assertEqual(tuple(feats.shape), (2, 4, N_SPECTRAL_EQ_FEATS))
        self.assertTrue(bool(torch.isfinite(feats).all()))
        self.assertTrue(bool(torch.all(feats[:, :3, -1] == 1.0)))
        self.assertTrue(bool(torch.all(feats[:, 3, -1] == 0.0)))

    def test_render_gain_staged_mix_backward_compatible_with_optional_eq(self) -> None:
        rng = np.random.default_rng(9)
        stems = {
            name: rng.normal(0.0, 0.05, size=(44100, 2)).astype(np.float32)
            for name in ("vocals", "drums", "bass", "other")
        }
        gains = np.array([1.0, -1.0, 0.0, -2.0], dtype=np.float32)
        mask = np.array([True, True, True, False], dtype=bool)

        res_plain = render_gain_staged_mix(stems, gains, active_mask=mask)
        self.assertNotIn("effective_eq_db", res_plain)

        res_zero_eq = render_gain_staged_mix(
            stems, gains, active_mask=mask, eq_db=np.zeros((4, 3), dtype=np.float32)
        )
        self.assertTrue(np.allclose(res_plain["mix"], res_zero_eq["mix"], atol=1e-6))
        self.assertIn("effective_eq_db", res_zero_eq)

        eq_active = np.array(
            [[2.5, 0.5, -3.0], [-2.0, -0.5, 2.5], [0.0, 0.0, 0.0], [3.0, -1.0, -2.0]],
            dtype=np.float32,
        )
        res_eq = render_gain_staged_mix(stems, gains, active_mask=mask, eq_db=eq_active)
        self.assertFalse(np.allclose(res_plain["mix"], res_eq["mix"]))
        self.assertEqual(res_eq["effective_eq_db"]["other"], {"low": 0.0, "mid": 0.0, "high": 0.0})

    def test_eq_prompt_vocabularies_strictly_disjoint_across_splits(self) -> None:
        splits = ("train", "validation", "test")
        for name, table in (
            ("EQ_TONE_PHRASES", EQ_TONE_PHRASES),
            ("EQ_BAND_LABELS", EQ_BAND_LABELS),
            ("EQ_BAND_ADJ_PHRASES", EQ_BAND_ADJ_PHRASES),
        ):
            sets = {}
            for sp in splits:
                vals = set()
                for v in table[sp].values():
                    vals.update(p.casefold() for p in v)
                sets[sp] = vals
            self.assertTrue(sets["train"].isdisjoint(sets["validation"]), f"{name} train/val overlap")
            self.assertTrue(sets["train"].isdisjoint(sets["test"]), f"{name} train/test overlap")
            self.assertTrue(sets["validation"].isdisjoint(sets["test"]), f"{name} val/test overlap")

        frame_sets = {sp: {f.casefold() for f in EQ_SENTENCE_FRAMES[sp]} for sp in splits}
        self.assertTrue(frame_sets["train"].isdisjoint(frame_sets["validation"]))
        self.assertTrue(frame_sets["train"].isdisjoint(frame_sets["test"]))
        self.assertTrue(frame_sets["validation"].isdisjoint(frame_sets["test"]))

        for k, vec in EQ_TONE_PROFILES.items():
            self.assertLess(abs(sum(vec)), 1e-5, f"Tone profile {k} not zero-mean: {vec}")

    def test_human_eq_prompts_holdout_guard_and_rule_parser(self) -> None:
        human = generate_human_eq_test_prompts()
        self.assertEqual(len(human), 160)
        types = [r["prompt_type"] for r in human]
        self.assertEqual(types.count("eq_only"), 70)
        self.assertEqual(types.count("gain_and_eq"), 55)
        self.assertEqual(types.count("neutral_gain_only"), 35)

        norm_prompts = [" ".join(r["prompt"].casefold().split()) for r in human]
        self.assertEqual(len(norm_prompts), len(set(norm_prompts)))
        for r in human:
            tau = np.asarray(r["tau_target"], dtype=np.float32)
            self.assertEqual(tau.shape, (4, 3))
            self.assertTrue(np.allclose(tau.mean(axis=-1), 0.0, atol=1e-5))

        neutral_errs = [
            float(np.max(np.abs(parse_prompt_to_eq_db(r["prompt"])["tau_target"])))
            for r in human
            if r["prompt_type"] == "neutral_gain_only"
        ]
        self.assertEqual(max(neutral_errs), 0.0)

        dummy_base = [
            {
                "song": f"Song {i}",
                "artist": "Art",
                "audio_path": f"data/cache/logmel/test/test_{i:04d}_ex00.npy",
                "active_mask": [True] * 4,
            }
            for i in range(60)
        ]
        train_rec = build_eq_split_records(dummy_base[:20], "train", seed=10)
        val_rec = build_eq_split_records(dummy_base[20:35], "validation", seed=20)
        human_rec = build_eq_split_records(dummy_base[35:], "test_human_eq", seed=30, human_prompts=human)

        baseline = evaluate_eq_rule_baseline(human_rec)
        self.assertEqual(baseline["neutral_leakage_mae_db"], 0.0)
        self.assertGreaterEqual(baseline["tau_direction_acc"], 85.0)

        guard = EQHoldoutGuard.from_records(train_records=train_rec, holdout_record_groups=[val_rec, human_rec])
        rng = np.random.default_rng(99)
        for _ in range(50):
            aug = generate_compositional_train_eq_prompt(rng, guard=guard)
            self.assertNotIn(" ".join(aug["prompt"].casefold().split()), guard.forbidden_prompts)

    def test_clap_gpu_mel_exact_parity_with_hf_feature_extractor(self) -> None:
        from transformers import ClapFeatureExtractor

        fe = ClapFeatureExtractor(truncation="rand_trunc")
        enc = CLAPHTSATAudioEncoder(load_pretrained_weights=False)
        rng = np.random.default_rng(55)
        x48 = rng.normal(0.0, 0.1, size=480000).astype(np.float32)

        ref = fe._np_extract_fbank_features(x48, fe.mel_filters_slaney)
        gpu_mel = enc.extract_clap_mel_gpu(torch.from_numpy(x48).unsqueeze(0), input_sr=48000)
        self.assertEqual(tuple(gpu_mel.shape), (1, 1, 1001, 64))
        diff = float(np.max(np.abs(ref - gpu_mel.squeeze(0).squeeze(0).numpy())))
        self.assertLess(diff, 1e-3)

    def test_eq_probe_v2_forward_backward_spectral_cnn_and_clap(self) -> None:
        ref_mean = np.array(
            [[-2.0, 3.0, -1.0], [1.0, 0.5, -1.5], [5.0, -1.0, -4.0], [-0.5, 1.0, -0.5]],
            dtype=np.float32,
        )
        ref_std = np.full((4, 3), 3.0, dtype=np.float32)

        for encoder_name in ("spectral_cnn", "clap_htsat"):
            with self.subTest(encoder=encoder_name):
                model = EQProbeModel(
                    encoder_name=encoder_name,
                    config={"d_model": 64},
                    load_pretrained_weights=False,
                    text_branch_override=_DummyEQTextBranch(),
                    ref_mean=ref_mean,
                    ref_std=ref_std,
                )
                bsz = 1
                n_samples = 16000 * 2 if encoder_name == "spectral_cnn" else 16000 * 8
                wf = torch.randn(bsz, 4, n_samples) * 0.05
                wf[:, 3, :] = 0.0
                mask = torch.tensor([[True, True, True, False]])
                prompts = ["vokal terasa hangat, drum lebih cerah"]

                out = model(wf, prompts, active_mask=mask, clamp_output=False)
                self.assertEqual(tuple(out["eq_pred"].shape), (bsz, 4, 3))
                self.assertEqual(tuple(out["band_profile_pred"].shape), (bsz, 4, 3))
                self.assertEqual(tuple(out["tau_pred"].shape), (bsz, 4, 3))
                self.assertTrue(torch.allclose(out["eq_pred"].mean(dim=-1), torch.zeros(bsz, 4), atol=1e-5))
                self.assertTrue(torch.allclose(out["band_profile_pred"].mean(dim=-1), torch.zeros(bsz, 4), atol=1e-5))
                self.assertTrue(bool(torch.all(out["eq_pred"][:, 3, :] == 0.0)))

                # Prompt-only mode with guardrail disabled must equal tau_pred identically
                out_po = model(wf, prompts, active_mask=mask, auto_tone_gamma=0.0, guardrail_sigma=0.0, clamp_output=True)
                self.assertTrue(torch.allclose(out_po["eq_pred"], out_po["tau_pred"], atol=1e-5))

                band_true = compute_3band_profile_torch(wf, sample_rate=16000) * mask.float().unsqueeze(-1)
                tau = torch.tensor([[[2.5, 0.5, -3.0], [-2.0, -0.5, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
                eq_target = compute_eq_v2_target_torch(
                    tau,
                    band_true,
                    model.ref_mean,
                    model.ref_std,
                    active_mask=mask,
                )
                losses = compute_eq_loss(
                    out,
                    waveform=wf,
                    eq_target=eq_target,
                    band_profile_true=band_true,
                    tau_target=tau,
                    active_mask=mask,
                    neutral_tau_weight=1.5,
                )
                self.assertTrue(bool(torch.isfinite(losses["loss"])))
                losses["loss"].backward()
                grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
                self.assertGreater(grad_norm, 0.0)

        # Regression test: unbounded linear band_profile_head must represent extreme bass profiles (> 24 dB)
        bass_model = EQProbeModel(
            encoder_name="spectral_cnn",
            config={"d_model": 32},
            load_pretrained_weights=False,
            text_branch_override=_DummyEQTextBranch(),
        ).eval()
        with torch.no_grad():
            final_lin = bass_model.band_profile_head[-1]
            assert isinstance(final_lin, nn.Linear)
            final_lin.weight.zero_()
            final_lin.bias.copy_(torch.tensor([34.0, -2.0, -32.0]))
            out_bass = bass_model(torch.randn(1, 4, 16000) * 0.05, ["bass bulat"])
        self.assertGreater(float(out_bass["band_profile_pred"][0, 2, 0].item()), 30.0)
        self.assertLess(float(out_bass["band_profile_pred"][0, 2, 2].item()), -30.0)

    def test_eq_v2_training_smoke_and_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wf_dir = tmp_path / "waveform16k"
            out_dir = tmp_path / "eq_v2_out"
            rng = np.random.default_rng(42)

            def _make_split(split_name: str, count: int):
                split_dir = wf_dir / ("test" if split_name.startswith("test") else split_name)
                split_dir.mkdir(parents=True, exist_ok=True)
                base = []
                for i in range(count):
                    stem_id = f"{split_name}_{i:04d}_ex00"
                    arr = rng.normal(0.0, 0.05, size=(4, 16000)).astype(np.float32)
                    np.save(split_dir / f"{stem_id}.npy", arr)
                    base.append(
                        {
                            "song": f"Song_{split_name}_{i}",
                            "artist": "SmokeArtist",
                            "audio_path": f"data/cache/logmel/{split_dir.name}/{stem_id}.npy",
                            "active_mask": [True, True, True, True],
                        }
                    )
                return build_eq_split_records(base, split_name, seed=100 + count)

            custom_records = {
                "train": _make_split("train", 6),
                "validation": _make_split("validation", 4),
                "test_human": _make_split("test_human", 4),
                "test_synthetic": _make_split("test_synthetic", 4),
            }

            summary = train_eq_model(
                encoder="spectral_cnn",
                epochs=2,
                patience=2,
                seed=42,
                batch_size=2,
                effective_batch=2,
                preload_waveform=True,
                num_workers=0,
                use_amp=False,
                waveform_dir=wf_dir,
                out_dir=out_dir,
                load_pretrained_weights=False,
                text_branch_override=_DummyEQTextBranch(),
                custom_records=custom_records,
            )

            ckpt_path = Path(summary["checkpoint"])
            self.assertTrue(ckpt_path.is_file())
            self.assertEqual(summary["protocol_version"], EQ_PROTOCOL_VERSION)
            self.assertTrue((out_dir / "eq_summary.json").is_file())
            self.assertTrue((out_dir / "train_history.csv").is_file())
            self.assertIn("band_profile_mae_db", summary["validation"])
            self.assertIn("prompt_only_eq_mae_db", summary["validation"])
            self.assertIn("guardrail_trigger_rate", summary["validation"])
            self.assertIsNotNone(summary["test_human_eq"])
            self.assertIsNotNone(summary["test_synthetic_eq"])
            self.assertIsNotNone(summary["rule_baseline"]["test_human_eq"])

            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertTrue(is_eq_probe_payload(payload))
            self.assertEqual(payload["protocol_version"], EQ_PROTOCOL_VERSION)
            self.assertIn("ref_mean", payload)
            self.assertIn("ref_std", payload)

            clap_model = EQProbeModel(
                encoder_name="clap_htsat",
                config={"d_model": 64},
                load_pretrained_weights=False,
                text_branch_override=_DummyEQTextBranch(),
            ).eval()
            assets_dir = export_eq_hf_assets(clap_model, tmp_path / "clap_assets")
            self.assertTrue((assets_dir / "clap" / "config.json").is_file())
            self.assertTrue((assets_dir / "clap" / "preprocessor_config.json").is_file())

            reloaded = EQProbeModel(
                encoder_name="spectral_cnn",
                config=payload["config"],
                load_pretrained_weights=False,
                text_branch_override=_DummyEQTextBranch(),
            )
            reloaded.load_state_dict(payload["state_dict"], strict=True)
            reloaded.eval()
            # Verify train reference stats survived state_dict roundtrip identically
            self.assertTrue(torch.allclose(reloaded.ref_mean, torch.tensor(payload["ref_mean"], dtype=torch.float32), atol=1e-5))
            self.assertTrue(torch.allclose(reloaded.ref_std, torch.tensor(payload["ref_std"], dtype=torch.float32), atol=1e-5))

            sample_wf = torch.randn(1, 4, 16000) * 0.05
            with torch.no_grad():
                out_reload = reloaded(sample_wf, ["vokal terasa hangat"])
            self.assertEqual(tuple(out_reload["eq_pred"].shape), (1, 4, 3))

    def test_colab_eq_notebook_valid_json_and_python_syntax(self) -> None:
        nb_path = ROOT / "notebooks" / "3_train_eq_3band.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            compile(src, f"{nb_path.name}:cell_{idx}", "exec")

    def test_fastapi_eq_endpoints_and_registry_isolation(self) -> None:
        import io
        import soundfile as sf
        from fastapi.testclient import TestClient
        from wadidaw.api.db import AppDatabase
        from wadidaw.api.main import create_app
        from wadidaw.api.service import MixSessionStore, ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prod_dir = tmp_dir / "prod"
            (prod_dir / "gain" / "ast").mkdir(parents=True, exist_ok=True)
            (prod_dir / "eq" / "spectral_cnn").mkdir(parents=True, exist_ok=True)
            # Placeholder checkpoint files to verify strict Gain vs EQ registry discovery isolation
            (prod_dir / "gain" / "ast" / "ast_indobert_prod_best.pt").write_bytes(b"stub")
            (prod_dir / "eq" / "spectral_cnn" / "spectral_cnn_indobert_eq_best.pt").write_bytes(b"stub")
            (prod_dir / "eq" / "spectral_cnn" / "spectral_cnn_indobert_eq_v2_resume.pt").write_bytes(b"stub")

            registry = ModelRegistry(
                production_dir=prod_dir,
                experiments_dir=tmp_dir / "exp",
                legacy_dir=tmp_dir / "legacy",
            )
            gain_ids = [m.id for m in registry.list_models()]
            eq_ids = [m.id for m in registry.list_eq_models()]
            self.assertIn("production:ast_indobert_prod_best", gain_ids)
            self.assertTrue(all("eq" not in mid for mid in gain_ids))
            self.assertIn("production_eq:spectral_cnn_indobert_eq_best", eq_ids)
            self.assertTrue(all("resume" not in mid for mid in eq_ids))

            store = MixSessionStore(max_sessions=4, ttl_seconds=60.0)
            db = AppDatabase(tmp_dir / "eq_api_test.db")
            app = create_app(
                registry=registry,
                session_store=store,
                database=db,
                musdb_root=tmp_dir / "empty_musdb",
                preload_model=False,
            )

            rng = np.random.default_rng(17)
            wav_bytes = {}
            for name in ("vocals", "drums", "bass", "other"):
                buf = io.BytesIO()
                sf.write(buf, rng.normal(0.0, 0.08, size=(16000 * 2, 2)).astype(np.float32), 16000, format="WAV")
                wav_bytes[name] = buf.getvalue()

            with TestClient(app) as client:
                eq_resp = client.get("/api/eq-models")
                self.assertEqual(eq_resp.status_code, 200)
                self.assertGreaterEqual(len(eq_resp.json()), 2)

                files = {k: (f"{k}.wav", v, "audio/wav") for k, v in wav_bytes.items()}
                mix_resp = client.post(
                    "/api/mix",
                    data={
                        "prompt": "vokal paling menonjol dan hangat, bass tidak mendem",
                        "model_id": "dsp_fallback",
                        "enable_eq": "true",
                        "eq_model_id": "eq_rule_fallback",
                        "eq_auto_tone_gamma": "0.4",
                    },
                    files=files,
                )
                self.assertEqual(mix_resp.status_code, 200, mix_resp.text)
                body = mix_resp.json()
                self.assertTrue(body["enable_eq"])
                self.assertEqual(body["eq_model_used"], "eq_rule_fallback")
                self.assertGreater(body["eq_db"]["vocals"]["low"], 1.5)
                self.assertLess(body["eq_db"]["bass"]["low"], -1.5)

                # Manual 3-band EQ rerender
                manual_eq = {
                    "vocals": {"low": -2.0, "mid": 1.0, "high": 3.0},
                    "drums": {"low": 1.0, "mid": 0.0, "high": 1.5},
                    "bass": {"low": 2.5, "mid": -1.0, "high": -2.0},
                    "other": {"low": 0.0, "mid": 0.0, "high": 0.0},
                }
                rr = client.post(
                    f"/api/mix/{body['mix_id']}/rerender",
                    json={
                        "gains_db": body["gains_db"],
                        "eq_db": manual_eq,
                        "enable_eq": True,
                        "enable_limiter": True,
                        "target_peak_dbfs": -1.0,
                    },
                )
                self.assertEqual(rr.status_code, 200, rr.text)
                rr_body = rr.json()
                self.assertTrue(rr_body["enable_eq"])
                self.assertAlmostEqual(rr_body["eq_db"]["vocals"]["high"], 3.0, places=2)
                self.assertEqual(rr_body["version"], 2)

                # Custom download filename + header sanitization check
                dl_resp = client.get(
                    f"/api/mix/{body['mix_id']}/audio",
                    params={"variant": "mixed", "download": "true", "filename": "Lagu Keren - Final"},
                )
                self.assertEqual(dl_resp.status_code, 200)
                cd = dl_resp.headers.get("content-disposition", "")
                self.assertIn('filename="Lagu Keren - Final.wav"', cd)

                unsafe_resp = client.get(
                    f"/api/mix/{body['mix_id']}/audio",
                    params={"variant": "mixed", "download": "true", "filename": '../../evil"\r\nname.wav'},
                )
                self.assertEqual(unsafe_resp.status_code, 200)
                unsafe_cd = unsafe_resp.headers.get("content-disposition", "")
                self.assertNotIn("/", unsafe_cd)
                self.assertNotIn("\r", unsafe_cd)
                self.assertNotIn("\n", unsafe_cd)
                self.assertIn(".wav", unsafe_cd)


if __name__ == "__main__":
    unittest.main()
