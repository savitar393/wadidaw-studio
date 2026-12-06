import ast
import collections
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from wadidaw.data.musdb import MUSDB_ROOT, ROOT, render_gain_staged_mix
from wadidaw.stereo_mixer import render_stereo


class StereoCacheTests(unittest.TestCase):
    def test_excerpt_manifest(self):
        from scripts.build_stereo_cache import excerpt_jobs
        jobs = excerpt_jobs()
        self.assertEqual(collections.Counter(j.split for j in jobs),
                         {"train": 800, "validation": 200, "test": 500})

    @unittest.skipUnless(MUSDB_ROOT.is_dir(), "Requires local MUSDB18-HQ WAV files")
    def test_cache_one_real_song(self):
        from scripts.build_stereo_cache import build_stereo_cache, excerpt_jobs
        jobs = excerpt_jobs()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "waveform16k_stereo"
            archive = Path(tmp) / "cache.zip"
            paths = build_stereo_cache(directory, workers=2, max_songs=1, zip_out=archive)
            self.assertEqual(len(paths), 10)
            value = np.load(paths[0])
            self.assertEqual(value.shape, (4, 2, 128000))
            self.assertEqual(value.dtype, np.float16)
            self.assertTrue(np.isfinite(value).all())
            self.assertFalse(np.array_equal(value[:, 0], value[:, 1]))
            import soundfile as sf
            from scipy.signal import resample_poly
            job = next(j for j in jobs[:10] if j.start > 0)
            raw, sr = sf.read(job.song_dir / "vocals.wav", start=round(job.start * 44100),
                              frames=352800, dtype="float32", always_2d=True)
            self.assertEqual(sr, 44100)
            at_timestamp = np.load(directory / job.split / (job.name + ".npy"))
            np.testing.assert_array_equal(at_timestamp[0], resample_poly(raw, 160, 441, axis=0).T.astype("float16"))
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(len(z.namelist()), 10)
                self.assertIsNone(z.testzip())


class SpatialDSPTests(unittest.TestCase):
    def test_routing_identity_mono_parity_and_gradients(self):
        from wadidaw.dsp_pan import apply_mid_side_width_np, apply_mid_side_width_torch, apply_stereo_pan_torch
        wave = torch.randn(2, 4, 2, 97, dtype=torch.double)
        transposed = torch.randn(2, 4, 97, 2).transpose(-1, -2)
        self.assertTrue(torch.equal(transposed, apply_mid_side_width_torch(transposed, torch.ones(2, 4))))
        for width in (0., .65, 1., 1.8):
            w = torch.full((2, 4), width, dtype=torch.double, requires_grad=True)
            y = apply_mid_side_width_torch(wave, w)
            np.testing.assert_allclose(y[0, 0].detach().numpy().T,
                                       apply_mid_side_width_np(wave[0, 0].numpy().T, width), atol=1e-12)
            if width == 1:
                self.assertTrue(torch.equal(y, wave))
                y[..., 0, 0].sum().backward()
                self.assertGreater(w.grad.abs().sum().item(), 0.)
            if width == 0:
                self.assertTrue(torch.equal(y[..., 0, :], y[..., 1, :]))
        p = torch.tensor([-.7, -.2, .2, .8], dtype=torch.double, requires_grad=True)
        expected = render_stereo([a.T for a in wave[0]], torch.zeros_like(p), p)
        actual = apply_stereo_pan_torch(wave[0], p).sum(0).T
        torch.testing.assert_close(expected, actual)
        self.assertTrue(torch.autograd.gradcheck(lambda q: apply_stereo_pan_torch(wave[0], q), (p,)))

    def test_features_target_and_renderer(self):
        from wadidaw.dsp_pan import compute_spatial_state_torch, compute_stereo_spatial_features, compute_pan_target_torch
        wave = torch.randn(1, 4, 2, 2048)
        torch.testing.assert_close(compute_spatial_state_torch(wave), compute_spatial_state_torch(.2 * wave))
        from wadidaw.dsp_pan import compute_spatial_state_np
        np.testing.assert_allclose(compute_spatial_state_torch(wave).numpy(), compute_spatial_state_np(wave.numpy()),
                                   rtol=1e-5, atol=1e-6)
        feats = compute_stereo_spatial_features(wave)
        self.assertEqual(feats.shape, (1, 4, 12))
        self.assertTrue((feats.abs() <= 1.00001).all())
        self.assertTrue(torch.isfinite(compute_stereo_spatial_features(wave * 0)).all())
        state = compute_spatial_state_torch(wave)
        mask = torch.tensor([[True, True, True, False]])
        intent = torch.zeros_like(state)
        p, w = compute_pan_target_torch(intent, state, state[0], mask, .35).unbind(-1)
        self.assertTrue((p == 0).all() and (w == 1).all())
        stems = [s.T.numpy() for s in wave[0]]
        old = render_gain_staged_mix(stems, [0]*4)
        new = render_gain_staged_mix(stems, [0]*4, widths=[1]*4)
        np.testing.assert_array_equal(old["mix"], new["mix"])
        mono = render_gain_staged_mix(stems, [0]*4, widths=[0]*4)
        np.testing.assert_array_equal(mono["mix"][:, 0], mono["mix"][:, 1])


class PromptTests(unittest.TestCase):
    def test_curated_and_split_isolation(self):
        from wadidaw.data.pan_prompts import build_pan_manifests, PanHoldoutGuard, parse_prompt_to_spatial
        splits = build_pan_manifests()
        bank = splits["test_curated_pan"]
        self.assertEqual(collections.Counter(x["category"] for x in bank),
                         dict.fromkeys(("pan", "width", "soundstage", "mixed", "neutral"), 300))
        self.assertEqual(len({x["prompt"].casefold() for x in bank}), 1500)
        self.assertEqual(len({x["song"] for x in bank}), 47)
        self.assertEqual(len(splits["train"]), 6400)
        train_counts = collections.Counter(r["category"] for r in splits["train"])
        self.assertEqual(train_counts["neutral"], round(0.24 * 6400))
        self.assertEqual(train_counts["mixed"], round(0.24 * 6400))
        guard = PanHoldoutGuard.from_records([v for k,v in splits.items() if k != "train"])
        self.assertTrue(all(guard.accepts(r) for r in splits["train"]))
        # Verify zero lexical overlap across train vs validation/test phrase templates
        from wadidaw.data.pan_prompts import LEXICON
        def _flat_phrases(lex_dict):
            out = set()
            for key in ("pan_forms", "width_wide_forms", "width_narrow_forms", "gains", "tones", "keep_spatial"):
                out.update(s.casefold() for s in lex_dict[key])
            for group in lex_dict["levels"]:
                out.update(s.casefold() for s in group)
            for group in lex_dict["extremes"].values():
                out.update(s.casefold() for s in group)
            for group in lex_dict["scenes"]:
                out.update(s.casefold() for s in group)
            return out
        train_lex = _flat_phrases(LEXICON["train"])
        self.assertFalse(train_lex & _flat_phrases(LEXICON["validation"]))
        self.assertFalse(train_lex & _flat_phrases(LEXICON["test"]))
        # Verify train-time filler dropout never removes semantic mixing keywords
        from wadidaw.training.pan import _augment_train_prompt
        rng = np.random.default_rng(7)
        for _ in range(50):
            aug = _augment_train_prompt("untuk gitar, jangan geser gitar ke kiri secara penuh", rng).casefold()
            for kw in ("gitar", "jangan", "geser", "kiri", "penuh"):
                self.assertIn(kw, aug)
        self.assertLess(parse_prompt_to_spatial("geser gitar sedikit ke kiri")[3, 0], 0)
        self.assertGreater(parse_prompt_to_spatial("buat drum lebih lebar")[1, 1], 0)
        np.testing.assert_array_equal(parse_prompt_to_spatial("naikkan vokal dan potong frekuensi tengah drum"), 0)
        np.testing.assert_array_equal(parse_prompt_to_spatial("jangan geser gitar ke kiri, angkat volume vokal"), 0)
        # Honest rule baseline must not hardcode held-out validation/test scene strings
        np.testing.assert_array_equal(parse_prompt_to_spatial("dua sayap berjauhan"), 0)
        np.testing.assert_array_equal(parse_prompt_to_spatial("dua ujung berseberangan"), 0)


def tiny_bert(path):
    from transformers import BertConfig, BertTokenizer
    dest = path / "indobert"
    dest.mkdir(parents=True)
    vocab = dest / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nvokal\ngitar\nkiri\nkanan\nlebar\ndrum\n")
    tok = BertTokenizer(vocab_file=str(vocab))
    tok.save_pretrained(dest)
    BertConfig(vocab_size=len(tok), hidden_size=24, num_hidden_layers=1,
               num_attention_heads=4, intermediate_size=48).save_pretrained(dest)


class PanModelTests(unittest.TestCase):
    def test_both_models_and_offline_reload(self):
        from wadidaw.models.pan_probe import PanProbeModel, compute_pan_loss, load_pan_probe_checkpoint, export_pan_hf_assets
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiny_bert(root)
            wave = torch.randn(2, 4, 2, 2048)
            mask = torch.ones(2, 4, dtype=torch.bool)
            for enc in ("text_only", "stereo_cnn"):
                model = PanProbeModel(enc, hf_assets_dir=root, load_pretrained_weights=False)
                args = (wave, ["gitar kiri", "gitar kanan"], mask)
                pred = model(*args)
                loss = compute_pan_loss(pred, wave, torch.rand(2,4,2)-.5, mask,
                                        model.reference, torch.tensor([False, False]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
                model.eval()
                pred = model(*args)
                if enc == "text_only":
                    torch.testing.assert_close(pred["controls"], model(wave.flip(-2), *args[1:])["controls"])
                ckpt = root / (enc + ".pt")
                torch.save(model.payload(), ckpt)
                export_pan_hf_assets(model, root / "hf_assets")
                copy, _ = load_pan_probe_checkpoint(ckpt)
                torch.testing.assert_close(copy(*args)["controls"], pred["controls"])
                # Verify closed gate emits exact zero text intent
                with torch.no_grad():
                    model.text.control_gate.weight.zero_()
                    model.text.control_gate.bias.fill_(-10.0)
                self.assertTrue((model.text(["gitar kiri"], torch.device("cpu")) == 0).all())
                # Verify v1 ungated checkpoint backward compatibility
                v1_model = PanProbeModel(enc, config={"use_gate": False}, hf_assets_dir=root, load_pretrained_weights=False)
                v1_ckpt = root / (enc + "_v1.pt")
                torch.save(v1_model.payload(), v1_ckpt)
                loaded_v1, v1_payload = load_pan_probe_checkpoint(v1_ckpt)
                self.assertEqual(v1_payload["task"], "stereo_pan_width_v1")
                self.assertFalse(loaded_v1.text.use_gate)

    def test_bert_layer_freezing_and_param_groups(self):
        from transformers import BertConfig, BertTokenizer
        from wadidaw.models.pan_probe import PanProbeModel
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "indobert"
            dest.mkdir(parents=True)
            vocab = dest / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nvokal\ngitar\nkiri\nkanan\n")
            tok = BertTokenizer(vocab_file=str(vocab))
            tok.save_pretrained(dest)
            BertConfig(vocab_size=len(tok), hidden_size=24, num_hidden_layers=4,
                       num_attention_heads=4, intermediate_size=48).save_pretrained(dest)
            model = PanProbeModel("stereo_cnn", config={"freeze_bert_layers": 2, "dropout": 0.30},
                                  hf_assets_dir=root, load_pretrained_weights=False)
            self.assertFalse(any(p.requires_grad for p in model.text.model.embeddings.parameters()))
            self.assertFalse(any(p.requires_grad for p in model.text.model.encoder.layer[0].parameters()))
            self.assertFalse(any(p.requires_grad for p in model.text.model.encoder.layer[1].parameters()))
            self.assertTrue(all(p.requires_grad for p in model.text.model.encoder.layer[2].parameters()))
            self.assertTrue(all(p.requires_grad for p in model.text.model.encoder.layer[3].parameters()))
            groups = model.build_param_groups()
            self.assertEqual([(g["lr"], g["weight_decay"]) for g in groups],
                             [(2.5e-5, 0.03), (6e-4, 0.01), (1e-3, 1e-3)])
            # Clamping check: requesting more frozen layers than available still keeps top layer trainable
            clamped = PanProbeModel("text_only", config={"freeze_bert_layers": 10},
                                    hf_assets_dir=root, load_pretrained_weights=False)
            self.assertTrue(all(p.requires_grad for p in clamped.text.model.encoder.layer[-1].parameters()))


class TrainingTests(unittest.TestCase):
    def test_train_resume_and_evaluate(self):
        from scripts.train_pan_model import train_pan_model, evaluate_run
        from wadidaw.data.pan_prompts import CATEGORIES
        from wadidaw.models.pan_probe import load_pan_probe_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiny_bert(root / "assets")
            splits = {}
            for split in ("train", "validation", "test_synthetic_pan", "test_curated_pan"):
                group = []
                directory = root / "audio" / split
                directory.mkdir(parents=True)
                for i, category in enumerate(CATEGORIES):
                    path = directory / f"{i}.npy"
                    np.save(path, np.random.default_rng(i).normal(0, .1, (4,2,2048)).astype("float16"))
                    intent = np.zeros((4,2))
                    if category != "neutral":
                        intent[i % 4, 0] = -.55
                    group.append(dict(id=split+str(i), song=split, artist=split, split=split,
                                      prompt="gitar kiri" if i%2 else "gitar kanan", category=category,
                                      active_mask=[True]*4, intent=intent.tolist(), audio_path=str(path)))
                splits[split] = group
            for enc in ("text_only", "stereo_cnn"):
                out = root / enc
                kw = dict(encoder=enc, out_dir=out, waveform_dir=root/"audio", records=splits,
                          epochs=2, batch_size=2, effective_batch=4, hf_assets_dir=root/"assets",
                          load_pretrained_weights=False, device="cpu", dynamic=False)
                train_pan_model(**kw, stop_after=1)
                result = train_pan_model(**kw, resume=True)
                self.assertEqual(len(result["history"]), 2)
                self.assertTrue((out / "history.csv").is_file())
                model, _ = load_pan_probe_checkpoint(out/"best.pt")
                self.assertEqual(model.encoder_name, enc)
                metrics = evaluate_run(out, splits, root/"audio", 2, "cpu")
                self.assertIn("neutral_leakage", metrics["test_curated_pan"]["auto_balance"])
                self.assertIn("spatial_rule_fallback", metrics)
                self.assertIn("validation_direction_acc", result["gate_calibration"])

            # Verify warm-start + freeze_audio preserves exact audio encoder weights while updating text weights
            src_ckpt = root / "stereo_cnn" / "best.pt"
            src_sd = torch.load(src_ckpt, map_location="cpu", weights_only=True)["state_dict"]
            warm_out = root / "stereo_cnn_warm"
            train_pan_model(
                encoder="stereo_cnn", out_dir=warm_out, waveform_dir=root/"audio", records=splits,
                epochs=1, batch_size=2, effective_batch=4, hf_assets_dir=root/"assets",
                load_pretrained_weights=False, device="cpu", dynamic=False,
                init_audio_from=src_ckpt, freeze_audio=True,
            )
            warm_sd = torch.load(warm_out / "best.pt", map_location="cpu", weights_only=True)["state_dict"]
            torch.testing.assert_close(warm_sd["encoder.conv.0.weight"], src_sd["encoder.conv.0.weight"])
            torch.testing.assert_close(warm_sd["state_head.0.weight"], src_sd["state_head.0.weight"])


class NotebookTests(unittest.TestCase):
    def test_notebook_entrypoints(self):
        nb = json.loads((ROOT / "notebooks/4_train_panning.ipynb").read_text())
        self.assertEqual(nb["nbformat"], 4)
        code = []
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                source = "".join(c["source"])
                ast.parse(source)
                code.append(source)
        self.assertIn("--evaluate", "\n".join(code))
        self.assertIn("--preflight", "\n".join(code))


class PanningApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_panning_model_selection_reaches_audio_and_survives_rerender(self):
        import io

        import httpx
        import soundfile as sf
        from wadidaw.api.db import AppDatabase
        from wadidaw.api.main import create_app
        from wadidaw.api.service import ModelRegistry
        from wadidaw.data.prompts import STEM_NAMES
        from wadidaw.models.pan_probe import PanProbeModel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = ModelRegistry(production_dir=root, experiments_dir=root/"exp", legacy_dir=root/"legacy")
            folder = root/"pan/stereo_cnn/seed_43"
            tiny_bert(folder/"hf_assets")
            model = PanProbeModel("stereo_cnn", hf_assets_dir=folder/"hf_assets", load_pretrained_weights=False)
            with torch.no_grad():
                model.text.pan_head.weight.zero_()
                model.text.pan_head.bias.fill_(.5)
                model.text.width_delta_head.weight.zero_()
                model.text.width_delta_head.bias.fill_(-.5)
                model.text.control_gate.weight.zero_()
                model.text.control_gate.bias.fill_(5.0)
            torch.save(model.payload(), folder/"best.pt")
            (root/"pan/selection.json").write_text('{"encoder":"stereo_cnn","seed":43}')
            app = create_app(registry=registry, database=AppDatabase(root/"db"), auth_secret=b"pan-test")

            buf = io.BytesIO()
            audio = np.random.default_rng(42).normal(0, .04, size=(32000, 2))
            sf.write(buf, audio, 16000, format="WAV")
            files = {stem: (f"{stem}.wav", buf.getvalue(), "audio/wav") for stem in STEM_NAMES}

            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver",
            ) as client:
                choices = await client.get("/api/pan-models")
                self.assertEqual(choices.status_code, 200)
                self.assertEqual([item["id"] for item in choices.json()], ["dsp", "stereo_cnn"])

                registration = await client.post("/api/auth/register", json={
                    "email": "panning@example.com", "display_name": "Panning", "password": "test-password",
                })
                self.assertEqual(registration.status_code, 200, registration.text)
                client.headers["Authorization"] = f"Bearer {registration.json()['access_token']}"

                async def make_mix(prompt, **settings):
                    response = await client.post("/api/mix", data={
                        "prompt": prompt, "model_id": "dsp_fallback",
                        "enable_limiter": "false", "enable_pan": "true", **settings,
                    }, files=files)
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                neutral = await make_mix("jangan geser gitar ke kiri")
                dsp = await make_mix("geser gitar ke kiri, buat drum lebih lebar")
                cnn = await make_mix("geser gitar ke kiri", pan_model_id="stereo_cnn")
                balanced = await make_mix("jangan geser gitar ke kiri", pan_mode="auto_balance")
                cnn_balanced = await make_mix("geser gitar ke kiri", pan_model_id="stereo_cnn", pan_mode="auto_balance")
                self.assertEqual(neutral["pans"], dict.fromkeys(STEM_NAMES, 0.))
                self.assertEqual(neutral["widths"], dict.fromkeys(STEM_NAMES, 1.))
                self.assertEqual(dsp["pan_model_id"], "dsp")
                self.assertLess(dsp["pans"]["other"], 0.)
                self.assertGreater(dsp["widths"]["drums"], 1.)
                self.assertEqual(cnn["pan_model_id"], "stereo_cnn")
                self.assertAlmostEqual(cnn["pans"]["other"], np.tanh(.5), places=4)
                self.assertAlmostEqual(cnn["widths"]["drums"], 1-np.tanh(.5), places=5)
                self.assertLess(balanced["widths"]["drums"], 1.)
                self.assertNotEqual(cnn_balanced["pans"], cnn["pans"])
                library = (await client.get("/api/library")).json()
                by_id = {item["id"]: item for item in library}
                self.assertEqual(by_id[cnn["saved_history_id"]]["pan_model_id"], "stereo_cnn")
                self.assertEqual(by_id[cnn["saved_history_id"]]["pans"], cnn["pans"])
                self.assertEqual(by_id[cnn["saved_history_id"]]["widths"], cnn["widths"])
                self.assertEqual(by_id[balanced["saved_history_id"]]["pan_mode"], "auto_balance")

                # Manual panning rerender works even when initial mix had enable_pan=False
                bypass_mix = await make_mix("vokal lebih maju", enable_pan="false")
                self.assertFalse(bypass_mix["enable_pan"])
                manual_pan_rr = await client.post(f"/api/mix/{bypass_mix['mix_id']}/rerender", json={
                    "gains_db": bypass_mix["gains_db"],
                    "enable_limiter": False,
                    "pans": {"vocals": 0.0, "drums": -0.3, "bass": 0.0, "other": 0.4},
                    "widths": {"vocals": 1.0, "drums": 1.1, "bass": 0.8, "other": 1.3},
                })
                self.assertEqual(manual_pan_rr.status_code, 200, manual_pan_rr.text)
                self.assertTrue(manual_pan_rr.json()["enable_pan"])
                self.assertAlmostEqual(manual_pan_rr.json()["pans"]["other"], 0.4, places=3)
                self.assertAlmostEqual(manual_pan_rr.json()["widths"]["bass"], 0.8, places=3)

                before = (await client.get(dsp["mixed_audio_url"])).content
                rr = await client.post(f"/api/mix/{dsp['mix_id']}/rerender", json={
                    "gains_db": dsp["gains_db"], "enable_limiter": False,
                })
                self.assertEqual(rr.status_code, 200, rr.text)
                self.assertEqual(rr.json()["pans"], dsp["pans"])
                self.assertEqual(rr.json()["widths"], dsp["widths"])
                self.assertEqual((await client.get(rr.json()["mixed_audio_url"])).content, before)

                reset_pan = await client.post(f"/api/mix/{dsp['mix_id']}/rerender", json={
                    "gains_db": dsp["gains_db"], "enable_limiter": False,
                    "pans": dict.fromkeys(STEM_NAMES, 0.),
                    "widths": dict.fromkeys(STEM_NAMES, 1.),
                })
                self.assertEqual(reset_pan.status_code, 200, reset_pan.text)
                self.assertNotEqual((await client.get(reset_pan.json()["mixed_audio_url"])).content, before)


class ContrastTests(unittest.TestCase):
    def test_batch_invariance_and_eligibility(self):
        from torch.utils.data import DataLoader
        from wadidaw.training.pan import contrast_checks
        from wadidaw.dsp_pan import compute_pan_target_torch, compute_spatial_state_torch

        class Oracle(torch.nn.Module):
            reference = torch.zeros(4, 2)
            def forward(self, wave, prompts, mask, gamma=.35):
                intent = torch.zeros(len(wave), 4, 2)
                for i, prompt in enumerate(prompts):
                    intent[i, 3, 0] = .25 if "kanan" in prompt else -.25 if "kiri" in prompt else 0.
                return {"controls": compute_pan_target_torch(intent, compute_spatial_state_torch(wave),
                                                              self.reference, mask, gamma)}
        rows = []
        for i in range(6):
            rows.append(dict(wave=torch.ones(4,2,512)*float(i != 0), p0=torch.zeros(4), w0=torch.ones(4),
                             flip=torch.zeros(4, dtype=torch.bool), intent=torch.zeros(4, 2),
                             mask=torch.tensor([True, i != 2, True, i != 1])))
        single = contrast_checks(Oracle(), DataLoader(rows, batch_size=1), torch.device("cpu"))
        many = contrast_checks(Oracle(), DataLoader(rows, batch_size=4), torch.device("cpu"))
        self.assertEqual(single, many)
        self.assertEqual(single["drum_pairs"], 4)
        self.assertEqual(single["guitar_pairs"], 5)
        self.assertEqual(single["drum_auto_reversal_success"], 1.)


class RecoveryTests(unittest.TestCase):
    def test_committed_epoch_wins_over_interrupted_best_write(self):
        from scripts.train_pan_model import backup_run, recover_best, snapshot_path
        with tempfile.TemporaryDirectory() as tmp:
            local, drive = Path(tmp) / "run", Path(tmp) / "drive"
            (local / "hf_assets").mkdir(parents=True)
            good = snapshot_path(local, 1)
            good.parent.mkdir(parents=True)
            torch.save({"weight": 1}, good)
            torch.save({"best_epoch": 1}, local / "last.pt")
            torch.save({"weight": 2}, snapshot_path(local, 2))
            torch.save({"weight": 2}, local / "best.pt")
            backup_run(local, drive)
            for folder in (drive, local):
                path = recover_best(folder)
                self.assertEqual(torch.load(path, weights_only=True)["weight"], 1)
