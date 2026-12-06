"""Regression coverage for reusable separation jobs and sample-aligned A/B preview."""

import io
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from wadidaw.api.db import AppDatabase
from wadidaw.api.main import create_app
from wadidaw.api.service import ModelRegistry
from wadidaw.app.separation import SeparationStore
from wadidaw.data.prompts import STEM_NAMES


class StubSeparator:
    available = True

    def __init__(self):
        self.started = threading.Event()
        self.proceed = threading.Event()
        self.calls = 0

    def separate(self, source, directory):
        self.calls += 1
        self.started.set()
        if not self.proceed.wait(timeout=10):
            raise TimeoutError()
        audio, rate = sf.read(source, dtype="float32", always_2d=True)
        sf.write(directory / "original.wav", audio, rate, subtype="FLOAT")
        for index, name in enumerate(STEM_NAMES, start=1):
            sf.write(directory / f"{name}.wav", audio * index / 10, rate, subtype="FLOAT")


class SongSeparationTests(unittest.TestCase):
    def test_separation_reuse_and_aligned_original_preview(self):
        rate = 44_100
        timeline = np.arange(rate * 12) / rate
        original = np.column_stack((0.1 * np.sin(2 * np.pi * 220.25 * timeline), timeline / 24))
        upload = io.BytesIO()
        sf.write(upload, original, rate, format="WAV", subtype="FLOAT")
        separator = StubSeparator()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            app = create_app(
                registry=ModelRegistry(root / "models", root / "experiments", root / "legacy"),
                database=AppDatabase(root / "library.db"),
                auth_secret=b"test-secret-for-separation",
                musdb_root=root / "musdb",
                separation_store=SeparationStore(separator),
            )
            with TestClient(app) as client:
                self.assertTrue(client.get("/api/health").json()["separation_available"])
                invalid = client.post("/api/separations", files={"song": ("fake.wav", b"not audio")})
                self.assertEqual(invalid.status_code, 400)
                response = client.post("/api/separations", files={"song": ("mixture.wav", upload.getvalue())})
                self.assertEqual(response.status_code, 202, response.text)
                self.assertEqual(response.json()["stem_sizes_bytes"], {})
                separation_id = response.json()["separation_id"]
                download_prefix = f"/api/separations/{separation_id}/stems"
                data = {
                    "prompt": "vokal lebih maju",
                    "separation_id": separation_id,
                    "analysis_mode": "manual",
                    "analysis_start_sec": "3",
                    "max_render_duration_sec": "2",
                }
                try:
                    self.assertTrue(separator.started.wait(timeout=5))
                    self.assertEqual(client.post("/api/mix", data=data).status_code, 409)
                    self.assertEqual(client.get(f"{download_prefix}/vocals").status_code, 409)
                finally:
                    separator.proceed.set()

                for _ in range(100):
                    status = client.get(f"/api/separations/{separation_id}").json()
                    if status["status"] == "ready":
                        break
                    time.sleep(0.02)
                self.assertEqual(status["status"], "ready")
                self.assertEqual(set(status["stem_sizes_bytes"]), set(STEM_NAMES))
                for index, stem in enumerate(STEM_NAMES, start=1):
                    download = client.get(f"{download_prefix}/{stem}")
                    self.assertEqual(download.status_code, 200)
                    self.assertEqual(download.headers["content-disposition"], f'attachment; filename="{stem}.wav"')
                    self.assertEqual(status["stem_sizes_bytes"][stem], len(download.content))
                    decoded, download_rate = sf.read(io.BytesIO(download.content))
                    self.assertEqual(download_rate, rate)
                    np.testing.assert_allclose(decoded, original * index / 10, atol=1e-7)
                self.assertEqual(client.get(f"{download_prefix}/original").status_code, 422)
                self.assertEqual(client.get("/api/separations/expired/stems/vocals").status_code, 410)

                response = client.post("/api/mix", data=data)
                self.assertEqual(response.status_code, 200, response.text)
                mix = response.json()
                audio_a, rate_a = sf.read(io.BytesIO(client.get(mix["original_audio_url"]).content))
                audio_b, rate_b = sf.read(io.BytesIO(client.get(mix["mixed_audio_url"]).content))
                self.assertEqual((rate_a, rate_b), (rate, rate))
                self.assertEqual(audio_a.shape, audio_b.shape)
                np.testing.assert_allclose(audio_a, original[3 * rate : 5 * rate], atol=1 / 32768)
                self.assertFalse(np.allclose(audio_a, audio_b))

                replacement = io.BytesIO()
                replacement_rate = 48_000
                sf.write(replacement, np.zeros(12 * replacement_rate), replacement_rate, format="WAV")
                updated = client.post("/api/mix", data=data, files={"vocals": ("new-vocals.wav", replacement.getvalue())})
                self.assertEqual(updated.status_code, 200, updated.text)
                updated_mix = updated.json()
                self.assertEqual(updated_mix["sample_rate"], rate)
                updated_a, _ = sf.read(io.BytesIO(client.get(updated_mix["original_audio_url"]).content))
                updated_b, _ = sf.read(io.BytesIO(client.get(updated_mix["mixed_audio_url"]).content))
                np.testing.assert_array_equal(updated_a, audio_a)
                self.assertFalse(np.allclose(updated_b, audio_b))

                self.assertEqual(client.post("/api/mix", data={**data, "prompt": "bass lebih maju"}).status_code, 200)
                self.assertEqual(separator.calls, 1)
                self.assertEqual(client.post("/api/mix", data={**data, "separation_id": "expired"}).status_code, 410)
                self.assertEqual(client.post("/api/mix", data={**data, "demo_song": "demo"}).status_code, 400)

    def test_separation_validation_queue_limits_and_unavailable(self):
        class UnavailableSeparator:
            available = False

        rate = 16_000
        good_wav = io.BytesIO()
        sf.write(good_wav, np.zeros((rate, 2), dtype=np.float32), rate, format="WAV")

        bad_channels_wav = io.BytesIO()
        sf.write(bad_channels_wav, np.zeros((rate, 3), dtype=np.float32), rate, format="WAV")

        ogg_buf = io.BytesIO()
        sf.write(ogg_buf, np.zeros((rate, 2), dtype=np.float32), rate, format="OGG")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            unavail_app = create_app(
                registry=ModelRegistry(root / "m1", root / "e1", root / "l1"),
                database=AppDatabase(root / "u.db"),
                auth_secret=b"test-secret-unavail",
                musdb_root=root / "musdb",
                separation_store=SeparationStore(UnavailableSeparator()),
            )
            with TestClient(unavail_app) as client:
                self.assertFalse(client.get("/api/health").json()["separation_available"])
                resp = client.post("/api/separations", files={"song": ("mix.wav", good_wav.getvalue())})
                self.assertEqual(resp.status_code, 503)

            separator = StubSeparator()
            app = create_app(
                registry=ModelRegistry(root / "m2", root / "e2", root / "l2"),
                database=AppDatabase(root / "q.db"),
                auth_secret=b"test-secret-queue",
                musdb_root=root / "musdb",
                separation_store=SeparationStore(separator),
            )
            with TestClient(app) as client:
                self.assertEqual(
                    client.post("/api/separations", files={"song": ("bad.ogg", ogg_buf.getvalue())}).status_code,
                    400,
                )
                self.assertEqual(
                    client.post("/api/separations", files={"song": ("tri.wav", bad_channels_wav.getvalue())}).status_code,
                    400,
                )
                self.assertEqual(client.get("/api/separations/nonexistent").status_code, 410)

                try:
                    j1 = client.post("/api/separations", files={"song": ("a.wav", good_wav.getvalue())})
                    self.assertEqual(j1.status_code, 202)
                    self.assertTrue(separator.started.wait(timeout=5))
                    j2 = client.post("/api/separations", files={"song": ("b.wav", good_wav.getvalue())})
                    self.assertEqual(j2.status_code, 202)
                    # Third concurrent job exceeds MAX_PENDING_JOBS (2) -> 429 Too Many Requests
                    j3 = client.post("/api/separations", files={"song": ("c.wav", good_wav.getvalue())})
                    self.assertEqual(j3.status_code, 429)
                finally:
                    separator.proceed.set()
