"""Local HTDemucs inference and temporary, reusable separation jobs."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from typing import BinaryIO, Iterator, Literal

import numpy as np
import soundfile as sf
import torch

from wadidaw.app.inference import _resample_stereo_array
from wadidaw.data.prompts import STEM_NAMES

LOGGER = logging.getLogger(__name__)
SeparationStatus = Literal["queued", "processing", "ready", "failed"]
MAX_SONG_BYTES = 120 * 1024 * 1024
MAX_SONG_SECONDS = 600
MAX_PENDING_JOBS = 2
MAX_RETAINED_JOBS = 6


class SongSeparator:
    def __init__(self, model_dir: Path, device: str) -> None:
        self.model_dir = model_dir
        self.device = device
        self._model: torch.nn.Module | None = None
        self._inference: dict = {}

    @property
    def available(self) -> bool:
        return (
            (self.model_dir / "best.pt").is_file()
            and (self.model_dir / "inference.json").is_file()
            and find_spec("demucs") is not None
        )

    def _load(self) -> None:
        from demucs.htdemucs import HTDemucs

        config = json.loads((self.model_dir / "inference.json").read_text(encoding="utf-8"))
        architecture = config["architecture"]
        kwargs = dict(architecture["kwargs"])
        kwargs["segment"] = Fraction(str(kwargs["segment"]))
        model = HTDemucs(*architecture["args"], **kwargs)
        if (
            list(model.sources) != config["sources"]
            or sorted(model.sources) != sorted(STEM_NAMES)
            or model.audio_channels != 2
            or model.samplerate != 44_100
            or int(model.segment * model.samplerate) != config["segment_frames"]
        ):
            raise ValueError("Konfigurasi checkpoint pemisahan tidak cocok.")
        checkpoint = torch.load(self.model_dir / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state"], strict=True)
        self._inference = config["inference"]
        self._model = model.requires_grad_(False).eval()

    @torch.inference_mode()
    def separate(self, source: Path, directory: Path) -> None:
        from demucs.apply import apply_model

        if self._model is None:
            self._load()
        model = self._model
        assert model is not None

        audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        if not np.isfinite(audio).all():
            raise InvalidSong("Lagu mengandung sampel audio yang tidak valid.")
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        audio = _resample_stereo_array(audio, sample_rate, model.samplerate)
        mix = torch.from_numpy(audio.T.copy())
        mono = mix.mean(dim=0)
        mean = mono.mean()
        scale = mono.std(unbiased=mono.numel() > 1).clamp_min(1e-5)
        prediction = apply_model(
            model, ((mix - mean) / scale).unsqueeze(0), device=self.device, **self._inference,
        )[0].cpu()
        prediction.mul_(scale).add_(mean)
        if prediction.shape != (4, *mix.shape) or not torch.isfinite(prediction).all():
            raise RuntimeError("HTDemucs returned invalid audio.")

        sf.write(directory / "original.wav", audio, model.samplerate, subtype="FLOAT")
        for name, stem in zip(model.sources, prediction):
            sf.write(directory / f"{name}.wav", stem.T.numpy(), model.samplerate, subtype="FLOAT")


class InvalidSong(ValueError):
    pass


class SeparationBusy(RuntimeError):
    pass


class SeparationPending(RuntimeError):
    pass


@dataclass
class SeparationJob:
    separation_id: str
    directory: Path
    duration_sec: float
    last_used: float
    status: SeparationStatus = "queued"
    error: str | None = None
    readers: int = 0
    stem_sizes_bytes: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "separation_id": self.separation_id,
            "status": self.status,
            "duration_sec": self.duration_sec,
            "error": self.error,
            "stem_sizes_bytes": self.stem_sizes_bytes,
        }


class SeparationStore:
    """One local worker with bounded temporary storage for songs and their stems."""

    def __init__(self, separator: SongSeparator, ttl_seconds: float = 1800) -> None:
        self.separator = separator
        self.ttl_seconds = ttl_seconds
        self._jobs: dict[str, SeparationJob] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="htdemucs")
        self._root: tempfile.TemporaryDirectory | None = None

    @property
    def available(self) -> bool:
        return self.separator.available

    @staticmethod
    def _song_duration(upload: BinaryIO) -> float:
        try:
            with sf.SoundFile(upload) as audio:
                if audio.format not in {"WAV", "WAVEX", "RF64", "FLAC"}:
                    raise InvalidSong("Gunakan lagu dalam format WAV atau FLAC.")
                if audio.channels not in (1, 2) or not 8_000 <= audio.samplerate <= 192_000:
                    raise InvalidSong("Gunakan audio mono atau stereo dengan sample rate 8–192 kHz.")
                duration = audio.frames / audio.samplerate
        except sf.LibsndfileError as exc:
            raise InvalidSong("Lagu tidak bisa dibaca. Pilih berkas WAV atau FLAC yang valid.") from exc
        if duration <= 0 or duration > MAX_SONG_SECONDS:
            raise InvalidSong("Durasi lagu harus lebih dari 0 detik dan maksimal 10 menit.")
        return duration

    def _evict_locked(self, *, reserve_slot: bool = False) -> None:
        now = time.monotonic()
        finished = sorted(
            (job for job in self._jobs.values() if job.status in {"ready", "failed"} and not job.readers),
            key=lambda job: job.last_used,
        )
        for job in finished:
            needs_space = reserve_slot and len(self._jobs) >= MAX_RETAINED_JOBS
            if now - job.last_used <= self.ttl_seconds and not needs_space:
                break
            self._jobs.pop(job.separation_id)
            shutil.rmtree(job.directory, ignore_errors=True)

    def start(self, upload: BinaryIO) -> dict:
        upload.seek(0, 2)
        if upload.tell() > MAX_SONG_BYTES:
            raise InvalidSong("Ukuran lagu melebihi batas 120 MB.")
        upload.seek(0)
        duration = self._song_duration(upload)
        upload.seek(0)

        with self._lock:
            pending = sum(job.status in {"queued", "processing"} for job in self._jobs.values())
            if pending >= MAX_PENDING_JOBS:
                raise SeparationBusy("Antrean pemisahan penuh. Coba kembali sebentar lagi.")
            self._evict_locked(reserve_slot=True)
            if len(self._jobs) >= MAX_RETAINED_JOBS:
                raise SeparationBusy("Antrean pemisahan penuh. Coba kembali sebentar lagi.")
            if self._root is None:
                self._root = tempfile.TemporaryDirectory(prefix="wadidaw_separations_")
            separation_id = uuid.uuid4().hex
            directory = Path(self._root.name) / separation_id
            directory.mkdir()
            job = SeparationJob(separation_id, directory, duration, time.monotonic())
            self._jobs[separation_id] = job
            response = job.summary()

        try:
            with (directory / "source").open("wb") as dest:
                shutil.copyfileobj(upload, dest)
            self._executor.submit(self._run, job)
        except Exception:
            with self._lock:
                self._jobs.pop(separation_id, None)
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return response

    def _run(self, job: SeparationJob) -> None:
        with self._lock:
            job.status = "processing"
        source = job.directory / "source"
        error = None
        stem_sizes = {}
        try:
            self.separator.separate(source, job.directory)
            stem_sizes = {name: (job.directory / f"{name}.wav").stat().st_size for name in STEM_NAMES}
        except InvalidSong as exc:
            error = str(exc)
        except Exception:
            LOGGER.exception("Separation failed for %s", job.separation_id)
            error = "Pemisahan stem gagal. Coba lagi."
        finally:
            source.unlink(missing_ok=True)
            if error:
                shutil.rmtree(job.directory, ignore_errors=True)
            with self._lock:
                job.last_used = time.monotonic()
                job.error = error
                job.stem_sizes_bytes = stem_sizes
                job.status = "failed" if error else "ready"

    def _get_locked(self, separation_id: str) -> SeparationJob:
        self._evict_locked()
        job = self._jobs[separation_id]
        job.last_used = time.monotonic()
        return job

    def status(self, separation_id: str) -> dict:
        with self._lock:
            return self._get_locked(separation_id).summary()

    @contextmanager
    def borrow(self, separation_id: str) -> Iterator[Path]:
        with self._lock:
            job = self._get_locked(separation_id)
            if job.status != "ready":
                raise SeparationPending(job.error or "Tunggu sampai pemisahan stem selesai.")
            job.readers += 1
        try:
            yield job.directory
        finally:
            with self._lock:
                job.readers -= 1
                job.last_used = time.monotonic()

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self._root is not None:
            self._root.cleanup()
