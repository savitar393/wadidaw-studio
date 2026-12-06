"""Model registry, demo track discovery, and temporary audio session store for FastAPI."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from wadidaw.app.inference import (
    CHECKPOINT_DIR,
    PRODUCTION_CHECKPOINT_DIR,
    load_trained_model,
    rerender_stems_with_gains,
)
from wadidaw.data.musdb import MUSDB_ROOT, ROOT
from wadidaw.data.prompts import STEM_NAMES


EXAMPLE_PROMPTS: tuple[str, ...] = (
    "vokal paling menonjol, bass agak mundur, drum seimbang",
    "buat drum lebih maju, bass sedikit lebih maju, instrumen pengiring lebih mundur",
    "suara penyanyi lebih maju dan hangat, ketukan drum cukup mundur, bass tetap seimbang",
    "instrumen pengiring paling menonjol di depan, vokal agak mundur, drum dan bass seimbang",
    "jaga seluruh elemen vokal, drum, bass, dan instrumen pengiring agar seimbang natural",
    "tonjolkan bass paling dominan, drum sedikit lebih terasa, instrumen pengiring lebih pelan",
    "buat vokal dan drum sama-sama maju bertenaga, bass sedikit turun, pengiring tetap rapi",
    "vokal dan gitar lebih maju, drum dan bass agak mundur",
    "tambahkan sedikit treble pada vokal, potong sedikit frekuensi rendah pada gitar",
    "geser gitar sedikit ke kiri, posisikan drum sedikit ke kanan",
    "buat stereo gitar lebih lebar, jadikan bass mono",
    "bass sedikit lebih mundur, potong sedikit treble drum, lebarkan stereo gitar sedikit",
)

PROMPT_RECIPES: tuple[dict[str, str], ...] = (
    {
        "id": "vocal-lead",
        "title": "Vocal Spotlight",
        "category": "Vokal",
        "prompt": "vokal paling menonjol, bass agak mundur, drum seimbang",
    },
    {
        "id": "punchy-groove",
        "title": "Punchy Drum & Bass",
        "category": "Ritme",
        "prompt": "buat drum lebih maju, bass sedikit lebih maju, instrumen pengiring lebih mundur",
    },
    {
        "id": "warm-intimate",
        "title": "Intimate Ballad",
        "category": "Akustik",
        "prompt": "suara penyanyi lebih maju dan hangat, ketukan drum cukup mundur, bass tetap seimbang",
    },
    {
        "id": "instrumental-focus",
        "title": "Instrumental Showcase",
        "category": "Instrumen",
        "prompt": "instrumen pengiring paling menonjol di depan, vokal agak mundur, drum dan bass seimbang",
    },
    {
        "id": "natural-ref",
        "title": "Natural Reference",
        "category": "Seimbang",
        "prompt": "jaga seluruh elemen vokal, drum, bass, dan instrumen pengiring agar seimbang natural",
    },
    {
        "id": "deep-bass",
        "title": "Deep Low-End Focus",
        "category": "Bass",
        "prompt": "tonjolkan bass paling dominan, drum sedikit lebih terasa, instrumen pengiring lebih pelan",
    },
)


@dataclass(frozen=True)
class DiscoveredModel:
    id: str
    label: str
    kind: str
    encoder: str | None
    path: Path | None
    priority: int = 50


def _is_eq_checkpoint_path(path: Path) -> bool:
    """Return True if a checkpoint path belongs to Stage 2 3-Band EQ rather than Gain Staging."""
    lower_name = path.stem.lower()
    if "_eq_" in lower_name or lower_name.endswith("_eq") or lower_name.endswith("_eq_best"):
        return True
    parent_parts = {part.lower() for part in path.parts[:-1]}
    return "eq" in parent_parts or "eq_v2" in parent_parts


def _is_resume_checkpoint_path(path: Path) -> bool:
    return path.stem.lower().endswith("_resume")


_GAIN_ENCODER_META: dict[str, tuple[str, int]] = {
    "ast": ("AST", 1),
    "cnn_scratch": ("CNN Scratch", 2),
    "beats": ("BEATs", 3),
    "mert": ("MERT", 4),
}


def _detect_gain_encoder(path: Path) -> str | None:
    candidates = [path.stem.lower()]
    if path.parent.name:
        candidates.append(path.parent.name.lower())
    for text in candidates:
        tokens = set(re.split(r"[^a-z0-9]+", text))
        if "cnn_scratch" in text or "scratch" in tokens:
            return "cnn_scratch"
        if "beats" in tokens:
            return "beats"
        if "mert" in tokens:
            return "mert"
        if "ast" in tokens:
            return "ast"
    return None


def _infer_model_descriptor(path: Path, source_group: str) -> DiscoveredModel:
    stem = path.stem
    lower = stem.lower()
    encoder = _detect_gain_encoder(path)

    is_probe = source_group in ("production", "experiments_full") or "prod" in lower or "bimodal_final" in lower
    kind = "encoder_probe" if is_probe else "legacy_fusion"
    enc_meta = _GAIN_ENCODER_META.get(encoder) if encoder else None
    enc_display = enc_meta[0] if enc_meta else (encoder.upper() if encoder else "Model")

    if source_group == "production" and enc_meta is not None:
        canonical_stems = {f"{encoder}_indobert_prod_best", "best"}
        if lower in canonical_stems:
            priority = enc_meta[1]
            label = f"{enc_display} + IndoBERT"
        else:
            priority = 5 + enc_meta[1]
            label = f"{enc_display} + IndoBERT ({stem})"
    elif stem.startswith("bimodal_final_"):
        priority = 10 + (enc_meta[1] if enc_meta else 5)
        label = f"{enc_display} + IndoBERT ({stem.replace('bimodal_final_', '')})"
    elif source_group == "production":
        priority = 15
        label = f"{enc_display} + IndoBERT ({stem})"
    elif source_group == "experiments_full":
        priority = 20
        label = f"{enc_display} Experiment ({stem})"
    else:
        priority = 30
        label = f"Legacy {stem.replace('_best', '').upper()}"

    id_suffix = f"{encoder}_{stem}" if (lower == "best" and encoder) else stem
    model_id = f"{source_group}:{id_suffix}"
    return DiscoveredModel(
        id=model_id,
        label=label,
        kind=kind,
        encoder=encoder,
        path=path.resolve(),
        priority=priority,
    )


def _infer_eq_model_descriptor(path: Path, source_group: str) -> DiscoveredModel:
    stem = path.stem
    lower = stem.lower()
    if "spectral_cnn" in lower:
        encoder = "spectral_cnn"
        enc_label = "Spectral-CNN + IndoBERT"
        priority = 1
    elif "clap" in lower:
        encoder = "clap_htsat"
        enc_label = "CLAP HTSAT + IndoBERT"
        priority = 2
    elif "ast" in lower:
        encoder = "ast"
        enc_label = "AST + IndoBERT (EQ)"
        priority = 3
    else:
        encoder = None
        enc_label = f"EQ Model ({stem})"
        priority = 10

    if source_group != "production_eq":
        priority += 10
        enc_label = f"{enc_label} ({stem})"

    return DiscoveredModel(
        id=f"{source_group}:{stem}",
        label=enc_label,
        kind="eq_probe",
        encoder=encoder,
        path=path.resolve(),
        priority=priority,
    )


class ModelRegistry:
    """Discovers available Gain Staging and 3-Band EQ checkpoints across production and experiment dirs."""

    def __init__(
        self,
        production_dir: Path = PRODUCTION_CHECKPOINT_DIR,
        experiments_dir: Path = ROOT / "outputs" / "experiments_full",
        legacy_dir: Path = CHECKPOINT_DIR,
    ) -> None:
        self.production_dir = Path(production_dir)
        self.experiments_dir = Path(experiments_dir)
        self.legacy_dir = Path(legacy_dir)

    def list_models(self) -> list[DiscoveredModel]:
        found: list[DiscoveredModel] = []
        seen_paths: set[Path] = set()

        def _collect(glob_iter: list[Path], group: str) -> None:
            for p in sorted(glob_iter):
                if not p.is_file() or _is_resume_checkpoint_path(p) or _is_eq_checkpoint_path(p):
                    continue
                rp = p.resolve()
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                found.append(_infer_model_descriptor(rp, group))

        if self.production_dir.is_dir():
            gain_dir = self.production_dir / "gain"
            if gain_dir.is_dir():
                _collect(list(gain_dir.rglob("*.pt")), "production")
            _collect(list(self.production_dir.glob("*.pt")), "production")
        if self.experiments_dir.is_dir():
            _collect(list(self.experiments_dir.rglob("*.pt")), "experiments_full")
        if self.legacy_dir.is_dir():
            _collect(list(self.legacy_dir.glob("*_best.pt")), "legacy")

        found.sort(key=lambda m: (m.priority, m.id))
        found.append(
            DiscoveredModel(
                id="dsp_fallback",
                label="DSP Rule Parser",
                kind="dsp_fallback",
                encoder=None,
                path=None,
                priority=999,
            )
        )
        return found

    def list_eq_models(self) -> list[DiscoveredModel]:
        """Discover Stage 2 3-Band EQ checkpoints under `outputs/production/eq/`."""
        found: list[DiscoveredModel] = []
        seen_paths: set[Path] = set()

        def _collect_eq(glob_iter: list[Path], group: str) -> None:
            for p in sorted(glob_iter):
                if not p.is_file() or _is_resume_checkpoint_path(p):
                    continue
                rp = p.resolve()
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                found.append(_infer_eq_model_descriptor(rp, group))

        eq_prod_dir = self.production_dir / "eq"
        if eq_prod_dir.is_dir():
            _collect_eq(list(eq_prod_dir.rglob("*.pt")), "production_eq")

        found.sort(key=lambda m: (m.priority, m.id))
        found.append(
            DiscoveredModel(
                id="eq_rule_fallback",
                label="DSP EQ Rule Parser",
                kind="eq_rule_fallback",
                encoder=None,
                path=None,
                priority=999,
            )
        )
        return found

    def get_default(self) -> DiscoveredModel:
        return self.list_models()[0]

    def list_pan_models(self) -> list[DiscoveredModel]:
        dsp_model = DiscoveredModel("dsp", "DSP", "pan_rule", None, None)
        directory = self.production_dir / "pan"
        try:
            selected = json.loads((directory / "selection.json").read_text())
        except (OSError, ValueError):
            return [dsp_model]
        if not isinstance(selected, dict):
            return [dsp_model]
        seed = selected.get("seed")
        if selected.get("encoder") != "stereo_cnn" or type(seed) is not int:
            return [dsp_model]
        run = directory / "stereo_cnn" / f"seed_{seed}"
        checkpoint = run / "best.pt"
        assets = run / "hf_assets" / "indobert"
        if checkpoint.is_file() and all((assets / name).is_file() for name in ("config.json", "tokenizer.json")):
            cnn_model = DiscoveredModel("stereo_cnn", "Stereo CNN", "pan_probe", "stereo_cnn", checkpoint)
            if selected.get("default") == "stereo_cnn":
                return [cnn_model, dsp_model]
            return [dsp_model, cnn_model]
        return [dsp_model]

    def resolve_pan(self, model_id: str) -> DiscoveredModel:
        for model in self.list_pan_models():
            if model.id == model_id:
                return model
        raise KeyError(f"Metode panning tidak tersedia: '{model_id}'")

    def get_default_eq(self) -> DiscoveredModel:
        return self.list_eq_models()[0]

    def resolve(self, model_id: str | None) -> DiscoveredModel:
        models = self.list_models()
        if not model_id or model_id == "auto":
            return models[0]
        for m in models:
            if m.id == model_id:
                return m
        raise KeyError(f"Model checkpoint tidak ditemukan: '{model_id}'")

    def resolve_eq(self, model_id: str | None) -> DiscoveredModel:
        models = self.list_eq_models()
        if not model_id or model_id == "auto":
            return models[0]
        for m in models:
            if m.id == model_id:
                return m
        raise KeyError(f"Model EQ checkpoint tidak ditemukan: '{model_id}'")

    def preload_default(self, device: str) -> DiscoveredModel:
        default = self.get_default()
        if default.path is not None and default.path.is_file():
            load_trained_model(default.path, device=device, use_cache=True)
        return default


def resolve_inference_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def list_demo_test_songs(musdb_root: Path = MUSDB_ROOT) -> list[Path]:
    test_dir = musdb_root / "test"
    if not test_dir.is_dir():
        return []
    valid: list[Path] = []
    for p in sorted(test_dir.iterdir()):
        if p.is_dir() and all((p / f"{stem}.wav").is_file() for stem in STEM_NAMES):
            valid.append(p)
    return valid


def list_demo_track_infos(musdb_root: Path = MUSDB_ROOT) -> list[dict[str, Any]]:
    """Return MUSDB18-HQ test track metadata including exact duration read from WAV headers."""
    tracks: list[dict[str, Any]] = []
    for song_dir in list_demo_test_songs(musdb_root):
        name = song_dir.name
        if " - " in name:
            artist, title = name.split(" - ", 1)
        else:
            artist, title = "MUSDB18-HQ", name
        try:
            info = sf.info(song_dir / "vocals.wav")
            duration_sec = round(float(info.frames) / float(max(info.samplerate, 1)), 2)
        except Exception:
            duration_sec = 0.0
        tracks.append(
            {
                "name": name,
                "artist": artist.strip(),
                "title": title.strip(),
                "duration_sec": duration_sec,
            }
        )
    return tracks


@dataclass
class MixSession:
    mix_id: str
    directory: Path
    sample_rate: int
    active_mask: dict[str, bool]
    ai_gains_db: dict[str, float]
    current_gains_db: dict[str, float] = field(default_factory=dict)
    enable_eq: bool = False
    ai_eq_db: dict[str, dict[str, float]] | None = None
    current_eq_db: dict[str, dict[str, float]] | None = None
    eq_model_used: str | None = None
    enable_pan: bool = False
    pan_model_id: str | None = None
    pan_mode: str = "prompt_only"
    current_pans: dict[str, float] | None = None
    current_widths: dict[str, float] | None = None
    prompt: str = ""
    model_used: str = ""
    track_title: str = ""
    owner_user_id: int | None = None
    guest_history: dict[str, Any] | None = field(default=None, repr=False)
    guest_save_token: str | None = field(default=None, repr=False)
    guest_favorite_claim: tuple[int, int] | None = None
    render_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    version: int = 1
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)


class MixSessionStore:
    """Thread-safe temporary file store for rendered WAV mixes and aligned stems."""

    def __init__(self, max_sessions: int = 12, ttl_seconds: float = 1800.0) -> None:
        self.root_dir = Path(tempfile.mkdtemp(prefix="wadidaw_api_sessions_"))
        self.max_sessions = int(max_sessions)
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._sessions: dict[str, MixSession] = {}

    def _evict_locked(self) -> None:
        now = time.time()
        expired = [
            mid for mid, sess in self._sessions.items()
            if (now - sess.last_accessed_at) > self.ttl_seconds
        ]
        for mid in expired:
            self._remove_locked(mid)

        while len(self._sessions) >= self.max_sessions:
            oldest_id = min(self._sessions, key=lambda k: self._sessions[k].last_accessed_at)
            self._remove_locked(oldest_id)

    def _remove_locked(self, mix_id: str) -> None:
        sess = self._sessions.pop(mix_id, None)
        if sess is not None and sess.directory.exists():
            shutil.rmtree(sess.directory, ignore_errors=True)

    def create_session(
        self,
        *,
        stems_stereo: dict[str, np.ndarray],
        mixed_audio: np.ndarray,
        original_audio: np.ndarray,
        sample_rate: int,
        active_mask: dict[str, bool],
        ai_gains_db: dict[str, float],
        enable_eq: bool = False,
        ai_eq_db: dict[str, dict[str, float]] | None = None,
        eq_model_used: str | None = None,
        enable_pan: bool = False,
        pan_model_id: str | None = None,
        pan_mode: str = "prompt_only",
        pans: dict[str, float] | None = None,
        widths: dict[str, float] | None = None,
        prompt: str = "",
        model_used: str = "",
        track_title: str = "",
        owner_user_id: int | None = None,
        guest_history: dict[str, Any] | None = None,
    ) -> MixSession:
        mix_id = uuid.uuid4().hex[:12]
        sess_dir = self.root_dir / mix_id
        sess_dir.mkdir(parents=True, exist_ok=True)

        sf.write(sess_dir / "mixed.wav", mixed_audio, sample_rate, format="WAV", subtype="PCM_16")
        sf.write(sess_dir / "original.wav", original_audio, sample_rate, format="WAV", subtype="PCM_16")
        np.savez(sess_dir / "stems.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in stems_stereo.items()})

        eq_copy = (
            {k: dict(v) for k, v in ai_eq_db.items()} if ai_eq_db is not None else None
        )
        session = MixSession(
            mix_id=mix_id,
            directory=sess_dir,
            sample_rate=int(sample_rate),
            active_mask=dict(active_mask),
            ai_gains_db=dict(ai_gains_db),
            current_gains_db=dict(ai_gains_db),
            enable_eq=bool(enable_eq),
            ai_eq_db=eq_copy,
            current_eq_db={k: dict(v) for k, v in eq_copy.items()} if eq_copy is not None else None,
            eq_model_used=eq_model_used,
            enable_pan=bool(enable_pan),
            pan_model_id=pan_model_id,
            pan_mode=pan_mode,
            current_pans=dict(pans) if pans is not None else None,
            current_widths=dict(widths) if widths is not None else None,
            prompt=prompt,
            model_used=model_used,
            track_title=track_title,
            owner_user_id=owner_user_id,
            guest_history=guest_history,
            guest_save_token=secrets.token_urlsafe(32) if guest_history is not None else None,
        )
        with self._lock:
            self._evict_locked()
            self._sessions[mix_id] = session
        return session

    def get_session(self, mix_id: str) -> MixSession:
        with self._lock:
            sess = self._sessions.get(mix_id)
            if sess is None:
                raise KeyError(f"Sesi mix '{mix_id}' tidak ditemukan atau sudah kedaluwarsa.")
            sess.last_accessed_at = time.time()
            return sess

    def get_audio_path(self, mix_id: str, variant: str = "mixed") -> Path:
        sess = self.get_session(mix_id)
        if variant not in ("mixed", "original"):
            raise ValueError(f"Varian audio tidak dikenal: '{variant}'")
        path = sess.directory / f"{variant}.wav"
        if not path.is_file():
            raise FileNotFoundError(f"Berkas audio tidak ditemukan: {path.name}")
        return path

    def rerender(
        self,
        mix_id: str,
        gains_db: dict[str, float],
        *,
        eq_db: dict[str, dict[str, float]] | None = None,
        enable_eq: bool | None = None,
        pans: dict[str, float] | None = None,
        widths: dict[str, float] | None = None,
        enable_pan: bool | None = None,
        enable_limiter: bool = True,
        target_peak_dbfs: float = -1.0,
    ) -> dict[str, Any]:
        sess = self.get_session(mix_id)
        npz_path = sess.directory / "stems.npz"
        with np.load(npz_path) as data:
            stems_stereo = {name: data[name] for name in STEM_NAMES}

        with sess.render_lock:
            effective_enable_eq = sess.enable_eq if enable_eq is None else bool(enable_eq)
            chosen_eq = eq_db if eq_db is not None else sess.current_eq_db

            if enable_pan is None:
                effective_enable_pan = (
                    sess.current_pans is not None or pans is not None or widths is not None
                )
            else:
                effective_enable_pan = bool(enable_pan)

            if effective_enable_pan:
                applied_pans = pans if pans is not None else (
                    sess.current_pans if sess.current_pans is not None else dict.fromkeys(STEM_NAMES, 0.0)
                )
                applied_widths = widths if widths is not None else (
                    sess.current_widths if sess.current_widths is not None else dict.fromkeys(STEM_NAMES, 1.0)
                )
            else:
                applied_pans = None
                applied_widths = None

            rendered = rerender_stems_with_gains(
                stems_stereo=stems_stereo,
                gains_db=gains_db,
                active_mask=sess.active_mask,
                eq_db=chosen_eq if effective_enable_eq else None,
                pans=applied_pans,
                widths=applied_widths,
                sample_rate=sess.sample_rate,
                enable_limiter=enable_limiter,
                target_peak_dbfs=target_peak_dbfs,
            )
            tmp_wav = sess.directory / "mixed.tmp.wav"
            sf.write(tmp_wav, rendered["mix"], sess.sample_rate, format="WAV", subtype="PCM_16")
            tmp_wav.replace(sess.directory / "mixed.wav")

            with self._lock:
                sess.current_gains_db = dict(rendered["gains_db"])
                sess.enable_eq = effective_enable_eq
                if eq_db is not None:
                    sess.current_eq_db = {k: dict(v) for k, v in rendered["eq_db"].items()}
                sess.enable_pan = effective_enable_pan
                if effective_enable_pan:
                    sess.current_pans = rendered["pans"]
                    sess.current_widths = rendered["widths"]
                elif enable_pan is False:
                    sess.current_pans = None
                    sess.current_widths = None
                sess.version += 1
                sess.last_accessed_at = time.time()
                new_version = sess.version

        return {
            "mix_id": mix_id,
            "gains_db": rendered["gains_db"],
            "enable_eq": effective_enable_eq,
            "eq_db": rendered["eq_db"],
            "enable_pan": effective_enable_pan,
            "pans": rendered["pans"],
            "widths": rendered["widths"],
            "enable_limiter": enable_limiter,
            "target_peak_dbfs": target_peak_dbfs,
            "metrics": rendered["metrics"],
            "version": new_version,
        }

    def close(self) -> None:
        with self._lock:
            self._sessions.clear()
        if self.root_dir.exists():
            shutil.rmtree(self.root_dir, ignore_errors=True)
