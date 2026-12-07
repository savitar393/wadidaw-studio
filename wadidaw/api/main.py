"""FastAPI application entrypoint for WadiDAW Studio (Studio, Explore, Library, Auth & RBAC)."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import time
import uuid
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from secrets import compare_digest
from typing import Any, Iterator, Optional
from urllib.parse import quote

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from wadidaw.api.auth import create_access_token, decode_access_token, load_or_create_secret
from wadidaw.api.db import AppDatabase
from wadidaw.api.schemas import (
    AdminOverviewResponse,
    AdminUserUpdateRequest,
    AudioSafetyMetrics,
    AuthResponse,
    ChangePasswordRequest,
    ConnectionKind,
    CreatorProfile,
    CreatorScope,
    DemoTrackInfo,
    FeedbackRequest,
    FeedbackResponse,
    FeedTab,
    GuestFavoriteRequest,
    HealthResponse,
    LoginRequest,
    MixFavoriteRequest,
    MixHistoryItem,
    MixResponse,
    ModelInfo,
    NotificationItem,
    PanMode,
    PresetsResponse,
    ProfileUpdateRequest,
    PromptRecipe,
    PublishMixRequest,
    RegisterRequest,
    RerenderRequest,
    RerenderResponse,
    SeparationResponse,
    SharedMixPost,
    StemKey,
    ToggleReactionRequest,
    UpdateSharedMixRequest,
    UserPostsKind,
    UserPublic,
)
from wadidaw.api.service import (
    EXAMPLE_PROMPTS,
    PROMPT_RECIPES,
    MixSessionStore,
    ModelRegistry,
    list_demo_test_songs,
    list_demo_track_infos,
    resolve_inference_device,
)
from wadidaw.app.inference import predict_and_render_mix
from wadidaw.app.separation import InvalidSong, SeparationBusy, SeparationPending, SeparationStore, SongSeparator
from wadidaw.data.musdb import MUSDB_ROOT, ROOT
from wadidaw.data.prompts import STEM_NAMES

MAX_UPLOAD_BYTES = 120 * 1024 * 1024  # 120 MB per stem
MAX_AVATAR_BYTES = 2 * 1024 * 1024  # 2 MB per avatar photo
MAX_SHARED_PREVIEW_SEC = 45.0  # Compact preview duration cap for social posts
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
VALID_ANALYSIS_MODES = ("auto_active", "full_sliding", "manual")


def _compute_waveform_peaks(audio: np.ndarray, bars: int = 48) -> list[float]:
    if audio.size == 0 or bars <= 0:
        return []
    mono_abs = np.max(np.abs(audio), axis=-1) if audio.ndim == 2 else np.abs(audio)
    length = len(mono_abs)
    step = max(1, length // bars)
    peaks: list[float] = []
    for i in range(bars):
        start = i * step
        end = min(length, start + step)
        if start >= length:
            peaks.append(0.0)
        else:
            peaks.append(float(np.max(mono_abs[start:end])))
    max_p = max(peaks) if peaks else 0.0
    if max_p > 1e-6:
        peaks = [round(p / max_p, 3) for p in peaks]
    return peaks


def _export_preview_pair_mp3(
    mixed_wav: Path,
    orig_wav: Path,
    dest_dir: Path,
    *,
    max_sec: float = MAX_SHARED_PREVIEW_SEC,
) -> tuple[str, str, float, int, list[float]]:
    """Encode sample-locked compressed MP3 previews (mixed + original) and waveform peaks."""
    mixed, sr = sf.read(mixed_wav, dtype="float32", always_2d=True)
    orig, orig_sr = sf.read(orig_wav, dtype="float32", always_2d=True)
    if orig_sr != sr:
        raise ValueError("Sample rate audio original dan hasil mix tidak cocok.")
    n_frames = min(len(mixed), len(orig))
    if n_frames <= 0:
        raise ValueError("Audio mix kosong dan tidak dapat dipublikasikan.")
    max_frames = int(round(max_sec * sr))
    truncated = n_frames > max_frames
    if truncated:
        n_frames = max_frames
    mixed = mixed[:n_frames].copy()
    orig = orig[:n_frames].copy()
    if truncated:
        fade_len = min(int(0.25 * sr), n_frames // 4)
        if fade_len > 1:
            fade = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, None]
            mixed[-fade_len:] *= fade
            orig[-fade_len:] *= fade

    peaks = _compute_waveform_peaks(mixed, bars=48)
    token = uuid.uuid4().hex[:14]
    mix_name = f"mix_{token}.mp3"
    orig_name = f"orig_{token}.mp3"
    sf.write(dest_dir / mix_name, mixed, sr, format="MP3")
    sf.write(dest_dir / orig_name, orig, sr, format="MP3")
    duration_sec = round(float(n_frames) / float(sr), 2)
    return mix_name, orig_name, duration_sec, int(sr), peaks


def _process_avatar_bytes(raw: bytes) -> bytes:
    """Validate, EXIF-orient, center-crop to 256x256, and encode avatar image as WebP."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not raw:
        raise ValueError("File gambar kosong.")
    if len(raw) > MAX_AVATAR_BYTES:
        raise ValueError("Ukuran foto avatar maksimal 2 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > 25_000_000:
                raise ValueError("Resolusi gambar tidak didukung.")
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            square = ImageOps.fit(oriented, (256, 256), method=Image.Resampling.LANCZOS)
            out = io.BytesIO()
            square.save(out, format="WEBP", quality=86, method=4)
            return out.getvalue()
    except UnidentifiedImageError as exc:
        raise ValueError("Format gambar tidak valid. Gunakan JPG, PNG, atau WebP.") from exc


def _resolve_cors_origins() -> list[str]:
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]
    extra = os.environ.get("WADIDAW_CORS_ORIGINS", "")
    for raw in extra.split(","):
        cleaned = raw.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins


def _resolve_max_concurrent_mix() -> int:
    raw = os.environ.get("WADIDAW_MAX_CONCURRENT_MIX", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


class _SelectiveGZipMiddleware:
    """Apply GZip to compressible JSON/text/JS/CSS responses while skipping binary audio/image streams."""

    def __init__(self, app: Any, minimum_size: int = 1024) -> None:
        self._raw_app = app
        self._gzip_app = GZipMiddleware(app, minimum_size=minimum_size)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "")
            if (
                path.endswith(
                    ("/audio", ".wav", ".mp3", ".flac", ".ogg", ".png", ".jpg", ".jpeg", ".webp", ".woff2")
                )
                or "/stems/" in path
                or (path.startswith("/api/users/") and path.endswith("/avatar"))
            ):
                await self._raw_app(scope, receive, send)
                return
        await self._gzip_app(scope, receive, send)


class _CachedStaticFiles(StaticFiles):
    """Serve hashed Vite `/assets/*` with immutable caching and HTML entrypoints with `no-cache`."""

    async def get_response(self, path: str, scope: Any) -> Any:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            norm = path.lstrip("/")
            content_type = response.headers.get("content-type", "").lower()
            if norm.startswith("assets/"):
                response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
            elif norm in ("", ".") or norm.endswith(".html") or content_type.startswith("text/html"):
                response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    *,
    registry: ModelRegistry | None = None,
    session_store: MixSessionStore | None = None,
    separation_store: SeparationStore | None = None,
    database: AppDatabase | None = None,
    auth_secret: bytes | None = None,
    musdb_root: Path = MUSDB_ROOT,
    preload_model: bool = False,
) -> FastAPI:
    """Construct the WadiDAW Studio FastAPI application."""
    model_registry = registry or ModelRegistry()
    sessions = session_store or MixSessionStore()
    db = database or AppDatabase()
    secret = auth_secret or load_or_create_secret()
    device = resolve_inference_device()
    separations = separation_store or SeparationStore(SongSeparator(ROOT / "outputs/production/split", device))
    mix_semaphore = asyncio.Semaphore(_resolve_max_concurrent_mix())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_model:
            try:
                model_registry.preload_default(device=device)
            except Exception as exc:  # pragma: no cover - non-fatal startup fallback
                print(f"[startup] Model preload skipped ({exc}); using lazy load / fallback.")
        try:
            yield
        finally:
            separations.close()
            sessions.close()

    app = FastAPI(
        title="WadiDAW Studio API",
        version="2.1.0",
        description="Text-Guided Automatic Gain Staging Multimodal API (AST / CNN Scratch / BEATs / MERT + IndoBERT) with RBAC",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1024)

    # --- Auth & RBAC Dependencies ---------------------------------------------

    def _extract_bearer(authorization: Optional[str]) -> str | None:
        if not authorization:
            return None
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return None

    def get_optional_user(
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any] | None:
        token = _extract_bearer(authorization)
        if not token:
            return None
        try:
            payload = decode_access_token(token, secret)
            user_id = int(payload["sub"])
        except Exception:
            return None
        user = db.get_user_by_id(user_id)
        if user is None or not user["is_active"]:
            return None
        return user

    def require_user(
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        token = _extract_bearer(authorization)
        if not token:
            raise HTTPException(status_code=401, detail="Autentikasi diperlukan. Silakan login terlebih dahulu.")
        try:
            payload = decode_access_token(token, secret)
            user_id = int(payload["sub"])
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=401, detail="Token autentikasi tidak valid.") from exc

        user = db.get_user_by_id(user_id)
        if user is None:
            raise HTTPException(status_code=401, detail="Akun pengguna tidak ditemukan.")
        if not user["is_active"]:
            raise HTTPException(status_code=403, detail="Akun Anda sedang dinonaktifkan.")
        return user

    def require_admin(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        if user["role"] != "admin":
            raise HTTPException(status_code=403, detail="Akses ditolak: fitur ini khusus Administrator.")
        return user

    # --- Public System & Catalog Endpoints ------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        models = model_registry.list_models()
        default = models[0]
        return HealthResponse(
            status="ok",
            device=device,
            active_model_id=default.id,
            active_model_label=default.label,
            active_model_kind=default.kind,
            available_models_count=len(models),
            musdb_demo_available=len(list_demo_test_songs(musdb_root)) > 0,
            separation_available=separations.available,
        )

    @app.get("/api/models", response_model=list[ModelInfo])
    def get_models() -> list[ModelInfo]:
        models = model_registry.list_models()
        return [
            ModelInfo(
                id=m.id,
                label=m.label,
                kind=m.kind,  # type: ignore[arg-type]
                encoder=m.encoder,
                is_default=(idx == 0),
            )
            for idx, m in enumerate(models)
        ]

    @app.get("/api/eq-models", response_model=list[ModelInfo])
    def get_eq_models() -> list[ModelInfo]:
        models = model_registry.list_eq_models()
        return [
            ModelInfo(
                id=m.id,
                label=m.label,
                kind=m.kind,  # type: ignore[arg-type]
                encoder=m.encoder,
                is_default=(idx == 0),
            )
            for idx, m in enumerate(models)
        ]

    @app.get("/api/pan-models", response_model=list[ModelInfo])
    def get_pan_models() -> list[ModelInfo]:
        return [
            ModelInfo(id=m.id, label=m.label, kind=m.kind, encoder=m.encoder, is_default=(idx == 0))
            for idx, m in enumerate(model_registry.list_pan_models())
        ]

    @app.get("/api/presets", response_model=PresetsResponse)
    def get_presets() -> PresetsResponse:
        tracks = list_demo_track_infos(musdb_root)
        return PresetsResponse(
            prompts=list(EXAMPLE_PROMPTS),
            prompt_recipes=[PromptRecipe(**r) for r in PROMPT_RECIPES],
            demo_songs=[t["name"] for t in tracks],
            demo_tracks=[DemoTrackInfo(**t) for t in tracks],
        )

    # --- Authentication Endpoints ---------------------------------------------

    @app.post("/api/auth/register", response_model=AuthResponse)
    def register(payload: RegisterRequest) -> AuthResponse:
        try:
            user = db.register_user(
                email=payload.email,
                display_name=payload.display_name,
                password=payload.password,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        token = create_access_token(
            user_id=user["id"],
            email=user["email"],
            role=user["role"],
            secret=secret,
        )
        return AuthResponse(access_token=token, user=UserPublic(**user))

    @app.post("/api/auth/login", response_model=AuthResponse)
    def login(payload: LoginRequest) -> AuthResponse:
        try:
            user = db.authenticate(email=payload.email, password=payload.password)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        token = create_access_token(
            user_id=user["id"],
            email=user["email"],
            role=user["role"],
            secret=secret,
        )
        return AuthResponse(access_token=token, user=UserPublic(**user))

    @app.get("/api/auth/me", response_model=UserPublic)
    def get_me(user: dict[str, Any] = Depends(require_user)) -> UserPublic:
        return UserPublic(**user)

    # --- Social Profile, Follow/Mutual & Notification Endpoints ---------------

    @app.patch("/api/profile/me", response_model=UserPublic)
    def update_my_profile(
        payload: ProfileUpdateRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> UserPublic:
        try:
            updated = db.update_profile(
                user["id"],
                display_name=payload.display_name,
                username=payload.username,
                bio=payload.bio,
                style_tags=payload.style_tags,
                avatar_color=payload.avatar_color,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return UserPublic(**updated)

    @app.post("/api/profile/me/avatar", response_model=UserPublic)
    async def upload_my_avatar(
        avatar: UploadFile = File(...),
        user: dict[str, Any] = Depends(require_user),
    ) -> UserPublic:
        raw = await avatar.read(MAX_AVATAR_BYTES + 1)
        try:
            webp_bytes = await run_in_threadpool(_process_avatar_bytes, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        filename = f"u{user['id']}_{int(time.time() * 1000)}.webp"
        dest = db.avatars_dir / filename
        dest.write_bytes(webp_bytes)
        try:
            updated = db.set_user_avatar(user["id"], filename)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        return UserPublic(**updated)

    @app.delete("/api/profile/me/avatar", response_model=UserPublic)
    def delete_my_avatar(user: dict[str, Any] = Depends(require_user)) -> UserPublic:
        updated = db.set_user_avatar(user["id"], None)
        return UserPublic(**updated)

    @app.post("/api/profile/me/password")
    def change_my_password(
        payload: ChangePasswordRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, str]:
        try:
            db.change_password(
                user["id"],
                current_password=payload.current_password,
                new_password=payload.new_password,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "updated"}

    @app.get("/api/creators", response_model=list[CreatorProfile])
    def list_creators(
        q: str = Query(default="", max_length=80),
        scope: CreatorScope = Query(default="all"),
        limit: int = Query(default=60, ge=1, le=100),
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> list[CreatorProfile]:
        rows = db.list_creators(
            viewer_id=viewer["id"] if viewer else None,
            query=q,
            scope=scope,
            limit=limit,
        )
        return [CreatorProfile(**r) for r in rows]

    @app.get("/api/users/{username}", response_model=CreatorProfile)
    def get_creator_profile(
        username: str,
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> CreatorProfile:
        try:
            creator = db.get_creator_profile(
                username, viewer_id=viewer["id"] if viewer else None
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        return CreatorProfile(**creator)

    @app.get("/api/users/{username}/avatar")
    def get_creator_avatar(username: str) -> FileResponse:
        path = db.get_user_avatar_path(username)
        if path is None:
            raise HTTPException(status_code=404, detail="Avatar belum diatur.")
        return FileResponse(
            path=path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/users/{username}/connections", response_model=list[CreatorProfile])
    def get_creator_connections(
        username: str,
        kind: ConnectionKind = Query(default="mutuals"),
        limit: int = Query(default=100, ge=1, le=200),
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> list[CreatorProfile]:
        try:
            rows = db.list_user_connections(
                username,
                kind=kind,
                viewer_id=viewer["id"] if viewer else None,
                limit=limit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return [CreatorProfile(**r) for r in rows]

    @app.post("/api/users/{username}/follow", response_model=CreatorProfile)
    def follow_creator(
        username: str,
        user: dict[str, Any] = Depends(require_user),
    ) -> CreatorProfile:
        try:
            updated = db.follow_user(user["id"], username)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return CreatorProfile(**updated)

    @app.delete("/api/users/{username}/follow", response_model=CreatorProfile)
    def unfollow_creator(
        username: str,
        user: dict[str, Any] = Depends(require_user),
    ) -> CreatorProfile:
        try:
            updated = db.unfollow_user(user["id"], username)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        return CreatorProfile(**updated)

    @app.delete("/api/users/{username}/follower", response_model=CreatorProfile)
    def remove_creator_follower(
        username: str,
        user: dict[str, Any] = Depends(require_user),
    ) -> CreatorProfile:
        try:
            updated = db.remove_follower(user["id"], username)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        return CreatorProfile(**updated)

    @app.get("/api/notifications", response_model=list[NotificationItem])
    def list_my_notifications(
        limit: int = Query(default=40, ge=1, le=100),
        user: dict[str, Any] = Depends(require_user),
    ) -> list[NotificationItem]:
        rows = db.list_notifications(user["id"], limit=limit)
        return [NotificationItem(**r) for r in rows]

    @app.post("/api/notifications/read")
    def mark_my_notifications_read(
        notification_id: int | None = Query(default=None),
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, int]:
        updated = db.mark_notifications_read(user["id"], notification_id=notification_id)
        return {"updated": updated}

    @app.delete("/api/notifications/{notification_id}")
    def delete_my_notification(
        notification_id: int,
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, str]:
        db.delete_notification(user["id"], notification_id)
        return {"status": "deleted"}

    # --- Shared Mixes (Explore Social Feed & Profile Showcase) ----------------

    @app.post("/api/explore/posts", response_model=SharedMixPost)
    async def publish_shared_mix(
        payload: PublishMixRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> SharedMixPost:
        try:
            session = sessions.get_session(payload.mix_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail="Sesi mix tidak ditemukan atau sudah kedaluwarsa. Jalankan ulang mix di Studio untuk membagikan.",
            ) from exc

        with session.render_lock:
            if session.owner_user_id is not None and int(session.owner_user_id) != int(user["id"]):
                raise HTTPException(status_code=403, detail="Anda tidak memiliki izin membagikan sesi mix ini.")
            if session.owner_user_id is None:
                # Guest session being published right after login requires valid guest_save_token
                tok = session.guest_save_token
                if (
                    tok is None
                    or not payload.guest_save_token
                    or not compare_digest(tok.encode(), payload.guest_save_token.encode())
                ):
                    raise HTTPException(status_code=403, detail="Sesi tamu tidak valid untuk dipublikasikan.")
                session.owner_user_id = int(user["id"])

            mix_wav = session.directory / "mixed.wav"
            orig_wav = session.directory / "original.wav"
            if not mix_wav.is_file() or not orig_wav.is_file():
                raise HTTPException(status_code=404, detail="Berkas audio mix tidak tersedia.")

            snapshot = {
                "prompt": session.prompt or "",
                "model_used": session.model_used or "WadiDAW Studio",
                "gains_db": dict(session.current_gains_db or session.ai_gains_db),
                "enable_eq": bool(session.enable_eq),
                "eq_model_used": session.eq_model_used,
                "eq_db": {k: dict(v) for k, v in session.current_eq_db.items()} if (session.enable_eq and session.current_eq_db) else None,
                "enable_pan": bool(session.enable_pan),
                "pan_model_id": session.pan_model_id if session.enable_pan else None,
                "pan_mode": session.pan_mode,
                "pans": dict(session.current_pans) if (session.enable_pan and session.current_pans) else None,
                "widths": dict(session.current_widths) if (session.enable_pan and session.current_widths) else None,
            }
            try:
                mix_file, orig_file, dur_sec, sr, peaks = await run_in_threadpool(
                    _export_preview_pair_mp3, mix_wav, orig_wav, db.published_audio_dir
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            created = db.create_shared_mix(
                user_id=user["id"],
                title=payload.title,
                caption=payload.caption,
                visibility=payload.visibility,
                peaks=peaks,
                duration_sec=dur_sec,
                sample_rate=sr,
                mix_audio_file=mix_file,
                orig_audio_file=orig_file,
                history_id=payload.history_id,
                **snapshot,
            )
        except Exception as exc:
            (db.published_audio_dir / mix_file).unlink(missing_ok=True)
            (db.published_audio_dir / orig_file).unlink(missing_ok=True)
            if isinstance(exc, ValueError):
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            raise
        return SharedMixPost(**created)

    @app.get("/api/explore/feed", response_model=list[SharedMixPost])
    def get_explore_feed(
        tab: FeedTab = Query(default="for_you"),
        q: str = Query(default="", max_length=80),
        limit: int = Query(default=40, ge=1, le=80),
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> list[SharedMixPost]:
        rows = db.list_feed(
            viewer_id=viewer["id"] if viewer else None,
            tab=tab,
            query=q,
            limit=limit,
        )
        return [SharedMixPost(**r) for r in rows]

    @app.get("/api/explore/posts/{post_id}", response_model=SharedMixPost)
    def get_shared_mix_detail(
        post_id: int,
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> SharedMixPost:
        try:
            row = db.get_shared_mix(post_id, viewer_id=viewer["id"] if viewer else None)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return SharedMixPost(**row)

    @app.get("/api/explore/posts/{post_id}/audio")
    def get_shared_mix_audio(
        post_id: int,
        variant: str = Query("mixed", pattern="^(mixed|original)$"),
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> FileResponse:
        try:
            audio_path = db.get_shared_mix_audio_path(
                post_id, variant=variant, viewer_id=viewer["id"] if viewer else None
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(
            path=audio_path,
            media_type="audio/mpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.patch("/api/explore/posts/{post_id}", response_model=SharedMixPost)
    def update_shared_mix_post(
        post_id: int,
        payload: UpdateSharedMixRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> SharedMixPost:
        try:
            updated = db.update_shared_mix(
                post_id,
                user_id=user["id"],
                title=payload.title,
                caption=payload.caption,
                visibility=payload.visibility,
                is_pinned=payload.is_pinned,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return SharedMixPost(**updated)

    @app.delete("/api/explore/posts/{post_id}")
    def delete_shared_mix_post(
        post_id: int,
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, str]:
        try:
            db.delete_shared_mix(
                post_id, requester_id=user["id"], is_admin=(user["role"] == "admin")
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"status": "deleted"}

    @app.put("/api/explore/posts/{post_id}/like", response_model=SharedMixPost)
    def toggle_shared_mix_like(
        post_id: int,
        payload: ToggleReactionRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> SharedMixPost:
        try:
            updated = db.toggle_post_like(post_id, user_id=user["id"], active=payload.active)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return SharedMixPost(**updated)

    @app.put("/api/explore/posts/{post_id}/save", response_model=SharedMixPost)
    def toggle_shared_mix_save(
        post_id: int,
        payload: ToggleReactionRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> SharedMixPost:
        try:
            updated = db.toggle_post_save(post_id, user_id=user["id"], active=payload.active)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return SharedMixPost(**updated)

    @app.get("/api/users/{username}/posts", response_model=list[SharedMixPost])
    def get_creator_posts(
        username: str,
        kind: UserPostsKind = Query(default="published"),
        limit: int = Query(default=40, ge=1, le=80),
        viewer: dict[str, Any] | None = Depends(get_optional_user),
    ) -> list[SharedMixPost]:
        try:
            rows = db.list_user_shared_mixes(
                username,
                kind=kind,
                viewer_id=viewer["id"] if viewer else None,
                limit=limit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return [SharedMixPost(**r) for r in rows]

    # --- Studio Audio Mixing Endpoints ----------------------------------------

    @app.post("/api/separations", response_model=SeparationResponse, status_code=202)
    def create_separation(song: UploadFile = File(...)) -> dict:
        if not separations.available:
            raise HTTPException(status_code=503, detail="Pemisahan stem belum tersedia di server.")
        try:
            return separations.start(song.file)
        except InvalidSong as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SeparationBusy as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.get("/api/separations/{separation_id}", response_model=SeparationResponse)
    def get_separation(separation_id: str) -> dict:
        try:
            return separations.status(separation_id)
        except KeyError as exc:
            raise HTTPException(status_code=410, detail="Sesi pemisahan kedaluwarsa. Pisahkan lagu lagi.") from exc

    def separation_directory(separation_id: str) -> Iterator[Path]:
        with ExitStack() as resources:
            try:
                directory = resources.enter_context(separations.borrow(separation_id))
            except KeyError as exc:
                raise HTTPException(status_code=410, detail="Sesi pemisahan kedaluwarsa. Pisahkan lagu lagi.") from exc
            except SeparationPending as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            yield directory

    borrow_separation = contextmanager(separation_directory)

    @app.get("/api/separations/{separation_id}/stems/{stem}")
    def download_separated_stem(
        stem: StemKey,
        directory: Path = Depends(separation_directory),
    ) -> FileResponse:
        filename = f"{stem}.wav"
        return FileResponse(
            directory / filename, media_type="audio/wav", filename=filename,
            headers={"Cache-Control": "private, no-store"},
        )

    async def _read_upload_stem(upload: UploadFile, stem_name: str) -> io.BytesIO:
        filename = upload.filename or f"{stem_name}.wav"
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in ALLOWED_AUDIO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Format berkas '{filename}' tidak didukung. Gunakan WAV atau FLAC.",
            )
        content = await upload.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"Berkas stem '{stem_name}' kosong.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Ukuran stem '{stem_name}' melebihi batas 120 MB.",
            )
        return io.BytesIO(content)

    @app.post("/api/mix", response_model=MixResponse)
    async def create_mix(
        prompt: str = Form(...),
        model_id: str = Form("auto"),
        analysis_mode: str = Form("auto_active"),
        analysis_start_sec: float = Form(0.0),
        analysis_end_sec: Optional[float] = Form(None),
        analysis_intervals_json: Optional[str] = Form(None),
        max_render_duration_sec: Optional[float] = Form(30.0),
        render_start_sec: Optional[float] = Form(None),
        enable_limiter: bool = Form(True),
        target_peak_dbfs: float = Form(-1.0),
        enable_eq: bool = Form(False),
        eq_model_id: str = Form("auto"),
        eq_auto_tone_gamma: float = Form(0.4),
        enable_pan: bool = Form(False),
        pan_model_id: str = Form("dsp"),
        pan_mode: PanMode = Form("prompt_only"),
        demo_song: Optional[str] = Form(None),
        separation_id: Optional[str] = Form(None),
        track_title: Optional[str] = Form(None),
        vocals: Optional[UploadFile] = File(None),
        drums: Optional[UploadFile] = File(None),
        bass: Optional[UploadFile] = File(None),
        other: Optional[UploadFile] = File(None),
        current_user: dict[str, Any] | None = Depends(get_optional_user),
    ) -> MixResponse:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise HTTPException(status_code=400, detail="Prompt teks Bahasa Indonesia tidak boleh kosong.")
        if analysis_mode not in VALID_ANALYSIS_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Mode analisis tidak valid: '{analysis_mode}'. Pilih: {', '.join(VALID_ANALYSIS_MODES)}.",
            )
        if not (-12.0 <= target_peak_dbfs <= 0.0):
            raise HTTPException(status_code=400, detail="Target peak limiter harus antara -12.0 hingga 0.0 dBFS.")
        if not (0.0 <= eq_auto_tone_gamma <= 1.0):
            raise HTTPException(status_code=400, detail="Bobot Auto-Tone EQ harus antara 0.0 hingga 1.0.")
        if analysis_end_sec is not None and analysis_end_sec < analysis_start_sec:
            raise HTTPException(status_code=400, detail="Detik akhir interval manual harus >= detik awal.")
        if render_start_sec is not None and (not math.isfinite(render_start_sec) or render_start_sec < 0.0):
            raise HTTPException(status_code=400, detail="Detik mulai preview harus >= 0.")

        parsed_intervals: list[tuple[float, float]] | None = None
        if analysis_mode == "manual" and analysis_intervals_json:
            try:
                raw_intervals = json.loads(analysis_intervals_json)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Format JSON segmen analisis manual tidak valid.",
                ) from exc
            if not isinstance(raw_intervals, list) or not (1 <= len(raw_intervals) <= 24):
                raise HTTPException(
                    status_code=400,
                    detail="Segmen analisis manual harus berisi 1 hingga 24 interval.",
                )
            parsed_intervals = []
            for idx, item in enumerate(raw_intervals):
                if not isinstance(item, list) or len(item) != 2:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Interval ke-{idx + 1} harus berbentuk [mulai, akhir].",
                    )
                try:
                    s_val = float(item[0])
                    e_val = float(item[1])
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Nilai waktu pada interval ke-{idx + 1} tidak valid.",
                    ) from exc
                if not (math.isfinite(s_val) and math.isfinite(e_val)) or s_val < 0.0 or e_val < s_val:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Rentang interval ke-{idx + 1} tidak valid (harus 0 <= mulai <= akhir).",
                    )
                parsed_intervals.append((s_val, e_val))

        try:
            chosen_model = model_registry.resolve(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        chosen_eq_model = None
        if enable_eq:
            try:
                chosen_eq_model = model_registry.resolve_eq(eq_model_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            chosen_pan_model = model_registry.resolve_pan(pan_model_id) if enable_pan else None
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc

        stem_sources: dict[str, object] = {}
        source_mode = "song" if separation_id else "demo" if demo_song else "upload"
        resolved_title = (track_title or "").strip()
        uploads = {"vocals": vocals, "drums": drums, "bass": bass, "other": other}

        if separation_id:
            if demo_song:
                raise HTTPException(status_code=400, detail="Pilih satu sumber audio untuk mixing.")
            for stem_name, upload in uploads.items():
                if upload is not None:
                    stem_sources[stem_name] = await _read_upload_stem(upload, stem_name)
            resolved_title = resolved_title or "mixture"
        elif demo_song:
            song_map = {p.name: p for p in list_demo_test_songs(musdb_root)}
            if demo_song not in song_map:
                raise HTTPException(status_code=404, detail=f"Lagu demo '{demo_song}' tidak ditemukan.")
            song_dir = song_map[demo_song]
            for stem_name in STEM_NAMES:
                stem_sources[stem_name] = song_dir / f"{stem_name}.wav"
            if not resolved_title:
                resolved_title = demo_song
        else:
            missing = [s for s in STEM_NAMES if uploads[s] is None]
            if missing:
                raise HTTPException(
                    status_code=400,
                    detail=f"Stem belum lengkap. Unggah berkas untuk: {', '.join(missing)}.",
                )
            for stem_name in STEM_NAMES:
                stem_sources[stem_name] = await _read_upload_stem(uploads[stem_name], stem_name)  # type: ignore[arg-type]
            if not resolved_title:
                resolved_title = "mixture"

        render_cap = (
            None
            if (max_render_duration_sec is None or max_render_duration_sec <= 0)
            else float(max_render_duration_sec)
        )

        def render(directory: Path | None):
            sources = stem_sources
            original_path = None
            if directory is not None:
                sources = {name: directory / f"{name}.wav" for name in STEM_NAMES} | stem_sources
                original_path = directory / "original.wav"
            result = predict_and_render_mix(
                stem_sources=sources,
                prompt=cleaned_prompt,
                checkpoint_path=chosen_model.path,
                device=device,
                analysis_start_sec=float(analysis_start_sec) if analysis_mode == "manual" else 0.0,
                analysis_end_sec=float(analysis_end_sec) if (analysis_mode == "manual" and analysis_end_sec is not None) else None,
                analysis_intervals_sec=parsed_intervals if analysis_mode == "manual" else None,
                max_render_duration_sec=render_cap,
                render_start_sec=float(render_start_sec) if (render_cap is not None and render_start_sec is not None) else None,
                analysis_mode=analysis_mode,
                enable_limiter=bool(enable_limiter),
                target_peak_dbfs=float(target_peak_dbfs),
                include_original_mix=directory is None,
                target_sample_rate=sf.info(original_path).samplerate if original_path is not None else None,
                enable_eq=bool(enable_eq),
                eq_checkpoint_path=chosen_eq_model.path if chosen_eq_model is not None else None,
                eq_auto_tone_gamma=float(eq_auto_tone_gamma),
                enable_pan=enable_pan,
                pan_checkpoint_path=chosen_pan_model.path if chosen_pan_model else None,
                pan_mode=pan_mode,
            )
            if original_path is not None:
                frame_count = len(result["mix"])
                original, sample_rate = sf.read(
                    original_path, start=result["render_start_frame"],
                    frames=frame_count, dtype="float32", always_2d=True,
                )
                if sample_rate != result["sample_rate"] or len(original) != frame_count:
                    raise RuntimeError("Audio original dan hasil mix tidak sinkron.")
                result["original_mix"] = original
            return result

        with ExitStack() as resources:
            directory = resources.enter_context(borrow_separation(separation_id)) if separation_id else None
            try:
                async with mix_semaphore:
                    result = await run_in_threadpool(render, directory)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Gagal memproses inferensi audio: {exc}") from exc

        history = dict(
            track_title=resolved_title,
            source_mode=source_mode,
            demo_song=demo_song,
            prompt=cleaned_prompt,
            model_id=chosen_model.id,
            model_used=str(result["model_used"]),
            analysis_mode=str(result["analysis_mode"]),
            analysis_windows_sec=list(result["analysis_windows_sec"]),
            gains_db=result["gains_db"],
            metrics=result["metrics"],
            duration_sec=float(result["duration_sec"]),
            latency_ms=float(result["latency_ms"]),
            enable_eq=bool(enable_eq),
            eq_model_used=result.get("eq_model_used"),
            eq_db=result.get("eq_db") if enable_eq else None,
            pan_model_id=chosen_pan_model.id if chosen_pan_model else None,
            pan_mode=pan_mode,
            pans=result["pans"] if enable_pan else None,
            widths=result["widths"] if enable_pan else None,
        )
        session = sessions.create_session(
            stems_stereo=result["stems_stereo"],
            mixed_audio=result["mix"],
            original_audio=result["original_mix"],
            sample_rate=int(result["sample_rate"]),
            active_mask=result["active_mask"],
            ai_gains_db=result["gains_db"],
            enable_eq=bool(enable_eq),
            ai_eq_db=result.get("eq_db"),
            eq_model_used=result.get("eq_model_used"),
            enable_pan=bool(enable_pan),
            pan_model_id=chosen_pan_model.id if chosen_pan_model else None,
            pan_mode=pan_mode,
            pans=result["pans"] if enable_pan else None,
            widths=result["widths"] if enable_pan else None,
            prompt=cleaned_prompt,
            model_used=str(result["model_used"]),
            track_title=resolved_title,
            owner_user_id=int(current_user["id"]) if current_user is not None else None,
            guest_history=history if current_user is None else None,
        )

        saved_history_id: int | None = None
        if current_user is not None:
            saved = db.record_mix(user_id=current_user["id"], **history)
            saved_history_id = int(saved["id"])

        return MixResponse(
            mix_id=session.mix_id,
            model_id=chosen_model.id,
            model_used=str(result["model_used"]),
            prompt=cleaned_prompt,
            gains_db=result["gains_db"],
            ai_gains_db=result["gains_db"],
            enable_pan=enable_pan,
            pan_model_id=chosen_pan_model.id if chosen_pan_model else None,
            pan_mode=pan_mode,
            pans=result["pans"],
            widths=result["widths"],
            enable_eq=bool(enable_eq),
            eq_model_id=chosen_eq_model.id if chosen_eq_model is not None else None,
            eq_model_used=result.get("eq_model_used"),
            eq_auto_tone_gamma=float(result.get("eq_auto_tone_gamma", eq_auto_tone_gamma)),
            eq_db=result.get("eq_db"),
            ai_eq_db=result.get("eq_db"),
            eq_tau_pred_db=result.get("eq_tau_pred_db"),
            eq_band_profile_pred_db=result.get("eq_band_profile_pred_db"),
            loudness_measured_db=result["loudness_measured_db"],
            loudness_pred_db=result["loudness_pred_db"],
            balance_pred_db=result["balance_pred_db"],
            active_mask=result["active_mask"],
            analysis_mode=str(result["analysis_mode"]),
            analysis_windows_sec=list(result["analysis_windows_sec"]),
            sample_rate=int(result["sample_rate"]),
            duration_sec=float(result["duration_sec"]),
            latency_ms=float(result["latency_ms"]),
            enable_limiter=bool(enable_limiter),
            target_peak_dbfs=float(target_peak_dbfs),
            metrics=AudioSafetyMetrics(**result["metrics"]),
            mixed_audio_url=f"/api/mix/{session.mix_id}/audio?variant=mixed&v={session.version}",
            original_audio_url=f"/api/mix/{session.mix_id}/audio?variant=original",
            saved_history_id=saved_history_id,
            saved_history_owner_id=current_user["id"] if current_user else None,
            guest_save_token=session.guest_save_token,
        )

    @app.post("/api/mix/{mix_id}/rerender", response_model=RerenderResponse)
    def rerender_mix(mix_id: str, payload: RerenderRequest) -> RerenderResponse:
        missing = [s for s in STEM_NAMES if s not in payload.gains_db]
        if missing:
            raise HTTPException(status_code=400, detail=f"Nilai gain belum lengkap untuk: {', '.join(missing)}.")
        try:
            updated = sessions.rerender(
                mix_id,
                payload.gains_db,
                eq_db=payload.eq_db,
                enable_eq=payload.enable_eq,
                pans=payload.pans,
                widths=payload.widths,
                enable_pan=payload.enable_pan,
                enable_limiter=payload.enable_limiter,
                target_peak_dbfs=payload.target_peak_dbfs,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return RerenderResponse(
            mix_id=mix_id,
            gains_db=updated["gains_db"],
            enable_eq=bool(updated.get("enable_eq", False)),
            eq_db=updated.get("eq_db"),
            enable_pan=bool(updated.get("enable_pan", False)),
            pans=updated["pans"],
            widths=updated["widths"],
            enable_limiter=payload.enable_limiter,
            target_peak_dbfs=payload.target_peak_dbfs,
            metrics=AudioSafetyMetrics(**updated["metrics"]),
            mixed_audio_url=f"/api/mix/{mix_id}/audio?variant=mixed&v={updated['version']}",
            version=int(updated["version"]),
        )

    @app.get("/api/mix/{mix_id}/audio")
    def get_mix_audio(
        mix_id: str,
        variant: str = Query("mixed", pattern="^(mixed|original)$"),
        download: bool = Query(False),
        filename: Optional[str] = Query(default=None, max_length=140),
    ) -> FileResponse:
        try:
            audio_path = sessions.get_audio_path(mix_id, variant=variant)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        default_name = "mixture.wav" if variant == "mixed" else "original_mix.wav"
        resolved_name = default_name
        if filename:
            cleaned = re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]+', " ", filename)
            cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
            if cleaned.lower().endswith(".wav"):
                cleaned = cleaned[:-4].strip(" .")
            if cleaned:
                resolved_name = f"{cleaned[:100]}.wav"

        headers = {"Cache-Control": "no-store"}
        if download:
            ascii_fallback = (
                resolved_name.encode("ascii", "ignore").decode("ascii").strip(" .")
            )
            if not ascii_fallback or ascii_fallback.lower() == ".wav":
                ascii_fallback = default_name
            elif not ascii_fallback.lower().endswith(".wav"):
                ascii_fallback = f"{ascii_fallback}.wav"
            utf8_encoded = quote(resolved_name, safe="")
            headers["Content-Disposition"] = (
                f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{utf8_encoded}'
            )
        return FileResponse(path=audio_path, media_type="audio/wav", headers=headers)

    # --- User Library Endpoints (Authenticated RBAC) --------------------------

    @app.put("/api/feedback", response_model=FeedbackResponse)
    def submit_result_feedback(
        payload: FeedbackRequest,
        current_user: dict[str, Any] | None = Depends(get_optional_user),
    ) -> FeedbackResponse:
        try:
            saved = db.set_result_feedback(
                target_type=payload.target_type,
                target_id=payload.target_id,
                rating=payload.rating,
                user_id=current_user["id"] if current_user else None,
                client_id=payload.client_id,
                history_id=payload.history_id,
                comment=payload.comment,
                metadata=payload.metadata,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FeedbackResponse(**saved)

    @app.get("/api/library", response_model=list[MixHistoryItem])
    def list_library(
        scope: str = Query("mine", pattern="^(mine|all)$"),
        favorites_only: bool = False,
        user: dict[str, Any] = Depends(require_user),
    ) -> list[MixHistoryItem]:
        if scope == "all" and user["role"] != "admin":
            raise HTTPException(
                status_code=403,
                detail="Hanya Administrator yang dapat melihat riwayat seluruh pengguna.",
            )
        owner_id = None if scope == "all" and not favorites_only else user["id"]
        rows = db.list_mix_history(user_id=owner_id, favorites_only=favorites_only)
        return [MixHistoryItem(**r) for r in rows]

    @app.put("/api/library/{item_id}/favorite", response_model=MixHistoryItem)
    def set_library_favorite(
        item_id: int,
        payload: MixFavoriteRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> MixHistoryItem:
        try:
            item = db.set_mix_favorite(item_id, user_id=user["id"], is_favorite=payload.is_favorite)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        return MixHistoryItem(**item)

    @app.post("/api/library/from-mix/{mix_id}", response_model=MixHistoryItem)
    def save_guest_favorite(
        mix_id: str,
        payload: GuestFavoriteRequest,
        user: dict[str, Any] = Depends(require_user),
    ) -> MixHistoryItem:
        try:
            session = sessions.get_session(mix_id)
            with session.render_lock:
                key = session.guest_save_token
                if key is None or not compare_digest(key.encode(), payload.token.encode()):
                    raise KeyError("Mix tidak tersedia untuk disimpan.")
                if session.guest_history is not None:
                    item = db.record_mix(user_id=user["id"], is_favorite=True, **session.guest_history)
                    session.guest_favorite_claim = (user["id"], item["id"])
                    session.guest_history = None
                else:
                    claim = session.guest_favorite_claim
                    if claim is None or claim[0] != user["id"]:
                        raise KeyError("Mix tidak tersedia untuk disimpan.")
                    item = db.set_mix_favorite(claim[1], user_id=user["id"], is_favorite=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=exc.args[0]) from exc
        return MixHistoryItem(**item)

    @app.delete("/api/library/{item_id}")
    def delete_library_item(
        item_id: int,
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, str]:
        try:
            db.delete_mix_history(
                item_id,
                requester_id=user["id"],
                is_admin=(user["role"] == "admin"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"status": "deleted"}

    # --- Admin RBAC Management Endpoints --------------------------------------

    @app.get("/api/admin/overview", response_model=AdminOverviewResponse)
    def admin_overview(_admin: dict[str, Any] = Depends(require_admin)) -> AdminOverviewResponse:
        stats = db.get_admin_overview()
        default = model_registry.get_default()
        return AdminOverviewResponse(
            **stats,
            device=device,
            active_model_label=default.label,
        )

    @app.get("/api/admin/users", response_model=list[UserPublic])
    def admin_list_users(_admin: dict[str, Any] = Depends(require_admin)) -> list[UserPublic]:
        return [UserPublic(**u) for u in db.list_users()]

    @app.patch("/api/admin/users/{user_id}", response_model=UserPublic)
    def admin_update_user(
        user_id: int,
        payload: AdminUserUpdateRequest,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> UserPublic:
        try:
            updated = db.update_user_rbac(
                user_id,
                role=payload.role,
                is_active=payload.is_active,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return UserPublic(**updated)

    @app.delete("/api/admin/users/{user_id}")
    def admin_delete_user(
        user_id: int,
        admin: dict[str, Any] = Depends(require_admin),
    ) -> dict[str, str]:
        if int(user_id) == int(admin["id"]):
            raise HTTPException(status_code=400, detail="Anda tidak dapat menghapus akun Anda sendiri.")
        try:
            db.delete_user(user_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "deleted"}

    # Serve compiled React SPA in single-server production mode if frontend/dist exists
    frontend_dist = ROOT / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", _CachedStaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app(preload_model=True)
