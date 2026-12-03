"""FastAPI application entrypoint for WadiDAW Studio (Studio, Explore, Library, Auth & RBAC)."""

from __future__ import annotations

import io
import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from wadidaw.api.auth import create_access_token, decode_access_token, load_or_create_secret
from wadidaw.api.db import AppDatabase
from wadidaw.api.schemas import (
    AdminOverviewResponse,
    AdminUserUpdateRequest,
    AudioSafetyMetrics,
    AuthResponse,
    DemoTrackInfo,
    HealthResponse,
    LoginRequest,
    MixHistoryItem,
    MixResponse,
    ModelInfo,
    PresetsResponse,
    PromptRecipe,
    RegisterRequest,
    RerenderRequest,
    RerenderResponse,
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
from wadidaw.data.musdb import MUSDB_ROOT, ROOT
from wadidaw.data.prompts import STEM_NAMES

MAX_UPLOAD_BYTES = 120 * 1024 * 1024  # 120 MB per stem
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
VALID_ANALYSIS_MODES = ("auto_active", "full_sliding", "manual")


def create_app(
    *,
    registry: ModelRegistry | None = None,
    session_store: MixSessionStore | None = None,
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
            sessions.close()

    app = FastAPI(
        title="WadiDAW Studio API",
        version="2.1.0",
        description="Text-Guided Automatic Gain Staging Multimodal API (AST + IndoBERT) with RBAC",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
                path=str(m.path) if m.path else None,
                is_default=(idx == 0),
            )
            for idx, m in enumerate(models)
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

    # --- Studio Audio Mixing Endpoints ----------------------------------------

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
        enable_limiter: bool = Form(True),
        target_peak_dbfs: float = Form(-1.0),
        demo_song: Optional[str] = Form(None),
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
        if analysis_end_sec is not None and analysis_end_sec < analysis_start_sec:
            raise HTTPException(status_code=400, detail="Detik akhir interval manual harus >= detik awal.")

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

        stem_sources: dict[str, object] = {}
        source_mode = "demo" if demo_song else "upload"
        resolved_title = (track_title or "").strip()

        if demo_song:
            song_map = {p.name: p for p in list_demo_test_songs(musdb_root)}
            if demo_song not in song_map:
                raise HTTPException(status_code=404, detail=f"Lagu demo '{demo_song}' tidak ditemukan.")
            song_dir = song_map[demo_song]
            for stem_name in STEM_NAMES:
                stem_sources[stem_name] = song_dir / f"{stem_name}.wav"
            if not resolved_title:
                resolved_title = demo_song
        else:
            uploads = {"vocals": vocals, "drums": drums, "bass": bass, "other": other}
            missing = [s for s in STEM_NAMES if uploads[s] is None]
            if missing:
                raise HTTPException(
                    status_code=400,
                    detail=f"Stem belum lengkap. Unggah berkas untuk: {', '.join(missing)}.",
                )
            for stem_name in STEM_NAMES:
                stem_sources[stem_name] = await _read_upload_stem(uploads[stem_name], stem_name)  # type: ignore[arg-type]
            if not resolved_title:
                fname = (vocals.filename if vocals else None) or "Uploaded 4-Stem Mix"
                resolved_title = Path(fname).stem

        render_cap = (
            None
            if (max_render_duration_sec is None or max_render_duration_sec <= 0)
            else float(max_render_duration_sec)
        )

        try:
            result = predict_and_render_mix(
                stem_sources=stem_sources,
                prompt=cleaned_prompt,
                checkpoint_path=chosen_model.path,
                device=device,
                analysis_start_sec=float(analysis_start_sec) if analysis_mode == "manual" else 0.0,
                analysis_end_sec=float(analysis_end_sec) if (analysis_mode == "manual" and analysis_end_sec is not None) else None,
                analysis_intervals_sec=parsed_intervals if analysis_mode == "manual" else None,
                max_render_duration_sec=render_cap,
                analysis_mode=analysis_mode,
                enable_limiter=bool(enable_limiter),
                target_peak_dbfs=float(target_peak_dbfs),
                include_original_mix=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal memproses inferensi audio: {exc}") from exc

        session = sessions.create_session(
            stems_stereo=result["stems_stereo"],
            mixed_audio=result["mix"],
            original_audio=result["original_mix"],
            sample_rate=int(result["sample_rate"]),
            active_mask=result["active_mask"],
            ai_gains_db=result["gains_db"],
        )

        saved_history_id: int | None = None
        if current_user is not None:
            saved = db.record_mix(
                user_id=current_user["id"],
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
            )
            saved_history_id = int(saved["id"])

        return MixResponse(
            mix_id=session.mix_id,
            model_id=chosen_model.id,
            model_used=str(result["model_used"]),
            prompt=cleaned_prompt,
            gains_db=result["gains_db"],
            ai_gains_db=result["gains_db"],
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
    ) -> FileResponse:
        try:
            audio_path = sessions.get_audio_path(mix_id, variant=variant)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        filename = "final_mix.wav" if variant == "mixed" else "original_mix.wav"
        headers = {"Cache-Control": "no-store"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return FileResponse(path=audio_path, media_type="audio/wav", headers=headers)

    # --- User Library Endpoints (Authenticated RBAC) --------------------------

    @app.get("/api/library", response_model=list[MixHistoryItem])
    def list_library(
        scope: str = Query("mine", pattern="^(mine|all)$"),
        user: dict[str, Any] = Depends(require_user),
    ) -> list[MixHistoryItem]:
        if scope == "all":
            if user["role"] != "admin":
                raise HTTPException(
                    status_code=403,
                    detail="Hanya Administrator yang dapat melihat riwayat seluruh pengguna.",
                )
            rows = db.list_mix_history(user_id=None)
        else:
            rows = db.list_mix_history(user_id=user["id"])
        return [MixHistoryItem(**r) for r in rows]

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
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app(preload_model=True)
