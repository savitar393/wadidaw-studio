"""FastAPI application entrypoint for WadiDAW Studio."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from wadidaw.api.schemas import (
    AudioSafetyMetrics,
    HealthResponse,
    MixResponse,
    ModelInfo,
    PresetsResponse,
    RerenderRequest,
    RerenderResponse,
)
from wadidaw.api.service import (
    EXAMPLE_PROMPTS,
    MixSessionStore,
    ModelRegistry,
    list_demo_test_songs,
    resolve_inference_device,
)
from wadidaw.app.inference import predict_and_render_mix
from wadidaw.data.musdb import MUSDB_ROOT, ROOT
from wadidaw.data.prompts import STEM_NAMES

MAX_UPLOAD_BYTES = 120 * 1024 * 1024  # 120 MB per stem
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


def create_app(
    *,
    registry: ModelRegistry | None = None,
    session_store: MixSessionStore | None = None,
    musdb_root: Path = MUSDB_ROOT,
    preload_model: bool = False,
) -> FastAPI:
    """Construct the WadiDAW Studio FastAPI application."""
    model_registry = registry or ModelRegistry()
    sessions = session_store or MixSessionStore()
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
        version="2.0.0",
        description="Text-Guided Automatic Gain Staging Multimodal API (AST + IndoBERT)",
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
        songs = [p.name for p in list_demo_test_songs(musdb_root)]
        return PresetsResponse(prompts=list(EXAMPLE_PROMPTS), demo_songs=songs)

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
        max_render_duration_sec: Optional[float] = Form(30.0),
        enable_limiter: bool = Form(True),
        target_peak_dbfs: float = Form(-1.0),
        demo_song: Optional[str] = Form(None),
        vocals: Optional[UploadFile] = File(None),
        drums: Optional[UploadFile] = File(None),
        bass: Optional[UploadFile] = File(None),
        other: Optional[UploadFile] = File(None),
    ) -> MixResponse:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise HTTPException(status_code=400, detail="Prompt teks Bahasa Indonesia tidak boleh kosong.")
        if analysis_mode not in ("auto_active", "multi_window", "manual"):
            raise HTTPException(status_code=400, detail=f"Mode analisis tidak valid: '{analysis_mode}'.")
        if not (-12.0 <= target_peak_dbfs <= 0.0):
            raise HTTPException(status_code=400, detail="Target peak limiter harus antara -12.0 hingga 0.0 dBFS.")

        try:
            chosen_model = model_registry.resolve(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        stem_sources: dict[str, object] = {}
        if demo_song:
            song_map = {p.name: p for p in list_demo_test_songs(musdb_root)}
            if demo_song not in song_map:
                raise HTTPException(status_code=404, detail=f"Lagu demo '{demo_song}' tidak ditemukan.")
            song_dir = song_map[demo_song]
            for stem_name in STEM_NAMES:
                stem_sources[stem_name] = song_dir / f"{stem_name}.wav"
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

        render_cap = None if (max_render_duration_sec is None or max_render_duration_sec <= 0) else float(max_render_duration_sec)

        try:
            result = predict_and_render_mix(
                stem_sources=stem_sources,
                prompt=cleaned_prompt,
                checkpoint_path=chosen_model.path,
                device=device,
                analysis_start_sec=float(analysis_start_sec),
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

    # Serve compiled React SPA in single-server production mode if frontend/dist exists
    frontend_dist = ROOT / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app(preload_model=True)
