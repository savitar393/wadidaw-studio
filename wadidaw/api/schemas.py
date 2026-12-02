"""Pydantic v2 request and response schemas for the WadiDAW Studio FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


StemKey = Literal["vocals", "drums", "bass", "other"]
AnalysisMode = Literal["auto_active", "multi_window", "manual"]


class ModelInfo(BaseModel):
    id: str
    label: str
    kind: Literal["encoder_probe", "legacy_fusion", "dsp_fallback"]
    encoder: str | None = None
    path: str | None = None
    is_default: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    device: str
    active_model_id: str
    active_model_label: str
    active_model_kind: str
    available_models_count: int
    musdb_demo_available: bool


class PresetsResponse(BaseModel):
    prompts: list[str]
    demo_songs: list[str]


class AudioSafetyMetrics(BaseModel):
    peak_linear: float
    peak_dbfs: float
    clipping_rate: float
    raw_peak_dbfs: float
    raw_clipping_rate: float
    limiter_applied: bool
    limiter_gain_reduction_db: float


class MixResponse(BaseModel):
    mix_id: str
    model_id: str
    model_used: str
    prompt: str
    gains_db: dict[str, float]
    ai_gains_db: dict[str, float]
    loudness_measured_db: dict[str, float]
    loudness_pred_db: dict[str, float] | None = None
    balance_pred_db: dict[str, float] | None = None
    active_mask: dict[str, bool]
    analysis_mode: str
    analysis_windows_sec: list[float]
    sample_rate: int
    duration_sec: float
    latency_ms: float
    enable_limiter: bool
    target_peak_dbfs: float
    metrics: AudioSafetyMetrics
    mixed_audio_url: str
    original_audio_url: str


class RerenderRequest(BaseModel):
    gains_db: dict[str, float] = Field(..., description="Per-stem manual gain adjustments in dB.")
    enable_limiter: bool = Field(default=True, description="Apply uniform headroom peak limiter.")
    target_peak_dbfs: float = Field(default=-1.0, ge=-12.0, le=0.0)


class RerenderResponse(BaseModel):
    mix_id: str
    gains_db: dict[str, float]
    enable_limiter: bool
    target_peak_dbfs: float
    metrics: AudioSafetyMetrics
    mixed_audio_url: str
    version: int
