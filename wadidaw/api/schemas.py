"""Pydantic v2 request and response schemas for the WadiDAW Studio FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


StemKey = Literal["vocals", "drums", "bass", "other"]
AnalysisMode = Literal["auto_active", "full_sliding", "manual"]
PanMode = Literal["prompt_only", "auto_balance"]
UserRole = Literal["user", "admin"]
AvatarColor = Literal["cobalt", "indigo", "emerald", "rose", "amber", "violet"]
ConnectionKind = Literal["mutuals", "followers", "following"]
CreatorScope = Literal["all", "mutuals", "following", "followers"]
NotificationKind = Literal["follow", "mutual", "like", "save", "system"]
PostVisibility = Literal["public", "mutuals"]
FeedTab = Literal["for_you", "following", "saved"]
UserPostsKind = Literal["published", "liked"]
FeedbackTargetType = Literal["mix", "split"]
FeedbackRating = Literal[-1, 0, 1]


class ModelInfo(BaseModel):
    id: str
    label: str
    kind: Literal["encoder_probe", "legacy_fusion", "dsp_fallback", "eq_probe", "eq_rule_fallback", "pan_rule", "pan_probe"]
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
    separation_available: bool = False


class SeparationResponse(BaseModel):
    separation_id: str
    status: Literal["queued", "processing", "ready", "failed"]
    duration_sec: float
    error: str | None = None
    stem_sizes_bytes: dict[StemKey, int] = Field(default_factory=dict)


class DemoTrackInfo(BaseModel):
    name: str
    artist: str
    title: str
    duration_sec: float


class PromptRecipe(BaseModel):
    id: str
    title: str
    category: str
    prompt: str


class PresetsResponse(BaseModel):
    prompts: list[str]
    prompt_recipes: list[PromptRecipe]
    demo_songs: list[str]
    demo_tracks: list[DemoTrackInfo]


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
    enable_pan: bool = False
    pan_model_id: str | None = None
    pan_mode: PanMode = "prompt_only"
    pans: dict[str, float] = Field(default_factory=dict)
    widths: dict[str, float] = Field(default_factory=dict)
    enable_eq: bool = False
    eq_model_id: str | None = None
    eq_model_used: str | None = None
    eq_auto_tone_gamma: float = 0.4
    eq_db: dict[str, dict[str, float]] | None = None
    ai_eq_db: dict[str, dict[str, float]] | None = None
    eq_tau_pred_db: dict[str, dict[str, float]] | None = None
    eq_band_profile_pred_db: dict[str, dict[str, float]] | None = None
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
    saved_history_id: int | None = None
    saved_history_owner_id: int | None = None
    guest_save_token: str | None = None
    is_favorite: bool = False
    feedback_rating: Literal[-1, 1] | None = None


class RerenderRequest(BaseModel):
    gains_db: dict[str, float] = Field(..., description="Per-stem manual gain adjustments in dB.")
    pans: dict[str, float] | None = None
    widths: dict[str, float] | None = None
    enable_pan: bool | None = Field(
        default=None,
        description="Optional override to enable or bypass stereo panning & width during rerender.",
    )
    eq_db: dict[str, dict[str, float]] | None = Field(
        default=None,
        description="Optional per-stem 3-band EQ adjustments (`low`, `mid`, `high`) in dB.",
    )
    enable_eq: bool | None = Field(
        default=None,
        description="Optional override to enable or bypass 3-band EQ during rerender.",
    )
    enable_limiter: bool = Field(default=True, description="Apply uniform headroom peak limiter.")
    target_peak_dbfs: float = Field(default=-1.0, ge=-12.0, le=0.0)


class RerenderResponse(BaseModel):
    mix_id: str
    gains_db: dict[str, float]
    enable_pan: bool = False
    pans: dict[str, float] = Field(default_factory=dict)
    widths: dict[str, float] = Field(default_factory=dict)
    enable_eq: bool = False
    eq_db: dict[str, dict[str, float]] | None = None
    enable_limiter: bool
    target_peak_dbfs: float
    metrics: AudioSafetyMetrics
    mixed_audio_url: str
    version: int


# --- Auth, Library & RBAC Schemas ---


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    display_name: str = Field(..., min_length=2, max_length=60)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class UserPublic(BaseModel):
    id: int
    email: str
    username: str
    display_name: str
    bio: str = ""
    style_tags: list[str] = Field(default_factory=list)
    avatar_url: str | None = None
    avatar_color: AvatarColor = "cobalt"
    role: UserRole
    is_active: bool
    created_at: float
    mix_count: int = 0
    shared_mix_count: int = 0
    followers_count: int = 0
    following_count: int = 0
    mutuals_count: int = 0


class CreatorProfile(BaseModel):
    """Strictly public creator identity (never exposes private email)."""

    id: int
    username: str
    display_name: str
    bio: str = ""
    style_tags: list[str] = Field(default_factory=list)
    avatar_url: str | None = None
    avatar_color: AvatarColor = "cobalt"
    is_admin: bool = False
    created_at: float
    mix_count: int = 0
    shared_mix_count: int = 0
    followers_count: int = 0
    following_count: int = 0
    mutuals_count: int = 0
    is_following: bool = False
    is_followed_by: bool = False
    is_mutual: bool = False
    is_self: bool = False


class ProfileUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=2, max_length=60)
    username: str | None = Field(default=None, min_length=3, max_length=26)
    bio: str | None = Field(default=None, max_length=160)
    style_tags: list[str] | None = Field(default=None, max_length=5)
    avatar_color: AvatarColor | None = None


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class NotificationItem(BaseModel):
    id: int
    kind: NotificationKind
    title: str
    detail: str
    actor_username: str | None = None
    actor_display_name: str | None = None
    actor_avatar_url: str | None = None
    actor_avatar_color: AvatarColor = "cobalt"
    post_id: int | None = None
    is_read: bool = False
    created_at: float


class PublishMixRequest(BaseModel):
    mix_id: str = Field(..., min_length=4, max_length=64)
    title: str = Field(..., min_length=1, max_length=100)
    caption: str = Field(default="", max_length=280)
    visibility: PostVisibility = "public"
    history_id: int | None = None
    guest_save_token: str | None = Field(default=None, max_length=128)


class UpdateSharedMixRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=100)
    caption: str | None = Field(default=None, max_length=280)
    visibility: PostVisibility | None = None
    is_pinned: bool | None = None


class ToggleReactionRequest(BaseModel):
    active: bool


class SharedMixAuthor(BaseModel):
    id: int
    username: str
    display_name: str
    avatar_url: str | None = None
    avatar_color: AvatarColor = "cobalt"
    is_admin: bool = False
    is_following: bool = False
    is_followed_by: bool = False
    is_mutual: bool = False
    is_self: bool = False


class SharedMixPost(BaseModel):
    id: int
    author: SharedMixAuthor
    title: str
    caption: str = ""
    visibility: PostVisibility = "public"
    prompt: str
    model_used: str
    gains_db: dict[str, float]
    enable_eq: bool = False
    eq_model_used: str | None = None
    eq_db: dict[str, dict[str, float]] | None = None
    enable_pan: bool = False
    pan_model_id: str | None = None
    pan_mode: PanMode = "prompt_only"
    pans: dict[str, float] | None = None
    widths: dict[str, float] | None = None
    peaks: list[float] = Field(default_factory=list)
    duration_sec: float
    sample_rate: int
    mixed_audio_url: str
    original_audio_url: str
    likes_count: int = 0
    saves_count: int = 0
    is_liked: bool = False
    is_saved: bool = False
    is_pinned: bool = False
    is_owner: bool = False
    created_at: float


class AuthResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserPublic


class MixHistoryItem(BaseModel):
    id: int
    user_id: int
    owner_name: str
    owner_email: str
    track_title: str
    is_favorite: bool = False
    feedback_rating: Literal[-1, 1] | None = None
    source_mode: str
    demo_song: str | None = None
    prompt: str
    model_id: str
    model_used: str
    analysis_mode: str
    analysis_windows_sec: list[float]
    gains_db: dict[str, float]
    pan_model_id: str | None = None
    pan_mode: PanMode = "prompt_only"
    pans: dict[str, float] | None = None
    widths: dict[str, float] | None = None
    enable_eq: bool = False
    eq_model_used: str | None = None
    eq_db: dict[str, dict[str, float]] | None = None
    metrics: AudioSafetyMetrics
    duration_sec: float
    latency_ms: float
    created_at: float


class MixFavoriteRequest(BaseModel):
    is_favorite: bool


class GuestFavoriteRequest(BaseModel):
    token: str = Field(max_length=128)


class FeedbackRequest(BaseModel):
    target_type: FeedbackTargetType
    target_id: str = Field(..., min_length=1, max_length=128)
    rating: FeedbackRating
    history_id: int | None = None
    client_id: str | None = Field(default=None, max_length=128)
    comment: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, object] | None = None


class FeedbackResponse(BaseModel):
    target_type: FeedbackTargetType
    target_id: str
    rating: FeedbackRating
    history_id: int | None = None
    updated_at: float


class AdminUserUpdateRequest(BaseModel):
    role: UserRole | None = None
    is_active: bool | None = None


class AdminOverviewResponse(BaseModel):
    total_users: int
    active_users: int
    admin_users: int
    total_mixes: int
    mixes_by_model: dict[str, int]
    device: str
    active_model_label: str
