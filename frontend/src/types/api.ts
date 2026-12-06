export type StemKey = "vocals" | "drums" | "bass" | "other";
export type EqBandKey = "low" | "mid" | "high";
export type PanMode = "prompt_only" | "auto_balance";
export type PanControls = {
  pans: Record<StemKey, number>;
  widths: Record<StemKey, number>;
};

export const PAN_MODE_LABELS: Record<PanMode, string> = {
  prompt_only: "Prompt-Only",
  auto_balance: "Auto-Balance",
};

export const STEM_ORDER: readonly StemKey[] = ["vocals", "drums", "bass", "other"] as const;
export const EQ_BAND_ORDER: readonly EqBandKey[] = ["low", "mid", "high"] as const;

export function copyPanControls(controls?: Partial<PanControls>): PanControls {
  const pans = { vocals: 0, drums: 0, bass: 0, other: 0 };
  const widths = { vocals: 1, drums: 1, bass: 1, other: 1 };
  return { pans: { ...pans, ...controls?.pans }, widths: { ...widths, ...controls?.widths } };
}

export const EQ_BAND_META: Record<EqBandKey, { label: string; shortLabel: string; freqLabel: string }> = {
  low: { label: "Low", shortLabel: "L", freqLabel: "200 Hz" },
  mid: { label: "Mid", shortLabel: "M", freqLabel: "1 kHz" },
  high: { label: "High", shortLabel: "H", freqLabel: "3.5 kHz" },
};

export type EqStemBands = Record<EqBandKey, number>;
export type EqMap = Record<StemKey, EqStemBands>;

export function createZeroEqMap(): EqMap {
  return {
    vocals: { low: 0, mid: 0, high: 0 },
    drums: { low: 0, mid: 0, high: 0 },
    bass: { low: 0, mid: 0, high: 0 },
    other: { low: 0, mid: 0, high: 0 },
  };
}

export function cloneEqMap(src?: EqMap | null): EqMap {
  if (!src) return createZeroEqMap();
  return {
    vocals: { low: src.vocals?.low ?? 0, mid: src.vocals?.mid ?? 0, high: src.vocals?.high ?? 0 },
    drums: { low: src.drums?.low ?? 0, mid: src.drums?.mid ?? 0, high: src.drums?.high ?? 0 },
    bass: { low: src.bass?.low ?? 0, mid: src.bass?.mid ?? 0, high: src.bass?.high ?? 0 },
    other: { low: src.other?.low ?? 0, mid: src.other?.mid ?? 0, high: src.other?.high ?? 0 },
  };
}

export const STEM_META: Record<
  StemKey,
  { label: string; shortLabel: string; description: string; dotClass: string }
> = {
  vocals: {
    label: "Vocals",
    shortLabel: "VOC",
    description: "Vokal utama & harmoni suara",
    dotClass: "bg-sky-500",
  },
  drums: {
    label: "Drums",
    shortLabel: "DRM",
    description: "Kick, snare, hi-hat & perkusi",
    dotClass: "bg-amber-500",
  },
  bass: {
    label: "Bass",
    shortLabel: "BAS",
    description: "Lini bass & frekuensi rendah",
    dotClass: "bg-emerald-500",
  },
  other: {
    label: "Other",
    shortLabel: "OTH",
    description: "Gitar, piano, synth & pengiring",
    dotClass: "bg-violet-500",
  },
};

export type AnalysisMode = "auto_active" | "full_sliding" | "manual";
export type UserRole = "user" | "admin";
export type AvatarColor = "cobalt" | "indigo" | "emerald" | "rose" | "amber" | "violet";
export type ConnectionKind = "mutuals" | "followers" | "following";
export type CreatorScope = "all" | "mutuals" | "following" | "followers";
export type PostVisibility = "public" | "mutuals";
export type FeedTab = "for_you" | "following" | "saved";
export type UserPostsKind = "published" | "liked";
export type PageTab = "home" | "explore" | "library" | "profile";
export type FeedbackTargetType = "mix" | "split";
export type FeedbackRating = -1 | 0 | 1;

export const AVATAR_GRADIENTS: Record<AvatarColor, string> = {
  cobalt: "radial-gradient(circle at 30% 30%, #93c5fd 0%, #2563eb 48%, #1348d8 95%)",
  indigo: "radial-gradient(circle at 30% 30%, #a5b4fc 0%, #4f46e5 50%, #312e81 95%)",
  emerald: "radial-gradient(circle at 30% 30%, #6ee7b7 0%, #059669 50%, #065f46 95%)",
  rose: "radial-gradient(circle at 30% 30%, #fda4af 0%, #e11d48 50%, #9f1239 95%)",
  amber: "radial-gradient(circle at 30% 30%, #fcd34d 0%, #d97706 50%, #92400e 95%)",
  violet: "radial-gradient(circle at 30% 30%, #d8b4fe 0%, #7c3aed 50%, #4c1d95 95%)",
};

export const AVATAR_COLOR_OPTIONS: readonly { id: AvatarColor; label: string }[] = [
  { id: "cobalt", label: "Cobalt" },
  { id: "indigo", label: "Indigo" },
  { id: "emerald", label: "Emerald" },
  { id: "rose", label: "Rose" },
  { id: "amber", label: "Amber" },
  { id: "violet", label: "Violet" },
] as const;

export const MIX_STYLE_PRESETS: readonly string[] = [
  "Pop",
  "Vocal-Forward",
  "Lo-Fi",
  "Rock",
  "Acoustic",
  "Electronic",
  "Indie",
  "Hip-Hop",
] as const;

export interface FeedbackResponse {
  target_type: FeedbackTargetType;
  target_id: string;
  rating: FeedbackRating;
  history_id: number | null;
  updated_at: number;
}

export interface StudioNotification {
  id: string;
  serverId?: number;
  title: string;
  detail: string;
  kind: "info" | "success" | "warning" | "follow" | "mutual" | "like" | "save";
  actorUsername?: string | null;
  actorDisplayName?: string | null;
  actorAvatarUrl?: string | null;
  actorAvatarColor?: AvatarColor;
  postId?: number | null;
  createdAt: number;
  read: boolean;
}

export interface ServerNotificationItem {
  id: number;
  kind: "follow" | "mutual" | "like" | "save" | "system";
  title: string;
  detail: string;
  actor_username: string | null;
  actor_display_name: string | null;
  actor_avatar_url: string | null;
  actor_avatar_color: AvatarColor;
  post_id: number | null;
  is_read: boolean;
  created_at: number;
}

export interface ManualInterval {
  id: string;
  startSec: number;
  endSec: number;
}

export interface ModelInfo {
  id: string;
  label: string;
  kind: "encoder_probe" | "legacy_fusion" | "dsp_fallback" | "eq_probe" | "eq_rule_fallback" | "pan_rule" | "pan_probe";
  encoder: string | null;
  path: string | null;
  is_default: boolean;
}

export type SourceMode = "upload" | "song" | "separated" | "demo";

export interface SeparationJob {
  separation_id: string;
  status: "queued" | "processing" | "ready" | "failed";
  duration_sec: number;
  error: string | null;
  stem_sizes_bytes?: Partial<Record<StemKey, number>>;
}

export interface HealthResponse {
  status: "ok";
  device: string;
  active_model_id: string;
  active_model_label: string;
  active_model_kind: string;
  available_models_count: number;
  musdb_demo_available: boolean;
  separation_available?: boolean;
}

export interface DemoTrackInfo {
  name: string;
  artist: string;
  title: string;
  duration_sec: number;
}

export interface PromptRecipe {
  id: string;
  title: string;
  category: string;
  prompt: string;
}

export interface PresetsResponse {
  prompts: string[];
  prompt_recipes: PromptRecipe[];
  demo_songs: string[];
  demo_tracks: DemoTrackInfo[];
}

export interface AudioSafetyMetrics {
  peak_linear: number;
  peak_dbfs: number;
  clipping_rate: number;
  raw_peak_dbfs: number;
  raw_clipping_rate: number;
  limiter_applied: boolean;
  limiter_gain_reduction_db: number;
}

export interface MixResponse extends PanControls {
  mix_id: string;
  model_id: string;
  model_used: string;
  prompt: string;
  gains_db: Record<StemKey, number>;
  ai_gains_db: Record<StemKey, number>;
  enable_pan: boolean;
  pan_model_id: string | null;
  pan_mode: PanMode;
  enable_eq: boolean;
  eq_model_id: string | null;
  eq_model_used: string | null;
  eq_auto_tone_gamma: number;
  eq_db: EqMap | null;
  ai_eq_db: EqMap | null;
  eq_tau_pred_db: EqMap | null;
  eq_band_profile_pred_db: EqMap | null;
  loudness_measured_db: Record<StemKey, number>;
  loudness_pred_db: Record<StemKey, number> | null;
  balance_pred_db: Record<StemKey, number> | null;
  active_mask: Record<StemKey, boolean>;
  analysis_mode: AnalysisMode;
  analysis_windows_sec: number[];
  sample_rate: number;
  duration_sec: number;
  latency_ms: number;
  enable_limiter: boolean;
  target_peak_dbfs: number;
  metrics: AudioSafetyMetrics;
  mixed_audio_url: string;
  original_audio_url: string;
  saved_history_id: number | null;
  saved_history_owner_id: number | null;
  guest_save_token: string | null;
  is_favorite: boolean;
  feedback_rating?: -1 | 1 | null;
}

export interface RerenderResponse extends PanControls {
  mix_id: string;
  gains_db: Record<StemKey, number>;
  enable_pan: boolean;
  enable_eq: boolean;
  eq_db: EqMap | null;
  enable_limiter: boolean;
  target_peak_dbfs: number;
  metrics: AudioSafetyMetrics;
  mixed_audio_url: string;
  version: number;
}

export interface UserPublic {
  id: number;
  email: string;
  username: string;
  display_name: string;
  bio: string;
  style_tags: string[];
  avatar_url: string | null;
  avatar_color: AvatarColor;
  role: UserRole;
  is_active: boolean;
  created_at: number;
  mix_count: number;
  shared_mix_count: number;
  followers_count: number;
  following_count: number;
  mutuals_count: number;
}

export interface CreatorProfile {
  id: number;
  username: string;
  display_name: string;
  bio: string;
  style_tags: string[];
  avatar_url: string | null;
  avatar_color: AvatarColor;
  is_admin: boolean;
  created_at: number;
  mix_count: number;
  shared_mix_count: number;
  followers_count: number;
  following_count: number;
  mutuals_count: number;
  is_following: boolean;
  is_followed_by: boolean;
  is_mutual: boolean;
  is_self: boolean;
}

export interface ProfileUpdatePayload {
  display_name?: string;
  username?: string;
  bio?: string;
  style_tags?: string[];
  avatar_color?: AvatarColor;
}

export interface SharedMixAuthor {
  id: number;
  username: string;
  display_name: string;
  avatar_url: string | null;
  avatar_color: AvatarColor;
  is_admin: boolean;
  is_following: boolean;
  is_followed_by: boolean;
  is_mutual: boolean;
  is_self: boolean;
}

export interface SharedMixPost {
  id: number;
  author: SharedMixAuthor;
  title: string;
  caption: string;
  visibility: PostVisibility;
  prompt: string;
  model_used: string;
  gains_db: Record<StemKey, number>;
  enable_eq: boolean;
  eq_model_used: string | null;
  eq_db: EqMap | null;
  enable_pan: boolean;
  pan_model_id: string | null;
  pan_mode: PanMode;
  pans: Record<StemKey, number> | null;
  widths: Record<StemKey, number> | null;
  peaks: number[];
  duration_sec: number;
  sample_rate: number;
  mixed_audio_url: string;
  original_audio_url: string;
  likes_count: number;
  saves_count: number;
  is_liked: boolean;
  is_saved: boolean;
  is_pinned: boolean;
  is_owner: boolean;
  created_at: number;
}

export interface PublishMixPayload {
  mix_id: string;
  title: string;
  caption?: string;
  visibility: PostVisibility;
  history_id?: number | null;
  guest_save_token?: string | null;
}

export interface UpdateSharedMixPayload {
  title?: string;
  caption?: string;
  visibility?: PostVisibility;
  is_pinned?: boolean;
}

export interface AuthResponse {
  access_token: string;
  token_type: "bearer";
  user: UserPublic;
}

export interface MixHistoryItem {
  id: number;
  user_id: number;
  owner_name: string;
  owner_email: string;
  track_title: string;
  is_favorite: boolean;
  feedback_rating?: -1 | 1 | null;
  source_mode: string;
  demo_song: string | null;
  prompt: string;
  model_id: string;
  model_used: string;
  analysis_mode: string;
  analysis_windows_sec: number[];
  gains_db: Record<StemKey, number>;
  enable_eq?: boolean;
  eq_model_used?: string | null;
  pan_model_id?: string | null;
  pan_mode?: PanMode;
  pans?: Record<StemKey, number> | null;
  widths?: Record<StemKey, number> | null;
  eq_db?: EqMap | null;
  metrics: AudioSafetyMetrics;
  duration_sec: number;
  latency_ms: number;
  created_at: number;
}

export interface AdminOverviewResponse {
  total_users: number;
  active_users: number;
  admin_users: number;
  total_mixes: number;
  mixes_by_model: Record<string, number>;
  device: string;
  active_model_label: string;
}
