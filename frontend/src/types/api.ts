export type StemKey = "vocals" | "drums" | "bass" | "other";

export const STEM_ORDER: readonly StemKey[] = ["vocals", "drums", "bass", "other"] as const;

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
export type PageTab = "home" | "explore" | "library" | "profile";

export interface ManualInterval {
  id: string;
  startSec: number;
  endSec: number;
}

export interface ModelInfo {
  id: string;
  label: string;
  kind: "encoder_probe" | "legacy_fusion" | "dsp_fallback";
  encoder: string | null;
  path: string | null;
  is_default: boolean;
}

export interface HealthResponse {
  status: "ok";
  device: string;
  active_model_id: string;
  active_model_label: string;
  active_model_kind: string;
  available_models_count: number;
  musdb_demo_available: boolean;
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

export interface MixResponse {
  mix_id: string;
  model_id: string;
  model_used: string;
  prompt: string;
  gains_db: Record<StemKey, number>;
  ai_gains_db: Record<StemKey, number>;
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
}

export interface RerenderResponse {
  mix_id: string;
  gains_db: Record<StemKey, number>;
  enable_limiter: boolean;
  target_peak_dbfs: number;
  metrics: AudioSafetyMetrics;
  mixed_audio_url: string;
  version: number;
}

export interface UserPublic {
  id: number;
  email: string;
  display_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: number;
  mix_count: number;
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
  source_mode: string;
  demo_song: string | null;
  prompt: string;
  model_id: string;
  model_used: string;
  analysis_mode: string;
  analysis_windows_sec: number[];
  gains_db: Record<StemKey, number>;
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
