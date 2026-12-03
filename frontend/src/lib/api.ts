import type {
  AdminOverviewResponse,
  AnalysisMode,
  AuthResponse,
  HealthResponse,
  MixHistoryItem,
  MixResponse,
  ModelInfo,
  PresetsResponse,
  RerenderResponse,
  StemKey,
  UserPublic,
  UserRole,
} from "../types/api";

const TOKEN_STORAGE_KEY = "wadidaw_auth_token";

export function getStoredToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      localStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage unavailability
  }
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `Permintaan gagal (HTTP ${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (typeof body.detail === "string" && body.detail.trim()) {
        message = body.detail;
      }
    } catch {
      // Ignore non-JSON error bodies
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchModels(): Promise<ModelInfo[]> {
  const res = await fetch("/api/models");
  return parseJsonOrThrow<ModelInfo[]>(res);
}

export async function fetchPresets(): Promise<PresetsResponse> {
  const res = await fetch("/api/presets");
  return parseJsonOrThrow<PresetsResponse>(res);
}

export interface CreateMixParams {
  prompt: string;
  modelId: string;
  analysisMode: AnalysisMode;
  analysisStartSec: number;
  analysisEndSec?: number | null;
  analysisIntervals?: Array<[number, number]> | null;
  maxRenderDurationSec: number | null;
  enableLimiter: boolean;
  targetPeakDbfs: number;
  demoSong?: string | null;
  trackTitle?: string;
  stems?: Partial<Record<StemKey, File>>;
}

export async function createMix(params: CreateMixParams): Promise<MixResponse> {
  const form = new FormData();
  form.append("prompt", params.prompt);
  form.append("model_id", params.modelId);
  form.append("analysis_mode", params.analysisMode);
  if (params.analysisMode === "manual") {
    form.append("analysis_start_sec", String(params.analysisStartSec));
    if (params.analysisEndSec !== undefined && params.analysisEndSec !== null) {
      form.append("analysis_end_sec", String(params.analysisEndSec));
    }
    if (params.analysisIntervals && params.analysisIntervals.length > 0) {
      form.append("analysis_intervals_json", JSON.stringify(params.analysisIntervals));
    }
  } else {
    form.append("analysis_start_sec", "0");
  }
  if (params.maxRenderDurationSec !== null && params.maxRenderDurationSec > 0) {
    form.append("max_render_duration_sec", String(params.maxRenderDurationSec));
  } else {
    form.append("max_render_duration_sec", "0");
  }
  form.append("enable_limiter", String(params.enableLimiter));
  form.append("target_peak_dbfs", String(params.targetPeakDbfs));
  if (params.trackTitle) {
    form.append("track_title", params.trackTitle);
  }

  if (params.demoSong) {
    form.append("demo_song", params.demoSong);
  } else if (params.stems) {
    for (const stem of ["vocals", "drums", "bass", "other"] as const) {
      const file = params.stems[stem];
      if (file) {
        form.append(stem, file, file.name);
      }
    }
  }

  const res = await fetch("/api/mix", {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  return parseJsonOrThrow<MixResponse>(res);
}

export async function rerenderMix(
  mixId: string,
  gainsDb: Record<StemKey, number>,
  enableLimiter: boolean,
  targetPeakDbfs: number
): Promise<RerenderResponse> {
  const res = await fetch(`/api/mix/${encodeURIComponent(mixId)}/rerender`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      gains_db: gainsDb,
      enable_limiter: enableLimiter,
      target_peak_dbfs: targetPeakDbfs,
    }),
  });
  return parseJsonOrThrow<RerenderResponse>(res);
}

// --- Auth & RBAC API ---

export async function registerUser(
  email: string,
  displayName: string,
  password: string
): Promise<AuthResponse> {
  const res = await fetch("/api/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, display_name: displayName, password }),
  });
  return parseJsonOrThrow<AuthResponse>(res);
}

export async function loginUser(
  email: string,
  password: string
): Promise<AuthResponse> {
  const res = await fetch("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  return parseJsonOrThrow<AuthResponse>(res);
}

export async function fetchCurrentUser(): Promise<UserPublic> {
  const res = await fetch("/api/auth/me", { headers: authHeaders() });
  return parseJsonOrThrow<UserPublic>(res);
}

export async function fetchLibrary(scope: "mine" | "all" = "mine"): Promise<MixHistoryItem[]> {
  const res = await fetch(`/api/library?scope=${scope}`, { headers: authHeaders() });
  return parseJsonOrThrow<MixHistoryItem[]>(res);
}

export async function deleteLibraryItem(itemId: number): Promise<void> {
  const res = await fetch(`/api/library/${itemId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  await parseJsonOrThrow<{ status: string }>(res);
}

export async function fetchAdminOverview(): Promise<AdminOverviewResponse> {
  const res = await fetch("/api/admin/overview", { headers: authHeaders() });
  return parseJsonOrThrow<AdminOverviewResponse>(res);
}

export async function fetchAdminUsers(): Promise<UserPublic[]> {
  const res = await fetch("/api/admin/users", { headers: authHeaders() });
  return parseJsonOrThrow<UserPublic[]>(res);
}

export async function updateAdminUser(
  userId: number,
  updates: { role?: UserRole; is_active?: boolean }
): Promise<UserPublic> {
  const res = await fetch(`/api/admin/users/${userId}`, {
    method: "PATCH",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(updates),
  });
  return parseJsonOrThrow<UserPublic>(res);
}

export async function deleteAdminUser(userId: number): Promise<void> {
  const res = await fetch(`/api/admin/users/${userId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  await parseJsonOrThrow<{ status: string }>(res);
}
