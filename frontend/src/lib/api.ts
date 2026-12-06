import type {
  AdminOverviewResponse,
  AnalysisMode,
  AuthResponse,
  ConnectionKind,
  CreatorProfile,
  CreatorScope,
  EqMap,
  FeedbackRating,
  FeedbackResponse,
  FeedbackTargetType,
  FeedTab,
  HealthResponse,
  MixHistoryItem,
  MixResponse,
  ModelInfo,
  PanControls,
  PanMode,
  PresetsResponse,
  ProfileUpdatePayload,
  PublishMixPayload,
  RerenderResponse,
  SeparationJob,
  ServerNotificationItem,
  SharedMixPost,
  StemKey,
  UpdateSharedMixPayload,
  UserPostsKind,
  UserPublic,
  UserRole,
} from "../types/api";

const TOKEN_STORAGE_KEY = "wadidaw_auth_token";
const CLIENT_ID_STORAGE_KEY = "wadidaw_client_id";

export function getOrCreateClientId(): string {
  try {
    const existing = localStorage.getItem(CLIENT_ID_STORAGE_KEY);
    if (existing) return existing;
    const created =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `guest-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    localStorage.setItem(CLIENT_ID_STORAGE_KEY, created);
    return created;
  } catch {
    return "guest-ephemeral";
  }
}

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

export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) {
    super(message);
  }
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
    throw new ApiError(message, response.status);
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

export async function fetchEqModels(): Promise<ModelInfo[]> {
  const res = await fetch("/api/eq-models");
  return parseJsonOrThrow<ModelInfo[]>(res);
}

export async function fetchPanModels(): Promise<ModelInfo[]> {
  return parseJsonOrThrow<ModelInfo[]>(await fetch("/api/pan-models"));
}

export async function fetchPresets(): Promise<PresetsResponse> {
  const res = await fetch("/api/presets");
  return parseJsonOrThrow<PresetsResponse>(res);
}

export async function createSeparation(song: File): Promise<SeparationJob> {
  const body = new FormData();
  body.append("song", song, song.name);
  return parseJsonOrThrow(await fetch("/api/separations", { method: "POST", body }));
}

export async function fetchSeparation(id: string, signal: AbortSignal): Promise<SeparationJob> {
  return parseJsonOrThrow(await fetch(`/api/separations/${encodeURIComponent(id)}`, { signal, cache: "no-store" }));
}

export interface CreateMixParams {
  prompt: string;
  modelId: string;
  analysisMode: AnalysisMode;
  analysisStartSec: number;
  analysisEndSec?: number | null;
  analysisIntervals?: Array<[number, number]> | null;
  maxRenderDurationSec: number | null;
  renderStartSec?: number | null;
  enableLimiter: boolean;
  targetPeakDbfs: number;
  enableEq?: boolean;
  eqModelId?: string;
  eqAutoToneGamma?: number;
  enablePan: boolean;
  panModelId: string;
  panMode: PanMode;
  demoSong?: string | null;
  separationId?: string;
  trackTitle?: string;
  stems?: Partial<Record<StemKey, File | null>>;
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
    if (params.renderStartSec !== undefined && params.renderStartSec !== null && params.renderStartSec >= 0) {
      form.append("render_start_sec", String(params.renderStartSec));
    }
  } else {
    form.append("max_render_duration_sec", "0");
  }
  form.append("enable_limiter", String(params.enableLimiter));
  form.append("target_peak_dbfs", String(params.targetPeakDbfs));
  form.append("enable_eq", String(Boolean(params.enableEq)));
  form.append("enable_pan", String(params.enablePan));
  form.append("pan_model_id", params.panModelId);
  form.append("pan_mode", params.panMode);
  if (params.eqModelId) {
    form.append("eq_model_id", params.eqModelId);
  }
  if (params.eqAutoToneGamma !== undefined) {
    form.append("eq_auto_tone_gamma", String(params.eqAutoToneGamma));
  }
  if (params.trackTitle) {
    form.append("track_title", params.trackTitle);
  }

  if (params.demoSong) {
    form.append("demo_song", params.demoSong);
  } else {
    if (params.separationId) {
      form.append("separation_id", params.separationId);
    }
    for (const stem of ["vocals", "drums", "bass", "other"] as const) {
      const file = params.stems?.[stem];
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
  targetPeakDbfs: number,
  options?: { eqDb?: EqMap | null; enableEq?: boolean; panning?: PanControls; enablePan?: boolean }
): Promise<RerenderResponse> {
  const body: Record<string, unknown> = {
    gains_db: gainsDb,
    enable_limiter: enableLimiter,
    target_peak_dbfs: targetPeakDbfs,
    ...options?.panning,
  };
  if (options?.eqDb !== undefined) {
    body.eq_db = options.eqDb;
  }
  if (options?.enableEq !== undefined) {
    body.enable_eq = options.enableEq;
  }
  if (options?.enablePan !== undefined) {
    body.enable_pan = options.enablePan;
  }
  const res = await fetch(`/api/mix/${encodeURIComponent(mixId)}/rerender`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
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

// --- Social Profile, Mutuals & Notifications API ---

export async function updateMyProfile(payload: ProfileUpdatePayload): Promise<UserPublic> {
  const res = await fetch("/api/profile/me", {
    method: "PATCH",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<UserPublic>(res);
}

export async function uploadMyAvatar(file: File): Promise<UserPublic> {
  const form = new FormData();
  form.append("avatar", file, file.name);
  const res = await fetch("/api/profile/me/avatar", {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  return parseJsonOrThrow<UserPublic>(res);
}

export async function deleteMyAvatar(): Promise<UserPublic> {
  const res = await fetch("/api/profile/me/avatar", {
    method: "DELETE",
    headers: authHeaders(),
  });
  return parseJsonOrThrow<UserPublic>(res);
}

export async function changeMyPassword(
  currentPassword: string,
  newPassword: string
): Promise<void> {
  const res = await fetch("/api/profile/me/password", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      current_password: currentPassword,
      new_password: newPassword,
    }),
  });
  await parseJsonOrThrow<{ status: string }>(res);
}

export async function fetchCreators(params?: {
  q?: string;
  scope?: CreatorScope;
  limit?: number;
}): Promise<CreatorProfile[]> {
  const sp = new URLSearchParams();
  if (params?.q?.trim()) sp.set("q", params.q.trim());
  if (params?.scope) sp.set("scope", params.scope);
  if (params?.limit) sp.set("limit", String(params.limit));
  const qs = sp.toString();
  const res = await fetch(`/api/creators${qs ? `?${qs}` : ""}`, {
    headers: authHeaders(),
  });
  return parseJsonOrThrow<CreatorProfile[]>(res);
}

export async function fetchCreatorProfile(username: string): Promise<CreatorProfile> {
  const res = await fetch(`/api/users/${encodeURIComponent(username)}`, {
    headers: authHeaders(),
  });
  return parseJsonOrThrow<CreatorProfile>(res);
}

export async function fetchCreatorConnections(
  username: string,
  kind: ConnectionKind
): Promise<CreatorProfile[]> {
  const res = await fetch(
    `/api/users/${encodeURIComponent(username)}/connections?kind=${kind}`,
    { headers: authHeaders() }
  );
  return parseJsonOrThrow<CreatorProfile[]>(res);
}

export async function followCreator(username: string): Promise<CreatorProfile> {
  const res = await fetch(`/api/users/${encodeURIComponent(username)}/follow`, {
    method: "POST",
    headers: authHeaders(),
  });
  return parseJsonOrThrow<CreatorProfile>(res);
}

export async function unfollowCreator(username: string): Promise<CreatorProfile> {
  const res = await fetch(`/api/users/${encodeURIComponent(username)}/follow`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  return parseJsonOrThrow<CreatorProfile>(res);
}

export async function removeFollower(username: string): Promise<CreatorProfile> {
  const res = await fetch(`/api/users/${encodeURIComponent(username)}/follower`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  return parseJsonOrThrow<CreatorProfile>(res);
}

export async function fetchServerNotifications(): Promise<ServerNotificationItem[]> {
  const res = await fetch("/api/notifications", { headers: authHeaders() });
  return parseJsonOrThrow<ServerNotificationItem[]>(res);
}

export async function markServerNotificationsRead(notificationId?: number): Promise<void> {
  const qs = notificationId !== undefined ? `?notification_id=${notificationId}` : "";
  const res = await fetch(`/api/notifications/read${qs}`, {
    method: "POST",
    headers: authHeaders(),
  });
  await parseJsonOrThrow<{ updated: number }>(res);
}

export async function deleteServerNotification(notificationId: number): Promise<void> {
  const res = await fetch(`/api/notifications/${notificationId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  await parseJsonOrThrow<{ status: string }>(res);
}

// --- Shared Mixes & Explore Social Feed API ---

export async function publishSharedMix(payload: PublishMixPayload): Promise<SharedMixPost> {
  const res = await fetch("/api/explore/posts", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<SharedMixPost>(res);
}

export async function fetchExploreFeed(params?: {
  tab?: FeedTab;
  q?: string;
  limit?: number;
}): Promise<SharedMixPost[]> {
  const sp = new URLSearchParams();
  if (params?.tab) sp.set("tab", params.tab);
  if (params?.q?.trim()) sp.set("q", params.q.trim());
  if (params?.limit) sp.set("limit", String(params.limit));
  const qs = sp.toString();
  const res = await fetch(`/api/explore/feed${qs ? `?${qs}` : ""}`, {
    headers: authHeaders(),
  });
  return parseJsonOrThrow<SharedMixPost[]>(res);
}

export async function fetchCreatorPosts(
  username: string,
  kind: UserPostsKind = "published"
): Promise<SharedMixPost[]> {
  const res = await fetch(
    `/api/users/${encodeURIComponent(username)}/posts?kind=${kind}`,
    { headers: authHeaders() }
  );
  return parseJsonOrThrow<SharedMixPost[]>(res);
}

export async function updateSharedMix(
  postId: number,
  payload: UpdateSharedMixPayload
): Promise<SharedMixPost> {
  const res = await fetch(`/api/explore/posts/${postId}`, {
    method: "PATCH",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<SharedMixPost>(res);
}

export async function deleteSharedMix(postId: number): Promise<void> {
  const res = await fetch(`/api/explore/posts/${postId}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  await parseJsonOrThrow<{ status: string }>(res);
}

export async function setSharedMixLike(
  postId: number,
  active: boolean
): Promise<SharedMixPost> {
  const res = await fetch(`/api/explore/posts/${postId}/like`, {
    method: "PUT",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ active }),
  });
  return parseJsonOrThrow<SharedMixPost>(res);
}

export async function setSharedMixSave(
  postId: number,
  active: boolean
): Promise<SharedMixPost> {
  const res = await fetch(`/api/explore/posts/${postId}/save`, {
    method: "PUT",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ active }),
  });
  return parseJsonOrThrow<SharedMixPost>(res);
}

export async function fetchLibrary(scope: "mine" | "all" = "mine", favoritesOnly = false): Promise<MixHistoryItem[]> {
  const res = await fetch(`/api/library?scope=${scope}&favorites_only=${favoritesOnly}`, { headers: authHeaders() });
  return parseJsonOrThrow<MixHistoryItem[]>(res);
}

export async function setLibraryFavorite(itemId: number, isFavorite: boolean): Promise<MixHistoryItem> {
  const res = await fetch(`/api/library/${itemId}/favorite`, {
    method: "PUT",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ is_favorite: isFavorite }),
  });
  return parseJsonOrThrow<MixHistoryItem>(res);
}

export async function saveGuestFavorite(mixId: string, token: string): Promise<MixHistoryItem> {
  const res = await fetch(`/api/library/from-mix/${encodeURIComponent(mixId)}`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ token }),
  });
  return parseJsonOrThrow<MixHistoryItem>(res);
}

export async function submitResultFeedback(params: {
  targetType: FeedbackTargetType;
  targetId: string;
  rating: FeedbackRating;
  historyId?: number | null;
  comment?: string | null;
  metadata?: Record<string, unknown>;
}): Promise<FeedbackResponse> {
  const res = await fetch("/api/feedback", {
    method: "PUT",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      target_type: params.targetType,
      target_id: params.targetId,
      rating: params.rating,
      history_id: params.historyId ?? null,
      client_id: getOrCreateClientId(),
      comment: params.comment ?? null,
      metadata: params.metadata ?? null,
    }),
  });
  return parseJsonOrThrow<FeedbackResponse>(res);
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
