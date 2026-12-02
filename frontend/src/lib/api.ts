import type {
  AnalysisMode,
  HealthResponse,
  MixResponse,
  ModelInfo,
  PresetsResponse,
  RerenderResponse,
  StemKey,
} from "../types/api";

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
  maxRenderDurationSec: number | null;
  enableLimiter: boolean;
  targetPeakDbfs: number;
  demoSong?: string | null;
  stems?: Partial<Record<StemKey, File>>;
}

export async function createMix(params: CreateMixParams): Promise<MixResponse> {
  const form = new FormData();
  form.append("prompt", params.prompt);
  form.append("model_id", params.modelId);
  form.append("analysis_mode", params.analysisMode);
  form.append("analysis_start_sec", String(params.analysisStartSec));
  if (params.maxRenderDurationSec !== null && params.maxRenderDurationSec > 0) {
    form.append("max_render_duration_sec", String(params.maxRenderDurationSec));
  } else {
    form.append("max_render_duration_sec", "0");
  }
  form.append("enable_limiter", String(params.enableLimiter));
  form.append("target_peak_dbfs", String(params.targetPeakDbfs));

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
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      gains_db: gainsDb,
      enable_limiter: enableLimiter,
      target_peak_dbfs: targetPeakDbfs,
    }),
  });
  return parseJsonOrThrow<RerenderResponse>(res);
}
