import { Cpu, SlidersHorizontal } from "lucide-react";
import type { HealthResponse, ModelInfo } from "../types/api";

interface TopBarProps {
  health: HealthResponse | null;
  models: ModelInfo[];
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  apiError: string | null;
}

export function TopBar({
  health,
  models,
  selectedModelId,
  onSelectModel,
  apiError,
}: TopBarProps) {
  const isOnline = health !== null && !apiError;

  return (
    <header className="sticky top-0 z-20 border-b border-[#262d3b] bg-[#12161e]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-sky-500/30 bg-sky-500/10 text-sky-400">
            <SlidersHorizontal className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-slate-100">
              WadiDAW Studio
            </h1>
            <p className="text-xs text-slate-400">
              Automatic Gain Staging Berbasis Instruksi Teks Bahasa Indonesia
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-400">
            <span className="hidden sm:inline">Model:</span>
            <select
              aria-label="Pilih checkpoint model"
              value={selectedModelId}
              onChange={(e) => onSelectModel(e.target.value)}
              disabled={models.length === 0}
              className="cursor-pointer rounded-md border border-[#2d3545] bg-[#1a202c] px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/25 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {models.length === 0 ? (
                <option value="auto">Memuat daftar model...</option>
              ) : (
                models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))
              )}
            </select>
          </label>

          <div
            className="flex items-center gap-1.5 rounded-md border border-[#2a3140] bg-[#161a22] px-2.5 py-1.5 text-xs text-slate-300"
            title="Perangkat inferensi backend"
          >
            <Cpu className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
            <span className="font-mono-num uppercase">
              {health ? health.device : "..."}
            </span>
          </div>

          <div
            className="flex items-center gap-2 rounded-md border border-[#2a3140] bg-[#161a22] px-2.5 py-1.5 text-xs"
            role="status"
            aria-live="polite"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isOnline ? "bg-emerald-400" : "bg-red-500"
              }`}
              aria-hidden="true"
            />
            <span className={isOnline ? "text-slate-200" : "text-red-300"}>
              {isOnline ? "API Siap" : "API Terputus"}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
