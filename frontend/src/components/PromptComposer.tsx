import { Loader2, Play, ShieldCheck } from "lucide-react";
import type { AnalysisMode } from "../types/api";

interface PromptComposerProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  presetPrompts: string[];
  analysisMode: AnalysisMode;
  onAnalysisModeChange: (mode: AnalysisMode) => void;
  analysisStartSec: number;
  onAnalysisStartSecChange: (sec: number) => void;
  maxRenderDurationSec: number | null;
  onMaxRenderDurationChange: (sec: number | null) => void;
  enableLimiter: boolean;
  onEnableLimiterChange: (enabled: boolean) => void;
  targetPeakDbfs: number;
  onTargetPeakDbfsChange: (db: number) => void;
  isSubmitting: boolean;
  canSubmit: boolean;
  onSubmit: () => void;
}

export function PromptComposer({
  prompt,
  onPromptChange,
  presetPrompts,
  analysisMode,
  onAnalysisModeChange,
  analysisStartSec,
  onAnalysisStartSecChange,
  maxRenderDurationSec,
  onMaxRenderDurationChange,
  enableLimiter,
  onEnableLimiterChange,
  targetPeakDbfs,
  onTargetPeakDbfsChange,
  isSubmitting,
  canSubmit,
  onSubmit,
}: PromptComposerProps) {
  return (
    <section className="rounded-xl border border-[#262d3b] bg-[#161a22] p-4 sm:p-5">
      <div className="mb-3">
        <h2 className="text-sm font-semibold text-slate-100">
          2. Instruksi Mixing & Pengaturan Render
        </h2>
        <p className="text-xs text-slate-400">
          Tulis arah keseimbangan 4 stem dalam Bahasa Indonesia natural
        </p>
      </div>

      <label htmlFor="mixing-prompt" className="sr-only">
        Instruksi Mixing Bahasa Indonesia
      </label>
      <textarea
        id="mixing-prompt"
        rows={3}
        value={prompt}
        onChange={(e) => onPromptChange(e.target.value)}
        placeholder="Contoh: vokal paling menonjol di depan, bass agak mundur, drum tetap seimbang"
        className="w-full resize-y rounded-lg border border-[#2d3545] bg-[#10141c] px-3 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/25"
      />

      {presetPrompts.length > 0 && (
        <div className="mt-2.5">
          <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
            Contoh Cepat
          </p>
          <div className="flex flex-wrap gap-1.5">
            {presetPrompts.map((item) => {
              const active = prompt.trim() === item.trim();
              return (
                <button
                  key={item}
                  type="button"
                  onClick={() => onPromptChange(item)}
                  className={`cursor-pointer rounded-md border px-2.5 py-1 text-left text-xs transition-colors ${
                    active
                      ? "border-sky-400/70 bg-sky-500/15 text-sky-200"
                      : "border-[#2a3140] bg-[#12161f] text-slate-300 hover:border-[#3c465c] hover:text-slate-100"
                  }`}
                >
                  {item}
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div className="mt-4 grid grid-cols-1 gap-3 border-t border-[#232938] pt-4 sm:grid-cols-2">
        <div>
          <label
            htmlFor="analysis-mode"
            className="block text-xs font-medium text-slate-300"
          >
            Segmen Analisis (8 detik)
          </label>
          <select
            id="analysis-mode"
            value={analysisMode}
            onChange={(e) => onAnalysisModeChange(e.target.value as AnalysisMode)}
            className="mt-1.5 w-full cursor-pointer rounded-md border border-[#2d3545] bg-[#10141c] px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/25"
          >
            <option value="auto_active">Otomatis Segmen Paling Aktif</option>
            <option value="multi_window">Multi-Jendela (Rata-rata 3 Segmen)</option>
            <option value="manual">Manual (Pilih Detik Awal)</option>
          </select>
        </div>

        <div>
          <label
            htmlFor="render-duration"
            className="block text-xs font-medium text-slate-300"
          >
            Durasi Render Audio
          </label>
          <select
            id="render-duration"
            value={maxRenderDurationSec === null ? "0" : String(maxRenderDurationSec)}
            onChange={(e) => {
              const val = Number(e.target.value);
              onMaxRenderDurationChange(val <= 0 ? null : val);
            }}
            className="mt-1.5 w-full cursor-pointer rounded-md border border-[#2d3545] bg-[#10141c] px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/25"
          >
            <option value="16">16 detik (Cepat)</option>
            <option value="30">30 detik (Standar)</option>
            <option value="60">60 detik</option>
            <option value="0">Durasi Penuh Lagu</option>
          </select>
        </div>

        {analysisMode === "manual" && (
          <div className="sm:col-span-2">
            <label
              htmlFor="manual-start-sec"
              className="flex items-center justify-between text-xs font-medium text-slate-300"
            >
              <span>Detik Awal Jendela Analisis</span>
              <span className="font-mono-num text-sky-300">{analysisStartSec}s</span>
            </label>
            <input
              id="manual-start-sec"
              type="range"
              min={0}
              max={120}
              step={2}
              value={analysisStartSec}
              onChange={(e) => onAnalysisStartSecChange(Number(e.target.value))}
              className="studio-fader mt-2 w-full"
            />
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#262d3b] bg-[#11151d] px-3 py-2.5 sm:col-span-2">
          <label className="flex cursor-pointer items-center gap-2.5 text-xs text-slate-200">
            <input
              type="checkbox"
              checked={enableLimiter}
              onChange={(e) => onEnableLimiterChange(e.target.checked)}
              className="h-4 w-4 cursor-pointer rounded border-slate-600 bg-[#161a22] accent-sky-400"
            />
            <span className="inline-flex items-center gap-1.5 font-medium">
              <ShieldCheck className="h-4 w-4 text-emerald-400" aria-hidden="true" />
              Safety Peak Limiter (Uniform Headroom)
            </span>
          </label>

          {enableLimiter && (
            <label className="flex items-center gap-2 text-xs text-slate-400">
              <span>Ceiling:</span>
              <select
                aria-label="Batas ceiling limiter"
                value={String(targetPeakDbfs)}
                onChange={(e) => onTargetPeakDbfsChange(Number(e.target.value))}
                className="cursor-pointer rounded border border-[#2d3545] bg-[#1a202c] px-2 py-1 font-mono-num text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
              >
                <option value="-0.5">-0.5 dBFS</option>
                <option value="-1">-1.0 dBFS</option>
                <option value="-1.5">-1.5 dBFS</option>
                <option value="-2">-2.0 dBFS</option>
              </select>
            </label>
          )}
        </div>
      </div>

      <button
        type="button"
        disabled={!canSubmit || isSubmitting}
        onClick={onSubmit}
        className="mt-4 flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/50 disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
      >
        {isSubmitting ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            <span>Menganalisis 4 Stem & Merender Mix...</span>
          </>
        ) : (
          <>
            <Play className="h-4 w-4 fill-current" aria-hidden="true" />
            <span>Proses Gain Staging</span>
          </>
        )}
      </button>
    </section>
  );
}
