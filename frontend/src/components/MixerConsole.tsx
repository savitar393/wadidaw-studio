import { Loader2, RefreshCw, RotateCcw } from "lucide-react";
import { STEM_META, STEM_ORDER, type MixResponse, type StemKey } from "../types/api";

interface MixerConsoleProps {
  mix: MixResponse;
  draftGains: Record<StemKey, number>;
  onDraftGainChange: (stem: StemKey, gainDb: number) => void;
  onResetToAI: () => void;
  onApplyManualGains: () => void;
  isRerendering: boolean;
}

function formatDb(value: number, signed = true): string {
  const prefix = signed && value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(2)} dB`;
}

export function MixerConsole({
  mix,
  draftGains,
  onDraftGainChange,
  onResetToAI,
  onApplyManualGains,
  isRerendering,
}: MixerConsoleProps) {
  const hasUnsavedChanges = STEM_ORDER.some(
    (stem) => Math.abs((draftGains[stem] ?? 0) - (mix.gains_db[stem] ?? 0)) > 0.04
  );
  const differsFromAI = STEM_ORDER.some(
    (stem) => Math.abs((draftGains[stem] ?? 0) - (mix.ai_gains_db[stem] ?? 0)) > 0.04
  );

  return (
    <section className="rounded-xl border border-[#262d3b] bg-[#161a22] p-4 sm:p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Console Gain 4 Stem
          </h2>
          <p className="text-xs text-slate-400">
            Hasil prediksi model dapat disetel ulang secara manual tanpa inferensi ulang
          </p>
        </div>

        <div className="flex items-center gap-2">
          {differsFromAI && (
            <button
              type="button"
              disabled={isRerendering}
              onClick={onResetToAI}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#2f384a] bg-[#1c2230] px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500 hover:text-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset ke AI</span>
            </button>
          )}
          <button
            type="button"
            disabled={!hasUnsavedChanges || isRerendering}
            onClick={onApplyManualGains}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-md bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-sky-400 disabled:cursor-not-allowed disabled:bg-[#232a38] disabled:text-slate-500"
          >
            {isRerendering ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>Terapkan Fader</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {STEM_ORDER.map((stemKey) => {
          const meta = STEM_META[stemKey];
          const isActive = mix.active_mask[stemKey];
          const gainVal = draftGains[stemKey];
          const aiVal = mix.ai_gains_db[stemKey];
          const deltaFromAi = gainVal - aiVal;
          const loudnessMeasured = mix.loudness_measured_db[stemKey];
          const balancePred = mix.balance_pred_db?.[stemKey] ?? null;

          // Position of gain on [-18, +12] scale (0 dB sits at 60%)
          const zeroPct = 60;
          const clamped = Math.max(-18, Math.min(12, gainVal));
          const valuePct = ((clamped + 18) / 30) * 100;
          const barLeft = Math.min(zeroPct, valuePct);
          const barWidth = Math.abs(valuePct - zeroPct);

          return (
            <div
              key={stemKey}
              className="flex flex-col justify-between rounded-lg border border-[#2a3140] bg-[#11151d] p-3.5"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className={`h-2.5 w-2.5 rounded-full ${meta.dotClass}`} aria-hidden="true" />
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                      {meta.label}
                    </span>
                  </div>
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono-num text-[10px] font-medium ${
                      isActive
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-slate-700/60 text-slate-400"
                    }`}
                  >
                    {isActive ? "AKTIF" : "SILENT"}
                  </span>
                </div>

                <div className="mt-3 flex items-baseline justify-between">
                  <span
                    className={`font-mono-num text-xl font-semibold tracking-tight ${
                      !isActive
                        ? "text-slate-500"
                        : gainVal > 0.25
                          ? "text-sky-300"
                          : gainVal < -0.25
                            ? "text-amber-300"
                            : "text-slate-100"
                    }`}
                  >
                    {formatDb(gainVal)}
                  </span>
                  {Math.abs(deltaFromAi) > 0.04 && isActive && (
                    <span className="font-mono-num text-[11px] text-slate-400">
                      AI {formatDb(aiVal)}
                    </span>
                  )}
                </div>

                {/* Bi-directional dB meter centered at 0 dB */}
                <div className="relative mt-3 h-2 w-full overflow-hidden rounded-full bg-[#1e2432]">
                  <div
                    className="absolute top-0 bottom-0 w-px bg-slate-400/70"
                    style={{ left: `${zeroPct}%` }}
                    aria-hidden="true"
                  />
                  {isActive && (
                    <div
                      className={`absolute top-0 bottom-0 rounded-full transition-all ${
                        gainVal >= 0 ? "bg-sky-400" : "bg-amber-400"
                      }`}
                      style={{
                        left: `${barLeft}%`,
                        width: `${Math.max(barWidth, 1.5)}%`,
                      }}
                    />
                  )}
                </div>

                <div className="mt-1 flex justify-between font-mono-num text-[10px] text-slate-500">
                  <span>-18</span>
                  <span>0 dB</span>
                  <span>+12</span>
                </div>

                <input
                  type="range"
                  aria-label={`Fader gain ${meta.label} dalam dB`}
                  min={-18}
                  max={12}
                  step={0.1}
                  disabled={!isActive || isRerendering}
                  value={gainVal}
                  onChange={(e) => onDraftGainChange(stemKey, Number(e.target.value))}
                  className="studio-fader mt-2.5 w-full"
                />
              </div>

              <dl className="mt-3 space-y-1 border-t border-[#222836] pt-2.5 text-[11px]">
                <div className="flex items-center justify-between text-slate-400">
                  <dt>Loudness awal</dt>
                  <dd className="font-mono-num text-slate-200">
                    {loudnessMeasured.toFixed(1)} dBFS
                  </dd>
                </div>
                {balancePred !== null && (
                  <div className="flex items-center justify-between text-slate-400">
                    <dt>Target balance (r)</dt>
                    <dd className="font-mono-num text-slate-200">
                      {formatDb(balancePred)}
                    </dd>
                  </div>
                )}
              </dl>
            </div>
          );
        })}
      </div>
    </section>
  );
}
