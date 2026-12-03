import { useState } from "react";
import { AudioLines, Clock, Gauge, Plus, X } from "lucide-react";
import type { AnalysisMode, ManualInterval } from "../types/api";

interface SoundSettingsCardProps {
  enableLimiter: boolean;
  onEnableLimiterChange: (enabled: boolean) => void;
  targetPeakDbfs: number;
  onTargetPeakDbfsChange: (db: number) => void;
  analysisMode: AnalysisMode;
  onAnalysisModeChange: (mode: AnalysisMode) => void;
  manualIntervals: ManualInterval[];
  trackDurationSec: number;
  onManualIntervalsChange: (intervals: ManualInterval[]) => void;
  maxRenderDurationSec: number | null;
  onMaxRenderDurationChange: (sec: number | null) => void;
}

interface ToggleSwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
}

function CobaltToggle({ checked, onChange, label }: ToggleSwitchProps) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-7 w-12 shrink-0 cursor-pointer items-center rounded-full p-0.5 transition-colors duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1348d8]/40 dark:focus-visible:ring-[#60a5fa]/50 ${
        checked
          ? "bg-[#1348d8] dark:bg-[#3b82f6] dark:shadow-[0_0_14px_rgba(59,130,246,0.45)]"
          : "bg-[#0f172a]/16 dark:bg-white/16"
      }`}
    >
      <span
        className={`inline-block h-6 w-6 rounded-full bg-white shadow-sm transition-transform duration-200 ${
          checked ? "translate-x-5" : "translate-x-0"
        }`}
      />
    </button>
  );
}

function formatSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${r.toString().padStart(2, "0")}`;
}

function estimateWindowCount(spanSec: number): number {
  if (spanSec <= 8) return 1;
  const fullSteps = Math.floor((spanSec - 8) / 8) + 1;
  const lastStart = (fullSteps - 1) * 8;
  const tailTarget = spanSec - 8;
  return tailTarget - lastStart >= 2 ? fullSteps + 1 : fullSteps;
}

/** Find the best non-overlapping 8s start position inside the largest free gap. */
function findNextDisjointSegment(
  existing: ManualInterval[],
  safeMax: number,
  minSpan: number
): { startSec: number; endSec: number } {
  const sorted = [...existing].sort((a, b) => a.startSec - b.startSec);
  const gaps: Array<{ start: number; end: number }> = [];
  let cursor = 0;

  for (const seg of sorted) {
    if (seg.startSec > cursor) {
      gaps.push({ start: cursor, end: seg.startSec });
    }
    cursor = Math.max(cursor, seg.endSec);
  }
  if (cursor < safeMax) {
    gaps.push({ start: cursor, end: safeMax });
  }

  let bestGap: { start: number; end: number } | null = null;
  for (const g of gaps) {
    if (g.end - g.start >= minSpan) {
      if (!bestGap || g.end - g.start > bestGap.end - bestGap.start) {
        bestGap = g;
      }
    }
  }

  if (bestGap) {
    const gapLen = bestGap.end - bestGap.start;
    const startSec = Math.round(bestGap.start + Math.max(0, (gapLen - minSpan) / 2));
    const endSec = Math.min(bestGap.end, startSec + minSpan);
    return { startSec: Math.max(0, endSec - minSpan), endSec };
  }

  // Fallback if entire song is already covered
  const fallbackStart = Math.max(0, Math.min(safeMax - minSpan, Math.round(safeMax * 0.5)));
  return { startSec: fallbackStart, endSec: Math.min(safeMax, fallbackStart + minSpan) };
}

export function SoundSettingsCard({
  enableLimiter,
  onEnableLimiterChange,
  targetPeakDbfs,
  onTargetPeakDbfsChange,
  analysisMode,
  onAnalysisModeChange,
  manualIntervals,
  trackDurationSec,
  onManualIntervalsChange,
  maxRenderDurationSec,
  onMaxRenderDurationChange,
}: SoundSettingsCardProps) {
  const [selectedSegId, setSelectedSegId] = useState<string>(
    manualIntervals[0]?.id ?? "seg-1"
  );

  const isFullDuration = maxRenderDurationSec === null;
  const safeMax = Math.max(8, Math.round(trackDurationSec));
  const minSpan = Math.min(8, safeMax);

  const normalizedSegments: ManualInterval[] =
    manualIntervals.length > 0
      ? manualIntervals.map((seg) => {
          const s = Math.max(0, Math.min(Math.round(seg.startSec), safeMax - minSpan));
          const e = Math.max(s + minSpan, Math.min(Math.round(seg.endSec), safeMax));
          return { id: seg.id, startSec: s, endSec: e };
        })
      : [{ id: "seg-1", startSec: 0, endSec: Math.min(safeMax, Math.max(minSpan, 24)) }];

  const activeSegIndex = Math.max(
    0,
    normalizedSegments.findIndex((s) => s.id === selectedSegId)
  );
  const activeSeg = normalizedSegments[activeSegIndex] ?? normalizedSegments[0];

  const totalManualWindows = normalizedSegments.reduce(
    (sum, seg) => sum + estimateWindowCount(seg.endSec - seg.startSec),
    0
  );
  const activeSpan = Math.max(0, activeSeg.endSec - activeSeg.startSec);
  const activeWinCount = estimateWindowCount(activeSpan);
  const fullWinCount = estimateWindowCount(safeMax);

  const startPct = (activeSeg.startSec / safeMax) * 100;
  const endPct = (activeSeg.endSec / safeMax) * 100;

  function updateActiveSegment(nextStart: number, nextEnd: number) {
    const next = normalizedSegments.map((seg) =>
      seg.id === activeSeg.id
        ? { ...seg, startSec: nextStart, endSec: nextEnd }
        : seg
    );
    onManualIntervalsChange(next);
  }

  function handleAddSegment() {
    if (normalizedSegments.length >= 12) return;
    const { startSec, endSec } = findNextDisjointSegment(
      normalizedSegments,
      safeMax,
      minSpan
    );
    const newId = `seg-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`;
    onManualIntervalsChange([...normalizedSegments, { id: newId, startSec, endSec }]);
    setSelectedSegId(newId);
  }

  function handleRemoveSegment(id: string) {
    if (normalizedSegments.length <= 1) return;
    const remaining = normalizedSegments.filter((seg) => seg.id !== id);
    onManualIntervalsChange(remaining);
    if (activeSeg.id === id && remaining.length > 0) {
      setSelectedSegId(remaining[0].id);
    }
  }

  return (
    <section className="soft-card flex flex-1 flex-col rounded-[28px] p-5">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="eyebrow-label">Sound Settings</h2>
        <span className="meta-tracked">44.1 KHZ · PCM-16</span>
      </div>

      <div className="flex flex-1 flex-col justify-between gap-3">
        {/* Row 1: Safety Peak Limiter */}
        <div className="soft-row rounded-2xl px-4 py-3.5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/15 dark:bg-white/10 dark:text-[#93c5fd]">
                <Gauge className="h-[18px] w-[18px]" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-[13.5px] font-semibold text-[#111626] dark:text-white">
                  Safety Peak Limiter
                </p>
                <p className="meta-tracked mt-0.5 truncate">
                  Uniform Headroom · Bebas Clipping
                </p>
              </div>
            </div>
            <CobaltToggle
              checked={enableLimiter}
              onChange={onEnableLimiterChange}
              label="Aktifkan Safety Peak Limiter"
            />
          </div>

          {enableLimiter && (
            <div className="mt-3 flex items-center justify-between border-t border-[#0f172a]/8 pt-2.5 dark:border-white/12">
              <span className="meta-tracked">Target Ceiling</span>
              <div className="flex gap-1">
                {[-0.5, -1.0, -1.5, -2.0].map((val) => {
                  const active = Math.abs(targetPeakDbfs - val) < 0.05;
                  return (
                    <button
                      key={val}
                      type="button"
                      onClick={() => onTargetPeakDbfsChange(val)}
                      className={`cursor-pointer whitespace-nowrap rounded-full px-2.5 py-1 font-mono-num text-[11px] font-medium transition-colors ${
                        active
                          ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
                          : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
                      }`}
                    >
                      {val.toFixed(1)} dB
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Row 2: Analysis Window Mode (Auto, Full Sliding AST, Manual Multi-Segment) */}
        <div className="soft-row rounded-2xl px-4 py-3.5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/15 dark:bg-white/10 dark:text-[#93c5fd]">
                <AudioLines className="h-[18px] w-[18px]" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-[13.5px] font-semibold text-[#111626] dark:text-white">
                  Analysis Window
                </p>
                <p className="meta-tracked mt-0.5 truncate">
                  {analysisMode === "auto_active"
                    ? "Auto · 1 Segmen 8 Detik Paling Aktif"
                    : analysisMode === "full_sliding"
                      ? `Full Sliding AST · ~${fullWinCount} Jendela`
                      : normalizedSegments.length === 1
                        ? `Manual · ${formatSec(activeSeg.startSec)}–${formatSec(activeSeg.endSec)} (${totalManualWindows} Jendela)`
                        : `Manual · ${normalizedSegments.length} Segmen Terpisah (${totalManualWindows} Jendela)`}
                </p>
              </div>
            </div>
          </div>

          <div
            className="mt-3 grid grid-cols-3 gap-1.5 rounded-full bg-[#0f172a]/7 p-1 dark:border dark:border-white/12 dark:bg-white/8"
            role="radiogroup"
            aria-label="Mode jendela analisis"
          >
            {(
              [
                ["auto_active", "Auto"],
                ["full_sliding", "Full"],
                ["manual", "Manual"],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={analysisMode === mode}
                onClick={() => onAnalysisModeChange(mode)}
                className={`cursor-pointer rounded-full py-1.5 text-[11px] font-semibold tracking-[0.1em] uppercase transition-all ${
                  analysisMode === mode
                    ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_14px_rgba(59,130,246,0.45)]"
                    : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {analysisMode === "manual" && (
            <div className="mt-3 space-y-3 border-t border-[#0f172a]/8 pt-3 dark:border-white/12">
              {/* Active segment readout */}
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono-num font-semibold text-[#1348d8] dark:text-[#93c5fd]">
                  {normalizedSegments.length > 1
                    ? `Segmen #${activeSegIndex + 1} · `
                    : ""}
                  {formatSec(activeSeg.startSec)} – {formatSec(activeSeg.endSec)}
                </span>
                <span className="font-mono-num text-[#4b556b] dark:text-blue-100/70">
                  {activeSpan}s · {activeWinCount} jendela
                  {normalizedSegments.length > 1
                    ? ` (Total ${totalManualWindows})`
                    : ""}
                </span>
              </div>

              {/* Unified multi-segment timeline + dual-thumb slider for active segment */}
              <div className="relative h-7 select-none">
                {/* Base rail */}
                <div className="pointer-events-none absolute top-1/2 right-0 left-0 h-1.5 -translate-y-1/2 rounded-full bg-[#0f172a]/14 dark:bg-white/18" />

                {/* Background bars for other disjoint segments */}
                {normalizedSegments.map((seg) => {
                  if (seg.id === activeSeg.id) return null;
                  const sPct = (seg.startSec / safeMax) * 100;
                  const ePct = (seg.endSec / safeMax) * 100;
                  return (
                    <button
                      key={seg.id}
                      type="button"
                      onClick={() => setSelectedSegId(seg.id)}
                      title={`Pilih segmen ${formatSec(seg.startSec)}–${formatSec(seg.endSec)}`}
                      className="absolute top-1/2 z-[2] h-2 -translate-y-1/2 cursor-pointer rounded-full bg-[#1348d8]/35 transition-colors hover:bg-[#1348d8]/65 dark:bg-[#93c5fd]/45 dark:hover:bg-[#93c5fd]/75"
                      style={{
                        left: `${sPct}%`,
                        width: `${Math.max(2, ePct - sPct)}%`,
                      }}
                    />
                  );
                })}

                {/* Active cobalt interval highlight */}
                <div
                  className="pointer-events-none absolute top-1/2 z-[2] h-1.5 -translate-y-1/2 rounded-full bg-[#1348d8] dark:bg-[#60a5fa] dark:shadow-[0_0_10px_rgba(96,165,250,0.65)]"
                  style={{
                    left: `${startPct}%`,
                    width: `${Math.max(2, endPct - startPct)}%`,
                  }}
                />

                {/* Start thumb */}
                <input
                  type="range"
                  aria-label="Detik mulai segmen analisis aktif"
                  min={0}
                  max={safeMax}
                  step={1}
                  value={activeSeg.startSec}
                  onChange={(e) => {
                    const nextStart = Math.min(
                      Number(e.target.value),
                      activeSeg.endSec - minSpan
                    );
                    updateActiveSegment(Math.max(0, nextStart), activeSeg.endSec);
                  }}
                  className="dual-range-input pointer-events-none absolute inset-0 h-full w-full appearance-none bg-transparent"
                  style={{ zIndex: activeSeg.startSec > safeMax - 20 ? 5 : 3 }}
                />

                {/* End thumb */}
                <input
                  type="range"
                  aria-label="Detik akhir segmen analisis aktif"
                  min={0}
                  max={safeMax}
                  step={1}
                  value={activeSeg.endSec}
                  onChange={(e) => {
                    const nextEnd = Math.max(
                      Number(e.target.value),
                      activeSeg.startSec + minSpan
                    );
                    updateActiveSegment(activeSeg.startSec, Math.min(safeMax, nextEnd));
                  }}
                  className="dual-range-input pointer-events-none absolute inset-0 h-full w-full appearance-none bg-transparent"
                  style={{ zIndex: 4 }}
                />
              </div>

              <div className="flex items-center justify-between font-mono-num text-[10px] text-[#59647d] dark:text-blue-200/55">
                <span>0:00</span>
                <span>Durasi Lagu {formatSec(safeMax)}</span>
              </div>

              {/* Disjoint segment pills + Add Segment button */}
              <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                {normalizedSegments.map((seg, idx) => {
                  const isActive = seg.id === activeSeg.id;
                  return (
                    <div
                      key={seg.id}
                      className={`inline-flex items-center rounded-full text-[10.5px] font-medium transition-colors ${
                        isActive
                          ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
                          : "bg-[#0f172a]/7 text-[#333c52] hover:bg-[#0f172a]/12 dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => setSelectedSegId(seg.id)}
                        className="cursor-pointer py-1 pr-2 pl-2.5 font-mono-num"
                      >
                        {idx + 1} · {formatSec(seg.startSec)}–{formatSec(seg.endSec)}
                      </button>
                      {normalizedSegments.length > 1 && (
                        <button
                          type="button"
                          onClick={() => handleRemoveSegment(seg.id)}
                          aria-label={`Hapus segmen ${idx + 1}`}
                          className={`mr-1 flex h-4 w-4 cursor-pointer items-center justify-center rounded-full transition-colors ${
                            isActive
                              ? "text-white/80 hover:bg-white/25 hover:text-white"
                              : "text-[#59647d] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:text-blue-200/70 dark:hover:bg-white/20 dark:hover:text-white"
                          }`}
                        >
                          <X className="h-2.5 w-2.5" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  );
                })}

                <button
                  type="button"
                  disabled={normalizedSegments.length >= 12 || safeMax <= minSpan}
                  onClick={handleAddSegment}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-dashed border-[#1348d8]/45 bg-[#1348d8]/8 px-2.5 py-1 text-[10.5px] font-semibold text-[#1348d8] transition-colors hover:border-[#1348d8] hover:bg-[#1348d8]/15 disabled:cursor-not-allowed disabled:opacity-40 dark:border-[#93c5fd]/45 dark:bg-[#3b82f6]/15 dark:text-[#93c5fd] dark:hover:border-[#93c5fd] dark:hover:bg-[#3b82f6]/28 dark:hover:text-white"
                >
                  <Plus className="h-3 w-3" aria-hidden="true" />
                  <span>Tambah Segmen</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Row 3: Full Track Render vs Preview */}
        <div className="soft-row rounded-2xl px-4 py-3.5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/15 dark:bg-white/10 dark:text-[#93c5fd]">
                <Clock className="h-[18px] w-[18px]" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-[13.5px] font-semibold text-[#111626] dark:text-white">
                  Full-Length Render
                </p>
                <p className="meta-tracked mt-0.5 truncate">
                  {isFullDuration
                    ? "Render Seluruh Durasi Lagu"
                    : `Preview Cepat · ${maxRenderDurationSec} Detik`}
                </p>
              </div>
            </div>
            <CobaltToggle
              checked={isFullDuration}
              onChange={(on) => onMaxRenderDurationChange(on ? null : 30)}
              label="Render durasi penuh lagu"
            />
          </div>

          {!isFullDuration && (
            <div className="mt-3 flex items-center justify-between border-t border-[#0f172a]/8 pt-2.5 dark:border-white/12">
              <span className="meta-tracked">Durasi Preview</span>
              <div className="flex gap-1">
                {[16, 30, 60].map((sec) => (
                  <button
                    key={sec}
                    type="button"
                    onClick={() => onMaxRenderDurationChange(sec)}
                    className={`cursor-pointer rounded-full px-2.5 py-0.5 font-mono-num text-[11px] font-medium transition-colors ${
                      maxRenderDurationSec === sec
                        ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
                        : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
                    }`}
                  >
                    {sec}s
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
