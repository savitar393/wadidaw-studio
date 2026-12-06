import { useEffect, useRef, useState } from "react";
import { AudioLines, Check, ChevronDown, Clock, Gauge, MoveHorizontal, Plus, SlidersHorizontal, X } from "lucide-react";
import { PAN_MODE_LABELS, type AnalysisMode, type ManualInterval, type ModelInfo, type PanMode } from "../types/api";

interface SoundSettingsCardProps {
  enableLimiter: boolean;
  onEnableLimiterChange: (enabled: boolean) => void;
  targetPeakDbfs: number;
  onTargetPeakDbfsChange: (db: number) => void;
  enableEq: boolean;
  onEnableEqChange: (enabled: boolean) => void;
  eqModels: ModelInfo[];
  selectedEqModelId: string;
  onSelectEqModel: (id: string) => void;
  eqAutoToneGamma: number;
  onEqAutoToneGammaChange: (gamma: number) => void;
  enablePan: boolean;
  onEnablePanChange: (enabled: boolean) => void;
  panModels: ModelInfo[];
  panModelId: string;
  onPanModelChange: (id: string) => void;
  panMode: PanMode;
  onPanModeChange: (mode: PanMode) => void;
  analysisMode: AnalysisMode;
  onAnalysisModeChange: (mode: AnalysisMode) => void;
  manualIntervals: ManualInterval[];
  trackDurationSec: number;
  onManualIntervalsChange: (intervals: ManualInterval[]) => void;
  maxRenderDurationSec: number | null;
  onMaxRenderDurationChange: (sec: number | null) => void;
  previewRange: { startSec: number; endSec: number } | null;
  onPreviewRangeChange: (range: { startSec: number; endSec: number } | null) => void;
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

interface IntervalRangeSliderProps {
  startSec: number;
  endSec: number;
  safeMax: number;
  minSpan: number;
  onChange: (nextStart: number, nextEnd: number) => void;
  otherSegments?: ManualInterval[];
  onSelectOtherSegment?: (id: string) => void;
  startAriaLabel: string;
  endAriaLabel: string;
  intervalAriaLabel: string;
}

function IntervalRangeSlider({
  startSec,
  endSec,
  safeMax,
  minSpan,
  onChange,
  otherSegments,
  onSelectOtherSegment,
  startAriaLabel,
  endAriaLabel,
  intervalAriaLabel,
}: IntervalRangeSliderProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{
    startX: number;
    origStart: number;
    origEnd: number;
    trackWidth: number;
  } | null>(null);

  const span = Math.max(minSpan, endSec - startSec);
  const startPct = (startSec / safeMax) * 100;
  const endPct = (endSec / safeMax) * 100;

  return (
    <>
      <div ref={trackRef} className="relative h-7 select-none">
        {/* Base rail */}
        <div className="pointer-events-none absolute top-1/2 right-0 left-0 h-1.5 -translate-y-1/2 rounded-full bg-[#0f172a]/14 dark:bg-white/18" />

        {/* Optional background bars for other disjoint segments */}
        {otherSegments?.map((seg) => {
          const sPct = (seg.startSec / safeMax) * 100;
          const ePct = (seg.endSec / safeMax) * 100;
          return (
            <button
              key={seg.id}
              type="button"
              onClick={() => onSelectOtherSegment?.(seg.id)}
              aria-label={`Pilih segmen ${formatSec(seg.startSec)}–${formatSec(seg.endSec)}`}
              className="absolute top-1/2 z-[2] h-2 -translate-y-1/2 cursor-pointer rounded-full bg-[#1348d8]/35 transition-colors hover:bg-[#1348d8]/65 dark:bg-[#93c5fd]/45 dark:hover:bg-[#93c5fd]/75"
              style={{
                left: `${sPct}%`,
                width: `${Math.max(2, ePct - sPct)}%`,
              }}
            />
          );
        })}

        {/* Draggable whole-interval cobalt bar */}
        <div
          role="slider"
          tabIndex={0}
          aria-label={intervalAriaLabel}
          aria-valuemin={0}
          aria-valuemax={Math.max(0, safeMax - span)}
          aria-valuenow={startSec}
          aria-valuetext={`${formatSec(startSec)} – ${formatSec(endSec)}`}
          data-tip="Seret untuk geser seluruh interval"
          onPointerDown={(e) => {
            if (!trackRef.current || span >= safeMax) return;
            e.preventDefault();
            e.currentTarget.setPointerCapture(e.pointerId);
            dragRef.current = {
              startX: e.clientX,
              origStart: startSec,
              origEnd: endSec,
              trackWidth: Math.max(1, trackRef.current.getBoundingClientRect().width),
            };
          }}
          onPointerMove={(e) => {
            const d = dragRef.current;
            if (!d) return;
            const deltaSec = Math.round(((e.clientX - d.startX) / d.trackWidth) * safeMax);
            const segSpan = d.origEnd - d.origStart;
            const nextStart = Math.max(0, Math.min(safeMax - segSpan, d.origStart + deltaSec));
            onChange(nextStart, nextStart + segSpan);
          }}
          onPointerUp={(e) => {
            if (dragRef.current) {
              dragRef.current = null;
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                e.currentTarget.releasePointerCapture(e.pointerId);
              }
            }
          }}
          onPointerCancel={() => {
            dragRef.current = null;
          }}
          onKeyDown={(e) => {
            const step = e.shiftKey ? 5 : 1;
            if (e.key === "ArrowLeft") {
              e.preventDefault();
              const nextStart = Math.max(0, startSec - step);
              onChange(nextStart, nextStart + span);
            } else if (e.key === "ArrowRight") {
              e.preventDefault();
              const nextStart = Math.min(safeMax - span, startSec + step);
              onChange(nextStart, nextStart + span);
            }
          }}
          className="group absolute top-1/2 z-[3] flex h-6 -translate-y-1/2 cursor-grab touch-none items-center active:cursor-grabbing focus:outline-none"
          style={{
            left: `${startPct}%`,
            width: `${Math.max(2, endPct - startPct)}%`,
          }}
        >
          <div className="h-2 w-full rounded-full bg-[#1348d8] transition-all group-hover:h-2.5 group-active:h-2.5 dark:bg-[#60a5fa] dark:shadow-[0_0_10px_rgba(96,165,250,0.65)]" />
        </div>

        {/* Start thumb */}
        <input
          type="range"
          aria-label={startAriaLabel}
          min={0}
          max={safeMax}
          step={1}
          value={startSec}
          onChange={(e) => {
            const nextStart = Math.min(Number(e.target.value), endSec - minSpan);
            onChange(Math.max(0, nextStart), endSec);
          }}
          className="dual-range-input pointer-events-none absolute inset-0 h-full w-full appearance-none bg-transparent"
          style={{ zIndex: startSec > safeMax - 20 ? 5 : 4 }}
        />

        {/* End thumb */}
        <input
          type="range"
          aria-label={endAriaLabel}
          min={0}
          max={safeMax}
          step={1}
          value={endSec}
          onChange={(e) => {
            const nextEnd = Math.max(Number(e.target.value), startSec + minSpan);
            onChange(startSec, Math.min(safeMax, nextEnd));
          }}
          className="dual-range-input pointer-events-none absolute inset-0 h-full w-full appearance-none bg-transparent"
          style={{ zIndex: startSec > safeMax - 20 ? 4 : 5 }}
        />
      </div>

      <div className="flex items-center justify-between font-mono-num text-[10px] text-[#59647d] dark:text-blue-200/55">
        <span>0:00</span>
        <span>{formatSec(safeMax)}</span>
      </div>
    </>
  );
}

function settingPillClass(selected: boolean): string {
  return `cursor-pointer whitespace-nowrap rounded-full px-2.5 py-1 text-[11px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1348d8] disabled:cursor-not-allowed ${
    selected
      ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
      : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
  }`;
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
  enableEq,
  onEnableEqChange,
  eqModels,
  selectedEqModelId,
  onSelectEqModel,
  eqAutoToneGamma,
  onEqAutoToneGammaChange,
  enablePan,
  onEnablePanChange,
  panModels,
  panModelId,
  onPanModelChange,
  panMode,
  onPanModeChange,
  analysisMode,
  onAnalysisModeChange,
  manualIntervals,
  trackDurationSec,
  onManualIntervalsChange,
  maxRenderDurationSec,
  onMaxRenderDurationChange,
  previewRange,
  onPreviewRangeChange,
}: SoundSettingsCardProps) {
  const [selectedSegId, setSelectedSegId] = useState<string>(
    manualIntervals[0]?.id ?? "seg-1"
  );
  const [eqMenuOpen, setEqMenuOpen] = useState(false);
  const [panMenuOpen, setPanMenuOpen] = useState(false);
  const [manualEditorOpen, setManualEditorOpen] = useState(false);
  const [previewEditorOpen, setPreviewEditorOpen] = useState(false);
  const eqMenuRef = useRef<HTMLDivElement | null>(null);
  const panMenuRef = useRef<HTMLDivElement | null>(null);
  const manualEditorRef = useRef<HTMLDivElement | null>(null);
  const previewEditorRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!enableEq && eqMenuOpen) {
      setEqMenuOpen(false);
    }
  }, [enableEq, eqMenuOpen]);

  useEffect(() => {
    if (!enablePan && panMenuOpen) {
      setPanMenuOpen(false);
    }
  }, [enablePan, panMenuOpen]);

  useEffect(() => {
    if (analysisMode !== "manual" && manualEditorOpen) {
      setManualEditorOpen(false);
    }
  }, [analysisMode, manualEditorOpen]);

  useEffect(() => {
    if ((maxRenderDurationSec === null || previewRange === null) && previewEditorOpen) {
      setPreviewEditorOpen(false);
    }
  }, [maxRenderDurationSec, previewRange, previewEditorOpen]);

  useEffect(() => {
    if (!eqMenuOpen && !panMenuOpen && !manualEditorOpen && !previewEditorOpen) return;
    function onDocClick(e: MouseEvent) {
      const target = e.target as Node;
      if (eqMenuOpen && eqMenuRef.current && !eqMenuRef.current.contains(target)) {
        setEqMenuOpen(false);
      }
      if (panMenuOpen && panMenuRef.current && !panMenuRef.current.contains(target)) {
        setPanMenuOpen(false);
      }
      if (
        manualEditorOpen &&
        manualEditorRef.current &&
        !manualEditorRef.current.contains(target)
      ) {
        setManualEditorOpen(false);
      }
      if (
        previewEditorOpen &&
        previewEditorRef.current &&
        !previewEditorRef.current.contains(target)
      ) {
        setPreviewEditorOpen(false);
      }
    }
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setEqMenuOpen(false);
        setPanMenuOpen(false);
        setManualEditorOpen(false);
        setPreviewEditorOpen(false);
      }
    }
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [eqMenuOpen, panMenuOpen, manualEditorOpen, previewEditorOpen]);

  const activeEqModel =
    eqModels.find((m) => m.id === selectedEqModelId) ?? eqModels[0] ?? null;
  const activeEqShortName = activeEqModel
    ? activeEqModel.label.replace(" + IndoBERT", "")
    : "Spectral-CNN";
  const panOptions: Array<Pick<ModelInfo, "id" | "label" | "is_default" | "kind">> =
    panModels.length > 0
      ? panModels
      : [{ id: "dsp", label: "DSP", is_default: true, kind: "pan_rule" }];
  const activePanModel =
    panOptions.find((model) => model.id === panModelId) ?? panOptions[0];
  const panModelLabel = activePanModel.label;
  const activePanShortName = panModelLabel.replace(" + IndoBERT", "");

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

  const normalizedPreview = previewRange
    ? (() => {
        const s = Math.max(0, Math.min(Math.round(previewRange.startSec), safeMax - minSpan));
        const e = Math.max(s + minSpan, Math.min(Math.round(previewRange.endSec), safeMax));
        return { startSec: s, endSec: e };
      })()
    : null;
  const previewSpan = normalizedPreview
    ? Math.max(minSpan, normalizedPreview.endSec - normalizedPreview.startSec)
    : maxRenderDurationSec ?? 30;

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

          <div
            aria-disabled={!enableLimiter}
            className={`mt-3 flex items-center justify-between border-t border-[#0f172a]/8 pt-2.5 transition-opacity duration-200 dark:border-white/12 ${
              enableLimiter ? "opacity-100" : "pointer-events-none select-none opacity-40"
            }`}
          >
            <span className="meta-tracked">Target Ceiling</span>
            <div className="flex gap-1">
              {[-0.5, -1.0, -1.5, -2.0].map((val) => {
                const active = Math.abs(targetPeakDbfs - val) < 0.05;
                return (
                  <button
                    key={val}
                    type="button"
                    disabled={!enableLimiter}
                    onClick={() => onTargetPeakDbfsChange(val)}
                    className={`cursor-pointer whitespace-nowrap rounded-full px-2.5 py-1 font-mono-num text-[11px] font-medium transition-colors disabled:cursor-not-allowed ${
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
        </div>

        {/* Row 2: Text-Guided 3-Band EQ (Stage 2) */}
        <div className="soft-row rounded-2xl px-4 py-3.5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/15 dark:bg-white/10 dark:text-[#93c5fd]">
                <SlidersHorizontal className="h-[18px] w-[18px]" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-[13.5px] font-semibold text-[#111626] dark:text-white">
                  3-Band EQ
                </p>
                <p className="meta-tracked mt-0.5 truncate">
                  {enableEq
                    ? `${eqAutoToneGamma > 0.01 ? "Auto-Tone + Prompt" : "Prompt-Only"} · ${activeEqShortName}`
                    : "Bypass · Gain Staging Saja"}
                </p>
              </div>
            </div>
            <CobaltToggle
              checked={enableEq}
              onChange={onEnableEqChange}
              label="Aktifkan Text-Guided 3-Band EQ"
            />
          </div>

          <div
            aria-disabled={!enableEq}
            className={`mt-3 space-y-2.5 border-t border-[#0f172a]/8 pt-2.5 transition-opacity duration-200 dark:border-white/12 ${
              enableEq ? "opacity-100" : "pointer-events-none select-none opacity-40"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="meta-tracked">Mode EQ</span>
              <div className="flex gap-1">
                {(
                  [
                    [0.4, "Auto-Tone"],
                    [0.0, "Prompt-Only"],
                  ] as const
                ).map(([gammaVal, label]) => {
                  const active = Math.abs(eqAutoToneGamma - gammaVal) < 0.05;
                  return (
                    <button
                      key={label}
                      type="button"
                      disabled={!enableEq}
                      onClick={() => onEqAutoToneGammaChange(gammaVal)}
                      className={`cursor-pointer whitespace-nowrap rounded-full px-2.5 py-1 text-[11px] font-medium transition-colors disabled:cursor-not-allowed ${
                        active
                          ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
                          : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="meta-tracked">Model EQ</span>
              <div ref={eqMenuRef} className="relative">
                <button
                  type="button"
                  disabled={!enableEq}
                  onClick={() => {
                    setEqMenuOpen((prev) => !prev);
                    setPanMenuOpen(false);
                  }}
                  aria-expanded={eqMenuOpen}
                  aria-haspopup="listbox"
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#0f172a]/7 px-2.5 py-1 text-[11px] font-semibold text-[#111626] transition-colors hover:bg-[#0f172a]/12 disabled:cursor-not-allowed dark:bg-white/10 dark:text-white dark:hover:bg-white/18"
                >
                  <span className="max-w-[165px] truncate">
                    {activeEqModel?.label ?? "Spectral-CNN + IndoBERT"}
                  </span>
                  <ChevronDown
                    className={`h-3 w-3 shrink-0 transition-transform duration-150 ${
                      eqMenuOpen ? "rotate-180" : ""
                    }`}
                    aria-hidden="true"
                  />
                </button>

                {enableEq && eqMenuOpen && eqModels.length > 0 && (
                  <div
                    role="listbox"
                    aria-label="Pilih model 3-Band EQ"
                    className="glass-popover animate-popover-enter absolute right-0 bottom-full z-40 mb-2 w-60 rounded-2xl p-1.5"
                  >
                    <p className="px-2.5 pt-1 pb-1.5 text-[10px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/65">
                      Model 3-Band EQ
                    </p>
                    <div className="space-y-0.5">
                      {eqModels.map((m) => {
                        const selected = m.id === (activeEqModel?.id ?? selectedEqModelId);
                        const isBest = m.is_default && m.kind === "eq_probe";
                        return (
                          <button
                            key={m.id}
                            type="button"
                            role="option"
                            aria-selected={selected}
                            onClick={() => {
                              onSelectEqModel(m.id);
                              setEqMenuOpen(false);
                            }}
                            className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left transition-colors ${
                              selected
                                ? "bg-[#1348d8]/10 text-[#1348d8] dark:bg-[#3b82f6]/25 dark:text-white"
                                : "text-[#111626] hover:bg-[#0f172a]/6 dark:text-blue-50 dark:hover:bg-white/10"
                            }`}
                          >
                            <div className="min-w-0">
                              <p className="truncate text-[12px] font-semibold">{m.label}</p>
                              {isBest && (
                                <p className="text-[10px] font-medium text-[#59647d] dark:text-blue-200/70">
                                  Current Best EQ Model
                                </p>
                              )}
                            </div>
                            {selected && (
                              <Check
                                className="h-3.5 w-3.5 shrink-0 text-[#1348d8] dark:text-[#93c5fd]"
                                aria-hidden="true"
                              />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Row 3: Stereo Panning & Width (Stage 3, aligned with 3-Band EQ) */}
        <div className="soft-row rounded-2xl px-4 py-3.5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex min-w-0 items-center gap-3.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/15 dark:bg-white/10 dark:text-[#93c5fd]">
                <MoveHorizontal className="h-[18px] w-[18px]" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <p className="text-[13.5px] font-semibold text-[#111626] dark:text-white">
                  Panning &amp; Width
                </p>
                <p className="meta-tracked mt-0.5 truncate">
                  {enablePan
                    ? `${PAN_MODE_LABELS[panMode]} · ${activePanShortName}`
                    : "Bypass · Stereo Asli"}
                </p>
              </div>
            </div>
            <CobaltToggle
              checked={enablePan}
              onChange={onEnablePanChange}
              label="Aktifkan Panning & Width"
            />
          </div>

          <div
            aria-disabled={!enablePan}
            className={`mt-3 space-y-2.5 border-t border-[#0f172a]/8 pt-2.5 transition-opacity duration-200 dark:border-white/12 ${
              enablePan ? "opacity-100" : "pointer-events-none select-none opacity-40"
            }`}
          >
            <div
              role="group"
              aria-label="Mode panning"
              className="flex items-center justify-between gap-2"
            >
              <span className="meta-tracked">Mode Pan</span>
              <div className="flex gap-1">
                {(["auto_balance", "prompt_only"] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    disabled={!enablePan}
                    aria-pressed={panMode === mode}
                    className={settingPillClass(panMode === mode)}
                    onClick={() => onPanModeChange(mode)}
                  >
                    {PAN_MODE_LABELS[mode]}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span className="meta-tracked">Model Pan</span>
              <div ref={panMenuRef} className="relative">
                <button
                  type="button"
                  disabled={!enablePan}
                  onClick={() => {
                    setPanMenuOpen((prev) => !prev);
                    setEqMenuOpen(false);
                  }}
                  aria-expanded={panMenuOpen}
                  aria-haspopup="listbox"
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#0f172a]/7 px-2.5 py-1 text-[11px] font-semibold text-[#111626] transition-colors hover:bg-[#0f172a]/12 disabled:cursor-not-allowed dark:bg-white/10 dark:text-white dark:hover:bg-white/18"
                >
                  <span className="max-w-[165px] truncate">{panModelLabel}</span>
                  <ChevronDown
                    className={`h-3 w-3 shrink-0 transition-transform duration-150 ${
                      panMenuOpen ? "rotate-180" : ""
                    }`}
                    aria-hidden="true"
                  />
                </button>

                {enablePan && panMenuOpen && panOptions.length > 0 && (
                  <div
                    role="listbox"
                    aria-label="Pilih model Panning & Width"
                    className="glass-popover animate-popover-enter absolute right-0 bottom-full z-40 mb-2 w-60 rounded-2xl p-1.5"
                  >
                    <p className="px-2.5 pt-1 pb-1.5 text-[10px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/65">
                      Model Panning &amp; Width
                    </p>
                    <div className="space-y-0.5">
                      {panOptions.map((m) => {
                        const selected = m.id === activePanModel.id;
                        return (
                          <button
                            key={m.id}
                            type="button"
                            role="option"
                            aria-selected={selected}
                            onClick={() => {
                              onPanModelChange(m.id);
                              setPanMenuOpen(false);
                            }}
                            className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl px-2.5 py-2 text-left transition-colors ${
                              selected
                                ? "bg-[#1348d8]/10 text-[#1348d8] dark:bg-[#3b82f6]/25 dark:text-white"
                                : "text-[#111626] hover:bg-[#0f172a]/6 dark:text-blue-50 dark:hover:bg-white/10"
                            }`}
                          >
                            <div className="min-w-0">
                              <p className="truncate text-[12px] font-semibold">{m.label}</p>
                              {m.is_default && (
                                <p className="text-[10px] font-medium text-[#59647d] dark:text-blue-200/70">
                                  Default Panning Model
                                </p>
                              )}
                            </div>
                            {selected && (
                              <Check
                                className="h-3.5 w-3.5 shrink-0 text-[#1348d8] dark:text-[#93c5fd]"
                                aria-hidden="true"
                              />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Analysis Window Mode */}
        <div ref={manualEditorRef} className="soft-row relative rounded-2xl px-4 py-3.5">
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

            {analysisMode === "manual" && (
              <button
                type="button"
                onClick={() => setManualEditorOpen((prev) => !prev)}
                aria-expanded={manualEditorOpen}
                className={`shrink-0 cursor-pointer rounded-full px-2.5 py-1 text-[10.5px] font-semibold transition-colors ${
                  manualEditorOpen
                    ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6]"
                    : "bg-[#1348d8]/10 text-[#1348d8] hover:bg-[#1348d8]/18 dark:bg-[#3b82f6]/20 dark:text-[#93c5fd] dark:hover:bg-[#3b82f6]/35"
                }`}
              >
                {manualEditorOpen ? "Tutup" : "Atur Segmen"}
              </button>
            )}
          </div>

          {(() => {
            const modes = [
              ["auto_active", "Auto"],
              ["full_sliding", "Full"],
              ["manual", "Manual"],
            ] as const;
            const activeModeIdx = Math.max(
              0,
              modes.findIndex(([m]) => m === analysisMode)
            );
            return (
              <div
                className="relative mt-3 grid grid-cols-3 rounded-full bg-[#0f172a]/7 p-1 dark:border dark:border-white/12 dark:bg-white/8"
                role="radiogroup"
                aria-label="Mode jendela analisis"
              >
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute top-1 bottom-1 left-1 rounded-full bg-[#1348d8] shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-[#3b82f6] dark:shadow-[0_0_14px_rgba(59,130,246,0.45)]"
                  style={{
                    width: "calc((100% - 8px) / 3)",
                    transform: `translateX(${activeModeIdx * 100}%)`,
                  }}
                />
                {modes.map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    role="radio"
                    aria-checked={analysisMode === mode}
                    onClick={() => {
                      if (mode === "manual") {
                        if (analysisMode === "manual") {
                          setManualEditorOpen((prev) => !prev);
                        } else {
                          onAnalysisModeChange("manual");
                          setManualEditorOpen(true);
                        }
                      } else {
                        setManualEditorOpen(false);
                        onAnalysisModeChange(mode);
                      }
                    }}
                    className={`relative z-10 cursor-pointer select-none rounded-full py-1.5 text-[11px] font-semibold tracking-[0.1em] uppercase transition-colors duration-250 ${
                      analysisMode === mode
                        ? "text-white"
                        : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            );
          })()}

          {analysisMode === "manual" && manualEditorOpen && (
            <div
              role="dialog"
              aria-label="Editor segmen analisis manual"
              className="glass-popover animate-popover-enter absolute right-0 bottom-full left-0 z-40 mb-2 space-y-3 rounded-2xl p-3.5"
            >
              <div className="flex items-center justify-between gap-2 border-b border-[#0f172a]/8 pb-2 dark:border-white/12">
                <span className="text-[10.5px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/75">
                  Segmen Analisis Manual
                </span>
                <button
                  type="button"
                  onClick={() => setManualEditorOpen(false)}
                  aria-label="Tutup editor segmen"
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-[#0f172a]/7 px-2.5 py-0.5 text-[10.5px] font-semibold text-[#111626] transition-colors hover:bg-[#0f172a]/12 dark:bg-white/12 dark:text-white dark:hover:bg-white/20"
                >
                  <span>Selesai</span>
                </button>
              </div>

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

              {/* Unified multi-segment timeline + dual-thumb & draggable whole-interval slider */}
              <IntervalRangeSlider
                startSec={activeSeg.startSec}
                endSec={activeSeg.endSec}
                safeMax={safeMax}
                minSpan={minSpan}
                onChange={updateActiveSegment}
                otherSegments={normalizedSegments.filter((seg) => seg.id !== activeSeg.id)}
                onSelectOtherSegment={setSelectedSegId}
                startAriaLabel="Detik mulai segmen analisis aktif"
                endAriaLabel="Detik akhir segmen analisis aktif"
                intervalAriaLabel="Geser seluruh segmen analisis aktif"
              />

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

        {/* Row 4: Full Track Render vs Preview */}
        <div ref={previewEditorRef} className="soft-row relative rounded-2xl px-4 py-3.5">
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
                    : normalizedPreview
                      ? `Preview Manual · ${formatSec(normalizedPreview.startSec)}–${formatSec(normalizedPreview.endSec)} (${previewSpan}s)`
                      : `Preview Cepat · ${maxRenderDurationSec} Detik`}
                </p>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {!isFullDuration && normalizedPreview && (
                <button
                  type="button"
                  onClick={() => setPreviewEditorOpen((prev) => !prev)}
                  aria-expanded={previewEditorOpen}
                  className={`shrink-0 cursor-pointer rounded-full px-2.5 py-1 text-[10.5px] font-semibold transition-colors ${
                    previewEditorOpen
                      ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6]"
                      : "bg-[#1348d8]/10 text-[#1348d8] hover:bg-[#1348d8]/18 dark:bg-[#3b82f6]/20 dark:text-[#93c5fd] dark:hover:bg-[#3b82f6]/35"
                  }`}
                >
                  {previewEditorOpen ? "Tutup" : "Atur Rentang"}
                </button>
              )}
              <CobaltToggle
                checked={isFullDuration}
                onChange={(on) => {
                  if (on) {
                    setPreviewEditorOpen(false);
                    onPreviewRangeChange(null);
                    onMaxRenderDurationChange(null);
                  } else {
                    onMaxRenderDurationChange(30);
                  }
                }}
                label="Render durasi penuh lagu"
              />
            </div>
          </div>

          <div
            aria-disabled={isFullDuration}
            className={`mt-3 flex items-center justify-between gap-2 border-t border-[#0f172a]/8 pt-2.5 transition-opacity duration-200 dark:border-white/12 ${
              !isFullDuration
                ? "opacity-100"
                : "pointer-events-none select-none opacity-40"
            }`}
          >
            <span className="meta-tracked">Durasi Preview</span>
            <div className="flex flex-wrap gap-1">
              {[16, 30, 60].map((sec) => {
                const active = !normalizedPreview && maxRenderDurationSec === sec;
                return (
                  <button
                    key={sec}
                    type="button"
                    disabled={isFullDuration}
                    onClick={() => {
                      setPreviewEditorOpen(false);
                      onPreviewRangeChange(null);
                      onMaxRenderDurationChange(sec);
                    }}
                    className={`cursor-pointer rounded-full px-2.5 py-0.5 font-mono-num text-[11px] font-medium transition-colors disabled:cursor-not-allowed ${
                      active
                        ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
                        : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
                    }`}
                  >
                    {sec}s
                  </button>
                );
              })}
              <button
                type="button"
                disabled={isFullDuration}
                aria-expanded={previewEditorOpen}
                onClick={() => {
                  if (!normalizedPreview) {
                    const defaultEnd = Math.min(safeMax, Math.max(minSpan, maxRenderDurationSec ?? 30));
                    onPreviewRangeChange({ startSec: 0, endSec: defaultEnd });
                    onMaxRenderDurationChange(defaultEnd);
                    setPreviewEditorOpen(true);
                  } else {
                    setPreviewEditorOpen((prev) => !prev);
                  }
                }}
                className={`cursor-pointer rounded-full px-2.5 py-0.5 text-[11px] font-medium transition-colors disabled:cursor-not-allowed ${
                  normalizedPreview !== null
                    ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)]"
                    : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18 dark:hover:text-white"
                }`}
              >
                Manual
              </button>
            </div>
          </div>

          {!isFullDuration && normalizedPreview && previewEditorOpen && (
            <div
              role="dialog"
              aria-label="Editor rentang preview manual"
              className="glass-popover animate-popover-enter absolute right-0 bottom-full left-0 z-40 mb-2 space-y-3 rounded-2xl p-3.5"
            >
              <div className="flex items-center justify-between gap-2 border-b border-[#0f172a]/8 pb-2 dark:border-white/12">
                <span className="text-[10.5px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/75">
                  Rentang Preview Manual
                </span>
                <button
                  type="button"
                  onClick={() => setPreviewEditorOpen(false)}
                  aria-label="Tutup editor rentang preview"
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-[#0f172a]/7 px-2.5 py-0.5 text-[10.5px] font-semibold text-[#111626] transition-colors hover:bg-[#0f172a]/12 dark:bg-white/12 dark:text-white dark:hover:bg-white/20"
                >
                  <span>Selesai</span>
                </button>
              </div>

              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono-num font-semibold text-[#1348d8] dark:text-[#93c5fd]">
                  {formatSec(normalizedPreview.startSec)} – {formatSec(normalizedPreview.endSec)}
                </span>
                <span className="font-mono-num text-[#4b556b] dark:text-blue-100/70">
                  {previewSpan}s
                </span>
              </div>

              <IntervalRangeSlider
                startSec={normalizedPreview.startSec}
                endSec={normalizedPreview.endSec}
                safeMax={safeMax}
                minSpan={minSpan}
                onChange={(nextStart, nextEnd) => {
                  onPreviewRangeChange({ startSec: nextStart, endSec: nextEnd });
                  onMaxRenderDurationChange(Math.max(minSpan, nextEnd - nextStart));
                }}
                startAriaLabel="Detik mulai preview manual"
                endAriaLabel="Detik akhir preview manual"
                intervalAriaLabel="Geser seluruh rentang preview manual"
              />
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
