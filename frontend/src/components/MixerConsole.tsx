import { useLayoutEffect, useRef, useState } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import {
  EQ_BAND_META,
  EQ_BAND_ORDER,
  PAN_MODE_LABELS,
  STEM_META,
  STEM_ORDER,
  type EqBandKey,
  type EqMap,
  type MixResponse,
  type PanControls,
  type StemKey,
} from "../types/api";

interface MixerConsoleProps {
  mix: MixResponse | null;
  draftGains: Record<StemKey, number>;
  onDraftGainChange: (stem: StemKey, gainDb: number) => void;
  enableEq: boolean;
  draftEq: EqMap;
  onDraftEqChange: (stem: StemKey, band: EqBandKey, gainDb: number) => void;
  enablePan: boolean;
  panModelLabel: string;
  draftPanning: PanControls;
  originalPanning: PanControls;
  onDraftPanChange: (control: keyof PanControls, stem: StemKey, value: number) => void;
  onResetToAI: (mode: "gain" | "eq" | "pan") => void;
  onApplyManualGains: () => void;
  isRerendering: boolean;
  isDark?: boolean;
}

const GAIN_MIN = -18;
const GAIN_MAX = 12;
const EQ_MIN = -9;
const EQ_MAX = 9;

const SPATIAL_CONTROLS = [
  { key: "pans", label: "Pan", min: -1, max: 1 },
  { key: "widths", label: "Width", min: 0, max: 2 },
] as const;

function panLabel(value: number): string {
  if (Math.abs(value) < .005) return "C";
  return `${Math.round(Math.abs(value) * 100)}${value < 0 ? "L" : "R"}`;
}

function panningChanged(draft: PanControls, reference: PanControls): boolean {
  return STEM_ORDER.some((stem) => SPATIAL_CONTROLS.some(
    ({ key }) => Math.abs(draft[key][stem] - reference[key][stem]) > .0001
  ));
}

function formatDb(value: number, signed = true, decimals = 2): string {
  const prefix = signed && value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(decimals)} dB`;
}

/** Paint base track blue up to min(AI, Manual), highlighting only the AI-to-Manual delta span in amber. */
function buildSliderTrackBackground(
  pct: number,
  aiPct: number,
  isManual: boolean,
  isDark: boolean
): string {
  const blue = isDark ? "#60a5fa" : "#1348d8";
  const amber = isDark ? "#fbbf24" : "#d97706";
  const track = isDark ? "rgba(255,255,255,0.2)" : "rgba(15,23,42,0.14)";
  const p = Math.max(0, Math.min(100, pct));
  const a = Math.max(0, Math.min(100, aiPct));

  if (!isManual) {
    return `linear-gradient(to right, ${blue} ${p}%, ${track} ${p}%)`;
  }

  const lo = Math.min(a, p);
  const hi = Math.max(a, p);
  return `linear-gradient(to right, ${blue} 0%, ${blue} ${lo}%, ${amber} ${lo}%, ${amber} ${hi}%, ${track} ${hi}%, ${track} 100%)`;
}

function valueToY(
  valueDb: number,
  minDb: number,
  maxDb: number,
  topPad: number,
  plotH: number
): number {
  const clamped = Math.max(minDb, Math.min(maxDb, valueDb));
  const norm = (clamped - minDb) / (maxDb - minDb);
  return topPad + (1 - norm) * plotH;
}

function yToValue(
  y: number,
  minDb: number,
  maxDb: number,
  topPad: number,
  plotH: number
): number {
  const norm = 1 - (y - topPad) / plotH;
  const raw = minDb + Math.max(0, Math.min(1, norm)) * (maxDb - minDb);
  return Math.round(raw * 10) / 10;
}

/** Build a smooth cubic SVG path through ordered points (Catmull-Rom -> Bezier). */
function buildSmoothCurvePath(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return "";
  if (points.length === 1) return `M ${points[0].x} ${points[0].y}`;
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  return d;
}

export function MixerConsole({
  mix,
  draftGains,
  onDraftGainChange,
  enableEq,
  draftEq,
  onDraftEqChange,
  enablePan,
  panModelLabel,
  draftPanning,
  originalPanning,
  onDraftPanChange,
  onResetToAI,
  onApplyManualGains,
  isRerendering,
  isDark = false,
}: MixerConsoleProps) {
  const [consoleTab, setConsoleTab] = useState<"gain" | "eq" | "pan">("gain");
  const [selectedEqStem, setSelectedEqStem] = useState<StemKey>("vocals");
  const tablistRef = useRef<HTMLDivElement | null>(null);
  const tabBtnRefs = useRef<Record<"gain" | "eq" | "pan", HTMLButtonElement | null>>({
    gain: null,
    eq: null,
    pan: null,
  });
  const [tabPill, setTabPill] = useState<{ left: number; width: number; ready: boolean }>({
    left: 2,
    width: 0,
    ready: false,
  });

  const gainSvgRef = useRef<SVGSVGElement | null>(null);
  const draggingStemRef = useRef<StemKey | null>(null);

  const eqSvgRef = useRef<SVGSVGElement | null>(null);
  const draggingBandRef = useRef<EqBandKey | null>(null);

  const hasUnsavedGainChanges =
    mix !== null &&
    STEM_ORDER.some(
      (stem) => Math.abs((draftGains[stem] ?? 0) - (mix.gains_db[stem] ?? 0)) > 0.04
    );

  const hasUnsavedEqChanges =
    mix !== null &&
    STEM_ORDER.some((stem) =>
      EQ_BAND_ORDER.some(
        (band) =>
          Math.abs((draftEq[stem]?.[band] ?? 0) - (mix.eq_db?.[stem]?.[band] ?? 0)) >
          0.04
      )
    );

  const hasUnsavedPanChanges = mix !== null && panningChanged(draftPanning, mix);
  const hasUnsavedChanges = hasUnsavedGainChanges || hasUnsavedEqChanges || hasUnsavedPanChanges;

  const gainDiffersFromAI =
    mix !== null &&
    STEM_ORDER.some(
      (stem) => Math.abs((draftGains[stem] ?? 0) - (mix.ai_gains_db[stem] ?? 0)) > 0.04
    );

  const eqDiffersFromAI =
    mix !== null &&
    STEM_ORDER.some((stem) =>
      EQ_BAND_ORDER.some(
        (band) =>
          Math.abs(
            (draftEq[stem]?.[band] ?? 0) - (mix.ai_eq_db?.[stem]?.[band] ?? 0)
          ) > 0.04
      )
    );

  const panDiffersFromAI = mix !== null && panningChanged(draftPanning, originalPanning);

  const eqActiveOnMix = Boolean(mix?.enable_eq || enableEq || eqDiffersFromAI);
  const panActive = Boolean(mix?.enable_pan || enablePan || panDiffersFromAI);

  const activeTabDiffersFromAI =
    consoleTab === "gain"
      ? gainDiffersFromAI
      : consoleTab === "eq"
        ? eqDiffersFromAI
        : panDiffersFromAI;

  const activeTabStatus: "ai" | "manual" | "bypass" | null = !mix
    ? null
    : consoleTab === "gain"
      ? gainDiffersFromAI
        ? "manual"
        : "ai"
      : consoleTab === "eq"
        ? eqDiffersFromAI
          ? "manual"
          : mix.enable_eq
            ? "ai"
            : "bypass"
        : panDiffersFromAI
          ? "manual"
          : mix.enable_pan
            ? "ai"
            : "bypass";

  useLayoutEffect(() => {
    const syncTabPill = () => {
      const btn = tabBtnRefs.current[consoleTab];
      if (!btn) return;
      const left = btn.offsetLeft;
      const width = btn.offsetWidth;
      if (width > 0) {
        setTabPill((prev) => ({ left, width, ready: prev.width > 0 }));
      }
    };
    syncTabPill();
    const listEl = tablistRef.current;
    if (!listEl || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(syncTabPill);
    ro.observe(listEl);
    return () => ro.disconnect();
  }, [consoleTab, eqActiveOnMix, panActive]);

  // SVG coordinate space matching the Soft / Sound equalizer panel
  const vbW = 472;
  const vbH = 172;
  const padX = 56;
  const topPad = 22;
  const bottomPad = 32;
  const plotH = vbH - topPad - bottomPad;
  const zeroGainY = valueToY(0, GAIN_MIN, GAIN_MAX, topPad, plotH);

  const gainXs = STEM_ORDER.map(
    (_, idx) => padX + (idx / (STEM_ORDER.length - 1)) * (vbW - padX * 2)
  );
  const gainPoints = STEM_ORDER.map((stem, idx) => ({
    stem,
    x: gainXs[idx],
    y: valueToY(mix ? draftGains[stem] : 0, GAIN_MIN, GAIN_MAX, topPad, plotH),
  }));

  const gainCurvePath = buildSmoothCurvePath(gainPoints);
  const gainAreaPath = `${gainCurvePath} L ${gainPoints[gainPoints.length - 1].x.toFixed(1)} ${(topPad + plotH).toFixed(1)} L ${gainPoints[0].x.toFixed(1)} ${(topPad + plotH).toFixed(1)} Z`;

  // 3-Band EQ Curve coordinates (for selectedEqStem)
  const eqVbH = 144;
  const eqTopPad = 20;
  const eqBottomPad = 28;
  const eqPlotH = eqVbH - eqTopPad - eqBottomPad;
  const eqPadX = 82;
  const zeroEqY = valueToY(0, EQ_MIN, EQ_MAX, eqTopPad, eqPlotH);

  const eqXs = EQ_BAND_ORDER.map(
    (_, idx) => eqPadX + (idx / (EQ_BAND_ORDER.length - 1)) * (vbW - eqPadX * 2)
  );
  const eqBandPoints = EQ_BAND_ORDER.map((band, idx) => ({
    band,
    x: eqXs[idx],
    y: valueToY(
      draftEq[selectedEqStem]?.[band] ?? 0,
      EQ_MIN,
      EQ_MAX,
      eqTopPad,
      eqPlotH
    ),
  }));
  // Extend smooth EQ shelf curve slightly to left/right edges so Low/High shelves feel tactile
  const eqExtendedPoints = [
    { x: 26, y: eqBandPoints[0].y },
    ...eqBandPoints,
    { x: vbW - 26, y: eqBandPoints[eqBandPoints.length - 1].y },
  ];
  const eqCurvePath = buildSmoothCurvePath(eqExtendedPoints);
  const eqAreaPath = `${eqCurvePath} L ${(vbW - 26).toFixed(1)} ${(eqTopPad + eqPlotH).toFixed(1)} L 26.0 ${(eqTopPad + eqPlotH).toFixed(1)} Z`;

  function updateGainFromPointer(clientY: number, stem: StemKey) {
    if (!mix || !gainSvgRef.current || !mix.active_mask[stem] || isRerendering) return;
    const rect = gainSvgRef.current.getBoundingClientRect();
    const relY = ((clientY - rect.top) / rect.height) * vbH;
    onDraftGainChange(stem, yToValue(relY, GAIN_MIN, GAIN_MAX, topPad, plotH));
  }

  function updateEqFromPointer(clientY: number, band: EqBandKey) {
    if (
      !mix ||
      !eqSvgRef.current ||
      !mix.active_mask[selectedEqStem] ||
      isRerendering
    ) {
      return;
    }
    const rect = eqSvgRef.current.getBoundingClientRect();
    const relY = ((clientY - rect.top) / rect.height) * eqVbH;
    onDraftEqChange(
      selectedEqStem,
      band,
      yToValue(relY, EQ_MIN, EQ_MAX, eqTopPad, eqPlotH)
    );
  }

  return (
    <section className="soft-card rounded-[28px] p-5">
      <div className="mb-4 flex min-h-[30px] flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Compact Stage 1 / Stage 2 / Stage 3 Console Tab Switcher with smooth sliding pill */}
          <div
            ref={tablistRef}
            role="tablist"
            aria-label="Panel kontrol mixer"
            className="relative inline-flex select-none items-center gap-1 rounded-full bg-[#0f172a]/7 p-0.5 dark:border dark:border-white/12 dark:bg-white/8"
          >
            {tabPill.width > 0 && (
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute top-0.5 bottom-0.5 left-0 rounded-full bg-[#1348d8] shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.45)] ${
                  tabPill.ready
                    ? "transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]"
                    : ""
                }`}
                style={{
                  transform: `translateX(${tabPill.left}px)`,
                  width: `${tabPill.width}px`,
                }}
              />
            )}
            <button
              ref={(el) => {
                tabBtnRefs.current.gain = el;
              }}
              type="button"
              role="tab"
              aria-selected={consoleTab === "gain"}
              onClick={() => setConsoleTab("gain")}
              className={`relative z-10 cursor-pointer select-none rounded-full px-2 py-1 text-[10.5px] font-semibold tracking-[0.14em] uppercase transition-colors duration-250 sm:px-3 ${
                consoleTab === "gain"
                  ? "text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/75 dark:hover:text-white"
              }`}
            >
              Gain Staging
            </button>
            <button
              ref={(el) => {
                tabBtnRefs.current.eq = el;
              }}
              type="button"
              role="tab"
              aria-selected={consoleTab === "eq"}
              onClick={() => setConsoleTab("eq")}
              className={`relative z-10 inline-flex cursor-pointer select-none items-center gap-1.5 rounded-full px-2 py-1 text-[10.5px] font-semibold tracking-[0.14em] uppercase transition-colors duration-250 sm:px-3 ${
                consoleTab === "eq"
                  ? "text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/75 dark:hover:text-white"
              }`}
            >
              <span>3-Band EQ</span>
              {eqActiveOnMix && (
                <span
                  aria-hidden="true"
                  className={`h-1.5 w-1.5 rounded-full transition-colors duration-250 ${
                    consoleTab === "eq"
                      ? "bg-white"
                      : "bg-[#1348d8] dark:bg-[#60a5fa]"
                  }`}
                />
              )}
            </button>
            <button
              ref={(el) => {
                tabBtnRefs.current.pan = el;
              }}
              type="button"
              role="tab"
              id="mixer-pan-tab"
              aria-controls="mixer-pan-panel"
              aria-selected={consoleTab === "pan"}
              onClick={() => setConsoleTab("pan")}
              className={`relative z-10 inline-flex cursor-pointer items-center gap-1.5 rounded-full px-2 py-1 text-[10.5px] font-semibold tracking-[0.14em] uppercase transition-colors duration-250 sm:px-3 ${
                consoleTab === "pan"
                  ? "text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/75 dark:hover:text-white"
              }`}
            >
              <span>Panning</span>
              {panActive && (
                <span
                  aria-hidden="true"
                  className={`h-1.5 w-1.5 rounded-full transition-colors duration-250 ${
                    consoleTab === "pan" ? "bg-white" : "bg-[#1348d8] dark:bg-[#60a5fa]"
                  }`}
                />
              )}
            </button>
          </div>

          {activeTabStatus && (
            <span
              className="inline-flex items-center border-l border-[#0f172a]/12 pl-2.5 dark:border-white/16"
              aria-live="polite"
            >
              <span
                className={`text-[10.5px] font-semibold tracking-[0.16em] uppercase transition-colors duration-250 ${
                  activeTabStatus === "manual"
                    ? "text-[#b45309] dark:text-[#fcd34d]"
                    : activeTabStatus === "ai"
                      ? "text-[#1348d8] dark:text-[#93c5fd]"
                      : "text-[#64708a] dark:text-blue-200/55"
                }`}
              >
                {activeTabStatus === "manual"
                  ? "Manual"
                  : activeTabStatus === "ai"
                    ? "AI"
                    : "Bypass"}
              </span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          {hasUnsavedChanges && mix && (
            <button
              type="button"
              disabled={isRerendering}
              onClick={onApplyManualGains}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#1348d8] px-3 py-1 text-[10px] font-semibold tracking-[0.12em] text-white uppercase shadow-sm transition-colors hover:bg-[#0f3ab3] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[#3b82f6] dark:shadow-[0_0_16px_rgba(59,130,246,0.45)] dark:hover:bg-[#2563eb]"
            >
              {isRerendering ? (
                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
              ) : (
                <RefreshCw className="h-3 w-3" aria-hidden="true" />
              )}
              <span>Terapkan</span>
            </button>
          )}
          <button
            type="button"
            disabled={!activeTabDiffersFromAI || isRerendering}
            onClick={() => onResetToAI(consoleTab)}
            className="cursor-pointer text-[11px] font-semibold tracking-[0.16em] text-[#1348d8] uppercase transition-colors hover:text-[#0f3ab3] disabled:cursor-not-allowed disabled:text-[#8b95ab] dark:text-[#93c5fd] dark:hover:text-white dark:disabled:text-blue-200/30"
          >
            Reset
          </button>
        </div>
      </div>

      {/* The panels share a grid cell to keep the mixer height stable when switching tabs. */}
      <div className="grid">
        {/* Panel 1: Stage 1 Gain Staging */}
        <div
          aria-hidden={consoleTab !== "gain"}
          className={`col-start-1 row-start-1 flex flex-col transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            consoleTab === "gain"
              ? "translate-y-0 opacity-100"
              : "pointer-events-none invisible translate-y-1.5 opacity-0"
          }`}
        >
          {/* Smooth Cobalt Gain Curve Panel */}
          <div className="soft-row flex flex-1 flex-col justify-center rounded-2xl p-3">
            <svg
              ref={gainSvgRef}
              viewBox={`0 0 ${vbW} ${vbH}`}
              className="h-[168px] w-full select-none touch-none"
              role="img"
              aria-label="Kurva gain staging 4 stem dalam dB"
              onPointerMove={(e) => {
                if (draggingStemRef.current) {
                  updateGainFromPointer(e.clientY, draggingStemRef.current);
                }
              }}
              onPointerUp={() => {
                draggingStemRef.current = null;
              }}
              onPointerLeave={() => {
                draggingStemRef.current = null;
              }}
            >
              <defs>
                <linearGradient id="cobaltAreaFill" x1="0" y1="0" x2="0" y2="1">
                  <stop
                    offset="0%"
                    stopColor={isDark ? "#60a5fa" : "#1348d8"}
                    stopOpacity={isDark ? "0.34" : "0.24"}
                  />
                  <stop
                    offset="100%"
                    stopColor={isDark ? "#3b82f6" : "#1348d8"}
                    stopOpacity="0.01"
                  />
                </linearGradient>
                <filter id="nodeGlow" x="-40%" y="-40%" width="180%" height="180%">
                  <feDropShadow
                    dx="0"
                    dy={isDark ? "0" : "3"}
                    stdDeviation={isDark ? "4" : "3"}
                    floodColor={isDark ? "#60a5fa" : "#1348d8"}
                    floodOpacity={isDark ? "0.8" : "0.32"}
                  />
                </filter>
              </defs>

              <line
                x1={22}
                y1={zeroGainY}
                x2={vbW - 22}
                y2={zeroGainY}
                stroke={isDark ? "rgba(255,255,255,0.22)" : "rgba(15,23,42,0.16)"}
                strokeWidth="1"
                strokeDasharray="3 4"
              />
              <text
                x={16}
                y={zeroGainY + 3}
                fontSize="9"
                fill={isDark ? "rgba(191,219,254,0.55)" : "#59647d"}
                fontFamily="var(--font-mono)"
              >
                0
              </text>

              {gainPoints.map((pt) => (
                <line
                  key={`grid-${pt.stem}`}
                  x1={pt.x}
                  y1={topPad - 4}
                  x2={pt.x}
                  y2={topPad + plotH}
                  stroke={isDark ? "rgba(255,255,255,0.1)" : "rgba(15,23,42,0.08)"}
                  strokeWidth="1"
                />
              ))}

              <path d={gainAreaPath} fill="url(#cobaltAreaFill)" />
              <path
                d={gainCurvePath}
                fill="none"
                stroke={isDark ? "#60a5fa" : "#1348d8"}
                strokeWidth={isDark ? "2.5" : "2.4"}
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {gainPoints.map((pt) => {
                const isActive = mix ? mix.active_mask[pt.stem] : true;
                const gainVal = mix ? draftGains[pt.stem] : 0;
                const aiGainVal = mix ? (mix.ai_gains_db[pt.stem] ?? 0) : 0;
                const isManual = mix !== null && Math.abs(gainVal - aiGainVal) > 0.04;
                const aiY = valueToY(aiGainVal, GAIN_MIN, GAIN_MAX, topPad, plotH);
                const meta = STEM_META[pt.stem];
                const accentStroke = isManual
                  ? isDark
                    ? "#fbbf24"
                    : "#d97706"
                  : isDark
                    ? "#93c5fd"
                    : "#1348d8";
                const accentText = isManual
                  ? isDark
                    ? "#fcd34d"
                    : "#b45309"
                  : isDark
                    ? "#bfdbfe"
                    : "#1348d8";
                return (
                  <g key={pt.stem}>
                    {isManual && isActive && (
                      <circle
                        cx={pt.x}
                        cy={aiY}
                        r={3.5}
                        fill="none"
                        stroke={isDark ? "rgba(147,197,253,0.45)" : "rgba(19,72,216,0.32)"}
                        strokeWidth="1.5"
                        strokeDasharray="2 2"
                        className="pointer-events-none"
                      />
                    )}
                    <text
                      x={pt.x}
                      y={Math.max(12, pt.y - 12)}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="600"
                      fill={
                        mix && isActive
                          ? accentText
                          : isDark
                            ? "rgba(191,219,254,0.45)"
                            : "#6b758c"
                      }
                      fontFamily="var(--font-mono)"
                    >
                      {mix ? `${gainVal > 0 ? "+" : ""}${gainVal.toFixed(1)}` : "0.0"}
                    </text>

                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={14}
                      fill="transparent"
                      className={mix && isActive ? "cursor-ns-resize" : "cursor-default"}
                      onPointerDown={(e) => {
                        if (!mix || !isActive || isRerendering) return;
                        e.currentTarget.setPointerCapture(e.pointerId);
                        draggingStemRef.current = pt.stem;
                        updateGainFromPointer(e.clientY, pt.stem);
                      }}
                    />
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={6.5}
                      fill={isDark ? "#0b1d54" : "#ffffff"}
                      stroke={
                        isActive
                          ? accentStroke
                          : isDark
                            ? "rgba(255,255,255,0.35)"
                            : "#9aa3b8"
                      }
                      strokeWidth="2.5"
                      filter={isActive && !isManual ? "url(#nodeGlow)" : undefined}
                      className="pointer-events-none"
                    />
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={3}
                      fill={
                        isActive
                          ? isManual
                            ? accentStroke
                            : isDark
                              ? "#ffffff"
                              : "#1348d8"
                          : isDark
                            ? "rgba(255,255,255,0.4)"
                            : "#9aa3b8"
                      }
                      className="pointer-events-none"
                    />

                    <text
                      x={pt.x}
                      y={vbH - 10}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="600"
                      letterSpacing="0.14em"
                      fill={isDark ? "rgba(219,234,254,0.68)" : "#4b556b"}
                      fontFamily="var(--font-sans)"
                    >
                      {meta.shortLabel}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* 4 Precision Stem Fine-Tune Controls */}
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {STEM_ORDER.map((stemKey) => {
              const meta = STEM_META[stemKey];
              const isActive = mix ? mix.active_mask[stemKey] : false;
              const gainVal = mix ? draftGains[stemKey] : 0;
              const aiGainVal = mix?.ai_gains_db[stemKey] ?? 0;
              const isManual =
                mix !== null && Math.abs(gainVal - aiGainVal) > 0.04;
              const balancePred = mix?.balance_pred_db?.[stemKey] ?? null;
              const pct = ((gainVal - GAIN_MIN) / (GAIN_MAX - GAIN_MIN)) * 100;
              const aiPct = ((aiGainVal - GAIN_MIN) / (GAIN_MAX - GAIN_MIN)) * 100;

              return (
                <div
                  key={stemKey}
                  className="soft-row flex min-w-0 flex-col justify-between overflow-hidden rounded-2xl px-2.5 py-3"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="truncate text-[11px] font-semibold text-[#111626] dark:text-white">
                      {meta.label}
                    </span>
                    <span
                      className={`shrink-0 font-mono-num text-[11px] font-semibold tabular-nums transition-colors ${
                        mix && isActive
                          ? isManual
                            ? "text-[#b45309] dark:text-[#fcd34d]"
                            : "text-[#1348d8] dark:text-[#93c5fd]"
                          : "text-[#59647d] dark:text-blue-200/55"
                      }`}
                    >
                      {mix ? formatDb(gainVal, true, 1) : "0.0 dB"}
                    </span>
                  </div>

                  <input
                    type="range"
                    aria-label={`Fader gain ${meta.label} dalam dB`}
                    min={GAIN_MIN}
                    max={GAIN_MAX}
                    step={0.1}
                    disabled={!mix || !isActive || isRerendering}
                    value={gainVal}
                    onChange={(e) =>
                      onDraftGainChange(stemKey, Number(e.target.value))
                    }
                    className={`cobalt-slider mt-2.5 min-w-0 w-full ${isManual ? "manual-slider" : ""}`}
                    style={{
                      background: buildSliderTrackBackground(pct, aiPct, isManual, isDark),
                    }}
                  />

                  <div className="mt-2 flex min-h-[15px] items-center justify-between text-[10px] text-[#59647d] dark:text-blue-200/55">
                    <span>
                      {balancePred !== null
                        ? `r ${balancePred > 0 ? "+" : ""}${balancePred.toFixed(1)}`
                        : ""}
                    </span>
                    {mix && (
                      <span
                        className={`uppercase tracking-[0.1em] ${
                          isManual ? "font-semibold text-[#b45309] dark:text-[#fcd34d]" : ""
                        }`}
                      >
                        {isManual ? "Manual" : isActive ? "Aktif" : "Silent"}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Panel 2: Stage 2 3-Band EQ */}
        <div
          aria-hidden={consoleTab !== "eq"}
          className={`col-start-1 row-start-1 flex flex-col transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            consoleTab === "eq"
              ? "translate-y-0 opacity-100"
              : "pointer-events-none invisible translate-y-1.5 opacity-0"
          }`}
        >
          {/* Interactive 3-Band EQ Curve Panel (per selected stem) */}
          <div className="soft-row flex flex-1 flex-col justify-between rounded-2xl p-3">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1">
              <div className="flex items-center gap-1">
                {STEM_ORDER.map((stemKey) => {
                  const selected = selectedEqStem === stemKey;
                  const meta = STEM_META[stemKey];
                  return (
                    <button
                      key={stemKey}
                      type="button"
                      onClick={() => setSelectedEqStem(stemKey)}
                      className={`cursor-pointer select-none rounded-full px-2.5 py-0.5 text-[10.5px] font-semibold transition-colors ${
                        selected
                          ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6]"
                          : "bg-[#0f172a]/7 text-[#434d63] hover:bg-[#0f172a]/12 hover:text-[#111626] dark:bg-white/10 dark:text-blue-100/75 dark:hover:bg-white/18 dark:hover:text-white"
                      }`}
                    >
                      {meta.label}
                    </button>
                  );
                })}
              </div>
              <span className="meta-tracked text-[9.5px]">
                {mix
                  ? mix.enable_eq
                    ? `${mix.eq_auto_tone_gamma > 0.01 ? "Auto-Tone" : "Prompt-Only"} · ±9 dB`
                    : "±9 dB"
                  : enableEq
                    ? "±9 dB"
                    : "EQ Nonaktif"}
              </span>
            </div>

            <svg
              ref={eqSvgRef}
              viewBox={`0 0 ${vbW} ${eqVbH}`}
              className="h-[140px] w-full select-none touch-none"
              role="img"
              aria-label={`Kurva 3-Band EQ untuk ${STEM_META[selectedEqStem].label}`}
              onPointerMove={(e) => {
                if (draggingBandRef.current) {
                  updateEqFromPointer(e.clientY, draggingBandRef.current);
                }
              }}
              onPointerUp={() => {
                draggingBandRef.current = null;
              }}
              onPointerLeave={() => {
                draggingBandRef.current = null;
              }}
            >
              <defs>
                <linearGradient id="eqCobaltFill" x1="0" y1="0" x2="0" y2="1">
                  <stop
                    offset="0%"
                    stopColor={isDark ? "#60a5fa" : "#1348d8"}
                    stopOpacity={isDark ? "0.34" : "0.24"}
                  />
                  <stop
                    offset="100%"
                    stopColor={isDark ? "#3b82f6" : "#1348d8"}
                    stopOpacity="0.01"
                  />
                </linearGradient>
                <filter id="eqNodeGlow" x="-40%" y="-40%" width="180%" height="180%">
                  <feDropShadow
                    dx="0"
                    dy={isDark ? "0" : "3"}
                    stdDeviation={isDark ? "4" : "3"}
                    floodColor={isDark ? "#60a5fa" : "#1348d8"}
                    floodOpacity={isDark ? "0.8" : "0.32"}
                  />
                </filter>
              </defs>

              <line
                x1={22}
                y1={zeroEqY}
                x2={vbW - 22}
                y2={zeroEqY}
                stroke={isDark ? "rgba(255,255,255,0.22)" : "rgba(15,23,42,0.16)"}
                strokeWidth="1"
                strokeDasharray="3 4"
              />
              <text
                x={14}
                y={zeroEqY + 3}
                fontSize="9"
                fill={isDark ? "rgba(191,219,254,0.55)" : "#59647d"}
                fontFamily="var(--font-mono)"
              >
                0
              </text>

              {eqBandPoints.map((pt) => (
                <line
                  key={`eq-grid-${pt.band}`}
                  x1={pt.x}
                  y1={eqTopPad - 4}
                  x2={pt.x}
                  y2={eqTopPad + eqPlotH}
                  stroke={isDark ? "rgba(255,255,255,0.1)" : "rgba(15,23,42,0.08)"}
                  strokeWidth="1"
                />
              ))}

              <path d={eqAreaPath} fill="url(#eqCobaltFill)" />
              <path
                d={eqCurvePath}
                fill="none"
                stroke={isDark ? "#60a5fa" : "#1348d8"}
                strokeWidth={isDark ? "2.5" : "2.4"}
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {eqBandPoints.map((pt) => {
                const isActive = mix ? mix.active_mask[selectedEqStem] : true;
                const val = draftEq[selectedEqStem]?.[pt.band] ?? 0;
                const aiVal = mix?.ai_eq_db?.[selectedEqStem]?.[pt.band] ?? 0;
                const isManual = mix !== null && Math.abs(val - aiVal) > 0.04;
                const aiY = valueToY(aiVal, EQ_MIN, EQ_MAX, eqTopPad, eqPlotH);
                const bMeta = EQ_BAND_META[pt.band];
                const accentStroke = isManual
                  ? isDark
                    ? "#fbbf24"
                    : "#d97706"
                  : isDark
                    ? "#93c5fd"
                    : "#1348d8";
                const accentText = isManual
                  ? isDark
                    ? "#fcd34d"
                    : "#b45309"
                  : isDark
                    ? "#bfdbfe"
                    : "#1348d8";
                return (
                  <g key={pt.band}>
                    {isManual && isActive && (
                      <circle
                        cx={pt.x}
                        cy={aiY}
                        r={3.2}
                        fill="none"
                        stroke={isDark ? "rgba(147,197,253,0.45)" : "rgba(19,72,216,0.32)"}
                        strokeWidth="1.5"
                        strokeDasharray="2 2"
                        className="pointer-events-none"
                      />
                    )}
                    <text
                      x={pt.x}
                      y={Math.max(11, pt.y - 11)}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="600"
                      fill={
                        mix && isActive
                          ? accentText
                          : isDark
                            ? "rgba(191,219,254,0.5)"
                            : "#6b758c"
                      }
                      fontFamily="var(--font-mono)"
                    >
                      {val > 0 ? "+" : ""}{val.toFixed(1)}
                    </text>

                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={14}
                      fill="transparent"
                      className={mix && isActive ? "cursor-ns-resize" : "cursor-default"}
                      onPointerDown={(e) => {
                        if (!mix || !isActive || isRerendering) return;
                        e.currentTarget.setPointerCapture(e.pointerId);
                        draggingBandRef.current = pt.band;
                        updateEqFromPointer(e.clientY, pt.band);
                      }}
                    />
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={6}
                      fill={isDark ? "#0b1d54" : "#ffffff"}
                      stroke={
                        isActive
                          ? accentStroke
                          : isDark
                            ? "rgba(255,255,255,0.35)"
                            : "#9aa3b8"
                      }
                      strokeWidth="2.4"
                      filter={isActive && !isManual ? "url(#eqNodeGlow)" : undefined}
                      className="pointer-events-none"
                    />
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={2.8}
                      fill={
                        isActive
                          ? isManual
                            ? accentStroke
                            : isDark
                              ? "#ffffff"
                              : "#1348d8"
                          : isDark
                            ? "rgba(255,255,255,0.4)"
                            : "#9aa3b8"
                      }
                      className="pointer-events-none"
                    />

                    <text
                      x={pt.x}
                      y={eqVbH - 7}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="600"
                      letterSpacing="0.12em"
                      fill={isDark ? "rgba(219,234,254,0.68)" : "#4b556b"}
                      fontFamily="var(--font-sans)"
                    >
                      {bMeta.label.toUpperCase()} · {bMeta.freqLabel}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* 4-Stem Inline 3-Band Fine-Tune Cards */}
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {STEM_ORDER.map((stemKey) => {
              const meta = STEM_META[stemKey];
              const isActive = mix ? mix.active_mask[stemKey] : false;
              const isFocused = selectedEqStem === stemKey;
              const bands = draftEq[stemKey] ?? { low: 0, mid: 0, high: 0 };
              const stemHasManualEq =
                mix !== null &&
                EQ_BAND_ORDER.some(
                  (b) => Math.abs((bands[b] ?? 0) - (mix.ai_eq_db?.[stemKey]?.[b] ?? 0)) > 0.04
                );

              return (
                <div
                  key={stemKey}
                  onClick={() => setSelectedEqStem(stemKey)}
                  className={`soft-row min-w-0 cursor-pointer overflow-hidden rounded-2xl px-2.5 py-3 transition-all ${
                    isFocused
                      ? "ring-1.5 ring-[#1348d8]/55 dark:ring-[#60a5fa]/65"
                      : ""
                  }`}
                >
                  <div className="mb-2 flex items-center justify-between gap-1">
                    <span className="truncate text-[11px] font-semibold text-[#111626] dark:text-white">
                      {meta.label}
                    </span>
                    {mix && (
                      <span
                        className={`shrink-0 text-[9px] font-semibold tracking-[0.08em] uppercase ${
                          stemHasManualEq
                            ? "text-[#b45309] dark:text-[#fcd34d]"
                            : "text-[#59647d] dark:text-blue-200/55"
                        }`}
                      >
                        {stemHasManualEq ? "Manual" : isActive ? "EQ" : "Silent"}
                      </span>
                    )}
                  </div>

                  <div className="space-y-2">
                    {EQ_BAND_ORDER.map((bandKey) => {
                      const val = bands[bandKey] ?? 0;
                      const aiVal = mix?.ai_eq_db?.[stemKey]?.[bandKey] ?? 0;
                      const isBandManual = mix !== null && Math.abs(val - aiVal) > 0.04;
                      const pct = ((val - EQ_MIN) / (EQ_MAX - EQ_MIN)) * 100;
                      const aiPct = ((aiVal - EQ_MIN) / (EQ_MAX - EQ_MIN)) * 100;
                      const bMeta = EQ_BAND_META[bandKey];
                      return (
                        <div key={bandKey} className="flex min-w-0 items-center gap-1.5">
                          <span className="w-3 shrink-0 text-[9.5px] font-semibold text-[#59647d] dark:text-blue-200/65">
                            {bMeta.shortLabel}
                          </span>
                          <input
                            type="range"
                            aria-label={`EQ ${bMeta.label} ${meta.label} dalam dB`}
                            min={EQ_MIN}
                            max={EQ_MAX}
                            step={0.1}
                            disabled={!mix || !isActive || isRerendering}
                            value={val}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) =>
                              onDraftEqChange(stemKey, bandKey, Number(e.target.value))
                            }
                            className={`cobalt-slider min-w-0 w-full flex-1 ${isBandManual ? "manual-slider" : ""}`}
                            style={{
                              background: buildSliderTrackBackground(pct, aiPct, isBandManual, isDark),
                            }}
                          />
                          <span
                            className={`w-8 shrink-0 text-right font-mono-num text-[9.5px] font-semibold tabular-nums transition-colors ${
                              mix && isActive
                                ? isBandManual
                                  ? "text-[#b45309] dark:text-[#fcd34d]"
                                  : "text-[#1348d8] dark:text-[#93c5fd]"
                                : "text-[#59647d] dark:text-blue-200/50"
                            }`}
                          >
                            {val > 0 ? "+" : ""}
                            {val.toFixed(1)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div
          id="mixer-pan-panel"
          role="tabpanel"
          aria-labelledby="mixer-pan-tab"
          aria-hidden={consoleTab !== "pan"}
          className={`col-start-1 row-start-1 flex flex-col transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            consoleTab === "pan"
              ? "translate-y-0 opacity-100"
              : "pointer-events-none invisible translate-y-1.5 opacity-0"
          }`}
        >
          <div className="soft-row flex flex-1 flex-col justify-center rounded-2xl px-4 py-3">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="meta-tracked text-[#1348d8] dark:text-[#93c5fd]">Soundstage</span>
              <span className="meta-tracked">
                {mix
                  ? mix.enable_pan
                    ? `${panModelLabel} · ${PAN_MODE_LABELS[mix.pan_mode]}`
                    : "L-C-R & Width"
                  : "L-C-R & Width"}
              </span>
            </div>
            <div className="mt-3 grid grid-cols-3 pl-12 text-center font-mono-num text-[10px] text-[#59647d] dark:text-blue-200/55" aria-hidden="true">
              <span className="text-left">L</span>
              <span>C</span>
              <span className="text-right">R</span>
            </div>
            <div className="mt-1.5 space-y-1.5" aria-hidden="true">
              {STEM_ORDER.map((stem) => {
                const center = 50 * (1 + draftPanning.pans[stem]);
                const spread = 18 * draftPanning.widths[stem];
                const left = Math.max(0, center - spread);
                const width = Math.min(100, center + spread) - left;
                return (
                  <div key={stem} className={`flex h-4 items-center gap-2 ${mix?.active_mask[stem] ? "" : "opacity-45"}`}>
                    <span className="w-10 shrink-0 font-mono-num text-[10px] text-[#59647d] dark:text-blue-200/70">{STEM_META[stem].shortLabel}</span>
                    <div className="relative h-2 flex-1 rounded-full bg-[#0f172a]/7 dark:bg-white/10">
                      <span className="absolute inset-y-[-3px] left-1/2 border-l border-[#0f172a]/20 dark:border-white/25" />
                      <span className={`absolute inset-y-0 rounded-full opacity-35 ${STEM_META[stem].dotClass}`} style={{ left: `${left}%`, width: `${width}%` }} />
                      <span className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ${STEM_META[stem].dotClass}`} style={{ left: `${center}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
            {!mix && <p className="mt-3 text-[11px] text-[#59647d] dark:text-blue-200/60">Buat mix terlebih dahulu untuk mengatur pan &amp; stereo width.</p>}
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {STEM_ORDER.map((stem) => {
              const stemHasManualPan =
                mix !== null &&
                SPATIAL_CONTROLS.some(
                  ({ key }) => Math.abs(draftPanning[key][stem] - originalPanning[key][stem]) > 0.005
                );
              return (
                <div key={stem} className="soft-row min-w-0 space-y-1.5 rounded-2xl px-2.5 py-3">
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate text-[11px] font-semibold text-[#111626] dark:text-white">
                      {STEM_META[stem].label}
                    </span>
                    {stemHasManualPan && (
                      <span className="shrink-0 text-[9px] font-semibold tracking-[0.08em] text-[#b45309] uppercase dark:text-[#fcd34d]">
                        Manual
                      </span>
                    )}
                  </div>
                  {SPATIAL_CONTROLS.map(({ key, label, min, max }) => {
                    const value = draftPanning[key][stem];
                    const refValue = originalPanning[key][stem];
                    const isControlManual = mix !== null && Math.abs(value - refValue) > 0.005;
                    const pct = ((value - min) / (max - min)) * 100;
                    const aiPct = ((refValue - min) / (max - min)) * 100;
                    const display = key === "pans" ? panLabel(value) : `${Math.round(100 * value)}%`;
                    return (
                      <label key={key} className="block">
                        <span className="flex items-center justify-between text-[10px] text-[#59647d] dark:text-blue-200/65">
                          <span>{label}</span>
                          <span
                            className={`font-mono-num font-semibold transition-colors ${
                              isControlManual
                                ? "text-[#b45309] dark:text-[#fcd34d]"
                                : "text-[#1348d8] dark:text-[#93c5fd]"
                            }`}
                          >
                            {display}
                          </span>
                        </span>
                        <input
                          type="range"
                          aria-label={`${label} ${STEM_META[stem].label}`}
                          aria-valuetext={display}
                          min={min}
                          max={max}
                          step={0.01}
                          disabled={!mix || !mix.active_mask[stem] || isRerendering}
                          value={value}
                          onChange={(event) => onDraftPanChange(key, stem, Number(event.target.value))}
                          className={`cobalt-slider mt-1.5 w-full min-w-0 ${
                            isControlManual ? "manual-slider" : ""
                          }`}
                          style={{
                            background: buildSliderTrackBackground(pct, aiPct, isControlManual, isDark),
                          }}
                        />
                      </label>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
