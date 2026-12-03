import { useRef } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { STEM_META, STEM_ORDER, type MixResponse, type StemKey } from "../types/api";

interface MixerConsoleProps {
  mix: MixResponse | null;
  draftGains: Record<StemKey, number>;
  onDraftGainChange: (stem: StemKey, gainDb: number) => void;
  onResetToAI: () => void;
  onApplyManualGains: () => void;
  isRerendering: boolean;
  isDark?: boolean;
}

const GAIN_MIN = -18;
const GAIN_MAX = 12;

function formatDb(value: number, signed = true): string {
  const prefix = signed && value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(2)} dB`;
}

function gainToY(gainDb: number, topPad: number, plotH: number): number {
  const clamped = Math.max(GAIN_MIN, Math.min(GAIN_MAX, gainDb));
  const norm = (clamped - GAIN_MIN) / (GAIN_MAX - GAIN_MIN); // 0 at -18, 1 at +12
  return topPad + (1 - norm) * plotH;
}

function yToGain(y: number, topPad: number, plotH: number): number {
  const norm = 1 - (y - topPad) / plotH;
  const raw = GAIN_MIN + Math.max(0, Math.min(1, norm)) * (GAIN_MAX - GAIN_MIN);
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
  onResetToAI,
  onApplyManualGains,
  isRerendering,
  isDark = false,
}: MixerConsoleProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingStemRef = useRef<StemKey | null>(null);

  const hasUnsavedChanges =
    mix !== null &&
    STEM_ORDER.some(
      (stem) => Math.abs((draftGains[stem] ?? 0) - (mix.gains_db[stem] ?? 0)) > 0.04
    );
  const differsFromAI =
    mix !== null &&
    STEM_ORDER.some(
      (stem) => Math.abs((draftGains[stem] ?? 0) - (mix.ai_gains_db[stem] ?? 0)) > 0.04
    );

  // SVG coordinate space matching the Soft / Sound equalizer panel
  const vbW = 460;
  const vbH = 164;
  const padX = 56;
  const topPad = 20;
  const bottomPad = 32;
  const plotH = vbH - topPad - bottomPad;
  const zeroY = gainToY(0, topPad, plotH);

  const xs = STEM_ORDER.map(
    (_, idx) => padX + (idx / (STEM_ORDER.length - 1)) * (vbW - padX * 2)
  );
  const points = STEM_ORDER.map((stem, idx) => ({
    stem,
    x: xs[idx],
    y: gainToY(mix ? draftGains[stem] : 0, topPad, plotH),
  }));

  const curvePath = buildSmoothCurvePath(points);
  const areaPath = `${curvePath} L ${points[points.length - 1].x.toFixed(1)} ${(topPad + plotH).toFixed(1)} L ${points[0].x.toFixed(1)} ${(topPad + plotH).toFixed(1)} Z`;

  function updateGainFromPointer(clientY: number, stem: StemKey) {
    if (!mix || !svgRef.current || !mix.active_mask[stem] || isRerendering) return;
    const rect = svgRef.current.getBoundingClientRect();
    const relY = ((clientY - rect.top) / rect.height) * vbH;
    onDraftGainChange(stem, yToGain(relY, topPad, plotH));
  }

  return (
    <section className="soft-card rounded-[28px] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <h2 className="eyebrow-label">Gain Staging</h2>
          {mix && (
            <span className="meta-tracked rounded-full bg-[#0f172a]/8 px-2.5 py-0.5 text-[#434d63] dark:border dark:border-white/15 dark:bg-white/10 dark:text-blue-100/85">
              {hasUnsavedChanges ? "Manual Diubah" : "Prediksi AI"}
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
            disabled={!differsFromAI || isRerendering}
            onClick={onResetToAI}
            className="cursor-pointer text-[11px] font-semibold tracking-[0.16em] text-[#1348d8] uppercase transition-colors hover:text-[#0f3ab3] disabled:cursor-not-allowed disabled:text-[#8b95ab] dark:text-[#93c5fd] dark:hover:text-white dark:disabled:text-blue-200/30"
          >
            Reset
          </button>
        </div>
      </div>

      {/* Smooth Cobalt Gain Curve Panel (echoing Soft / Sound Equalizer) */}
      <div className="soft-row rounded-2xl p-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${vbW} ${vbH}`}
          className="h-[158px] w-full select-none touch-none"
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

          {/* Subtle horizontal 0 dB reference line */}
          <line
            x1={22}
            y1={zeroY}
            x2={vbW - 22}
            y2={zeroY}
            stroke={isDark ? "rgba(255,255,255,0.22)" : "rgba(15,23,42,0.16)"}
            strokeWidth="1"
            strokeDasharray="3 4"
          />
          <text
            x={16}
            y={zeroY + 3}
            fontSize="9"
            fill={isDark ? "rgba(191,219,254,0.55)" : "#59647d"}
            fontFamily="var(--font-mono)"
          >
            0
          </text>

          {/* Vertical grid columns */}
          {points.map((pt) => (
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

          {/* Filled cobalt gradient area & smooth curve */}
          <path d={areaPath} fill="url(#cobaltAreaFill)" />
          <path
            d={curvePath}
            fill="none"
            stroke={isDark ? "#60a5fa" : "#1348d8"}
            strokeWidth={isDark ? "2.5" : "2.4"}
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Interactive control nodes + bottom labels */}
          {points.map((pt) => {
            const isActive = mix ? mix.active_mask[pt.stem] : true;
            const gainVal = mix ? draftGains[pt.stem] : 0;
            const meta = STEM_META[pt.stem];
            return (
              <g key={pt.stem}>
                {/* Subtle value label above node */}
                <text
                  x={pt.x}
                  y={Math.max(12, pt.y - 12)}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="600"
                  fill={
                    isDark
                      ? mix
                        ? isActive
                          ? "#bfdbfe"
                          : "rgba(191,219,254,0.45)"
                        : "rgba(191,219,254,0.55)"
                      : mix
                        ? isActive
                          ? "#1348d8"
                          : "#6b758c"
                        : "#6b758c"
                  }
                  fontFamily="var(--font-mono)"
                >
                  {mix ? `${gainVal > 0 ? "+" : ""}${gainVal.toFixed(1)}` : "0.0"}
                </text>

                {/* Draggable node */}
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
                    isDark
                      ? isActive
                        ? "#93c5fd"
                        : "rgba(255,255,255,0.35)"
                      : isActive
                        ? "#1348d8"
                        : "#9aa3b8"
                  }
                  strokeWidth="2.5"
                  filter={isActive ? "url(#nodeGlow)" : undefined}
                  className="pointer-events-none"
                />
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r={3}
                  fill={
                    isDark
                      ? isActive
                        ? "#ffffff"
                        : "rgba(255,255,255,0.4)"
                      : isActive
                        ? "#1348d8"
                        : "#9aa3b8"
                  }
                  className="pointer-events-none"
                />

                {/* Stem axis label */}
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
      <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        {STEM_ORDER.map((stemKey) => {
          const meta = STEM_META[stemKey];
          const isActive = mix ? mix.active_mask[stemKey] : false;
          const gainVal = mix ? draftGains[stemKey] : 0;
          const balancePred = mix?.balance_pred_db?.[stemKey] ?? null;
          const pct = ((gainVal - GAIN_MIN) / (GAIN_MAX - GAIN_MIN)) * 100;

          return (
            <div key={stemKey} className="soft-row rounded-2xl p-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[#111626] dark:text-white">
                  {meta.label}
                </span>
                <span
                  className={`font-mono-num text-[11px] font-semibold ${
                    mix && isActive
                      ? "text-[#1348d8] dark:text-[#93c5fd]"
                      : "text-[#59647d] dark:text-blue-200/55"
                  }`}
                >
                  {mix ? formatDb(gainVal) : "0.00 dB"}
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
                className="cobalt-slider mt-2.5 w-full"
                style={{
                  background: isDark
                    ? `linear-gradient(to right, #60a5fa ${pct}%, rgba(255,255,255,0.2) ${pct}%)`
                    : `linear-gradient(to right, #1348d8 ${pct}%, rgba(15,23,42,0.14) ${pct}%)`,
                }}
              />

              <div className="mt-2 flex items-center justify-between text-[10px] text-[#59647d] dark:text-blue-200/55">
                <span>{balancePred !== null ? `r ${balancePred > 0 ? "+" : ""}${balancePred.toFixed(1)}` : "Siap"}</span>
                <span className="uppercase tracking-[0.1em]">
                  {mix ? (isActive ? "Aktif" : "Silent") : "Menunggu"}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
