import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ArrowRight,
  ArrowUp,
  ArrowUpRight,
  AudioWaveform,
  Check,
  ChevronDown,
  Disc3,
  Download,
  Drum,
  Expand,
  Guitar,
  Headphones,
  Leaf,
  Loader2,
  Mic2,
  MoveHorizontal,
  Music2,
  Plus,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  Wind,
  X,
} from "lucide-react";
import {
  STEM_META,
  STEM_ORDER,
  type FeedbackRating,
  type ModelInfo,
  type SeparationJob,
  type SourceMode,
  type StemKey,
} from "../types/api";
import { FeedbackButtons } from "./FeedbackButtons";

interface PromptComposerProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  models: ModelInfo[];
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  sourceMode: SourceMode;
  mixSourceMode: Exclude<SourceMode, "song">;
  onSourceModeChange: (mode: SourceMode) => void;
  songFile: File | null;
  onSongChange: (file: File | null) => void;
  onSeparateSong: () => void;
  separationAvailable: boolean;
  separationStatus?: SeparationJob["status"];
  separatedId?: string;
  separatedSizes?: Partial<Record<StemKey, number>>;
  separationBusy: boolean;
  separationError: string | null;
  splitFeedbackRating?: -1 | 1 | null;
  savingSplitFeedback?: boolean;
  onRateSplit?: (rating: FeedbackRating) => void;
  stems: Partial<Record<StemKey, File | null>>;
  onStemChange: (stem: StemKey, file: File | null) => void;
  onBatchDrop: (files: FileList | File[]) => void;
  onClearAllStems: () => void;
  demoSongs: string[];
  selectedDemoSong: string;
  onSelectDemoSong: (song: string) => void;
  isSubmitting: boolean;
  canSubmit: boolean;
  onSubmit: () => void;
}

interface PresetPromptsCardProps {
  presetPrompts: string[];
  activePrompt: string;
  onSelectPrompt: (prompt: string) => void;
}

const STEM_ICONS: Record<StemKey, typeof Mic2> = {
  vocals: Mic2,
  drums: Drum,
  bass: AudioWaveform,
  other: Guitar,
};

const SOURCE_MODES = [
  { label: "Mix", split: false },
  { label: "Split", split: true },
] as const;

const PRESET_STYLE_META: Array<{
  Icon: typeof Mic2;
  tag: string;
}> = [
  { Icon: Mic2, tag: "Vocal Spotlight" },
  { Icon: Drum, tag: "Punchy Rhythm" },
  { Icon: Headphones, tag: "Warm Intimate" },
  { Icon: Guitar, tag: "Instrumental Lead" },
  { Icon: SlidersHorizontal, tag: "Natural Balance" },
  { Icon: AudioWaveform, tag: "Deep Low-End" },
  { Icon: Music2, tag: "Live Stage" },
  { Icon: Leaf, tag: "Acoustic Focus" },
  { Icon: Sparkles, tag: "Vocal Clarity" },
  { Icon: MoveHorizontal, tag: "Split Stage" },
  { Icon: Expand, tag: "Wide Guitars" },
  { Icon: Wind, tag: "Soft & Wide" },
];

interface PopoverCoords {
  top: number;
  left: number;
  placement: "up" | "down";
  maxListHeight: number;
}

function computePopoverCoords(
  triggerEl: HTMLElement,
  menuEl: HTMLElement,
  listEl: HTMLElement | null,
  align: "left" | "right"
): PopoverCoords | null {
  const GAP = 8;
  const MARGIN = 12;
  const triggerRect = triggerEl.getBoundingClientRect();
  const scrollHost = triggerEl.closest(".studio-scroll");
  const hostRect = scrollHost?.getBoundingClientRect();
  const topBound = hostRect ? Math.max(0, hostRect.top) : 0;
  const bottomBound = hostRect
    ? Math.min(window.innerHeight, hostRect.bottom)
    : window.innerHeight;

  // Close gracefully if the trigger has scrolled outside the visible container
  if (triggerRect.bottom < topBound || triggerRect.top > bottomBound) {
    return null;
  }

  const menuWidth = menuEl.offsetWidth || 240;
  const chromeHeight = listEl ? Math.max(0, menuEl.offsetHeight - listEl.clientHeight) : 0;
  const naturalHeight = listEl ? chromeHeight + listEl.scrollHeight : menuEl.offsetHeight;

  const spaceAbove = triggerRect.top - topBound - MARGIN - GAP;
  const spaceBelow = bottomBound - triggerRect.bottom - MARGIN - GAP;

  const placement: "up" | "down" =
    spaceAbove >= naturalHeight || (spaceBelow < naturalHeight && spaceAbove >= spaceBelow)
      ? "up"
      : "down";

  const available = Math.max(120, placement === "up" ? spaceAbove : spaceBelow);
  const renderedHeight = Math.min(naturalHeight, available);

  const top =
    placement === "up"
      ? Math.max(topBound + MARGIN, triggerRect.top - GAP - renderedHeight)
      : Math.min(bottomBound - MARGIN - renderedHeight, triggerRect.bottom + GAP);

  const rawLeft = align === "right" ? triggerRect.right - menuWidth : triggerRect.left;
  const left = Math.max(MARGIN, Math.min(window.innerWidth - MARGIN - menuWidth, rawLeft));
  const maxListHeight = Math.max(96, Math.floor(available - chromeHeight));

  return { top, left, placement, maxListHeight };
}

function modelSubtitle(m: ModelInfo): string | null {
  if (m.id.startsWith("production:")) {
    if (m.encoder === "cnn_scratch") return "Recommended";
    if (m.encoder === "mert") return "Current Best Model";
  }
  return null;
}

function shortModelTriggerLabel(m: ModelInfo | undefined): string {
  if (!m) return "Memuat...";
  if (m.label.length <= 22) return m.label;
  return `${m.label.slice(0, 20)}...`;
}

function isAudioFile(file: File): boolean {
  if (file.type.startsWith("audio/")) return true;
  return /\.(wav|flac|ogg|aiff|aif)$/i.test(file.name);
}

function formatCompactSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function audioFileFormat(file: File): string {
  const extension = /\.(wav|flac|ogg|aiff?)$/i.exec(file.name)?.[1];
  const audioType = /^audio\/(?:x-)?(wave|wav|flac|ogg|aiff?)$/i.exec(file.type)?.[1];
  const format = (extension ?? audioType)?.toUpperCase();
  if (format === "WAVE") return "WAV";
  if (format === "AIF") return "AIFF";
  return format ?? "Audio";
}

export function PromptComposer({
  prompt,
  onPromptChange,
  models,
  selectedModelId,
  onSelectModel,
  sourceMode,
  mixSourceMode,
  onSourceModeChange,
  songFile,
  onSongChange,
  onSeparateSong,
  separationAvailable,
  separationStatus,
  separatedId,
  separatedSizes,
  separationBusy,
  separationError,
  splitFeedbackRating = null,
  savingSplitFeedback = false,
  onRateSplit,
  stems,
  onStemChange,
  onBatchDrop,
  onClearAllStems,
  demoSongs,
  selectedDemoSong,
  onSelectDemoSong,
  isSubmitting,
  canSubmit,
  onSubmit,
}: PromptComposerProps) {
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [attachMenuOpen, setAttachMenuOpen] = useState(false);
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [draggingStem, setDraggingStem] = useState<StemKey | null>(null);

  const modelPopoverRef = useRef<HTMLDivElement | null>(null);
  const modelMenuPortalRef = useRef<HTMLDivElement | null>(null);
  const modelListRef = useRef<HTMLDivElement | null>(null);
  const attachPopoverRef = useRef<HTMLDivElement | null>(null);
  const attachMenuPortalRef = useRef<HTMLDivElement | null>(null);
  const batchInputRef = useRef<HTMLInputElement | null>(null);
  const songInputRef = useRef<HTMLInputElement | null>(null);
  const dragCounterRef = useRef(0);
  const mixPaneRef = useRef<HTMLDivElement | null>(null);
  const splitPaneRef = useRef<HTMLDivElement | null>(null);
  const [sourceViewportHeight, setSourceViewportHeight] = useState<number | null>(null);
  const [modelCoords, setModelCoords] = useState<PopoverCoords | null>(null);
  const [attachCoords, setAttachCoords] = useState<PopoverCoords | null>(null);

  const selectedModel =
    models.find((m) => m.id === selectedModelId) ?? models[0];
  const isSplitMode = sourceMode === "song";
  const activeSeparationId = mixSourceMode === "separated" ? separatedId : undefined;
  const loadedCount = STEM_ORDER.filter((stem) => stems[stem] || (activeSeparationId && stems[stem] === undefined)).length;
  const separationReady = separationStatus === "ready";
  const songPickerDisabled = !separationAvailable || separationBusy || isSubmitting;
  const canClearSource = isSplitMode ? Boolean(songFile) : mixSourceMode !== "demo" && loadedCount > 0;
  const separationMessage = !separationAvailable
    ? "Pemisahan lagu belum tersedia di server."
    : separationError ?? (separationStatus === "queued" ? "Menunggu giliran…"
      : separationStatus === "processing" ? "Memisahkan vokal, drum, bass, dan pengiring…"
      : separationReady ? "Vokal, drum, bass, dan pengiring siap di-mix."
      : separationBusy ? "Mengunggah lagu…" : null);

  useLayoutEffect(() => {
    const activeEl = isSplitMode ? splitPaneRef.current : mixPaneRef.current;
    if (!activeEl) return;
    const syncHeight = () => {
      // Use offsetHeight (untransformed layout height) so scale(0.97) during transitions never clips borders.
      const next = Math.ceil(activeEl.offsetHeight);
      if (next > 0) setSourceViewportHeight(next);
    };
    syncHeight();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(syncHeight);
    ro.observe(activeEl);
    return () => ro.disconnect();
  }, [isSplitMode, mixSourceMode, songFile, separationMessage, separationReady]);

  useEffect(() => {
    if (isSplitMode && modelMenuOpen) {
      setModelMenuOpen(false);
    }
  }, [isSplitMode, modelMenuOpen]);

  const updateModelCoords = useCallback(() => {
    if (!modelPopoverRef.current || !modelMenuPortalRef.current) return;
    const next = computePopoverCoords(
      modelPopoverRef.current,
      modelMenuPortalRef.current,
      modelListRef.current,
      "right"
    );
    if (!next) {
      setModelMenuOpen(false);
      return;
    }
    setModelCoords(next);
  }, []);

  const updateAttachCoords = useCallback(() => {
    if (!attachPopoverRef.current || !attachMenuPortalRef.current) return;
    const next = computePopoverCoords(
      attachPopoverRef.current,
      attachMenuPortalRef.current,
      null,
      "left"
    );
    if (!next) {
      setAttachMenuOpen(false);
      return;
    }
    setAttachCoords(next);
  }, []);

  useLayoutEffect(() => {
    if (!modelMenuOpen) {
      setModelCoords(null);
      return;
    }
    updateModelCoords();
    window.addEventListener("resize", updateModelCoords);
    window.addEventListener("scroll", updateModelCoords, true);
    return () => {
      window.removeEventListener("resize", updateModelCoords);
      window.removeEventListener("scroll", updateModelCoords, true);
    };
  }, [modelMenuOpen, models.length, updateModelCoords]);

  useLayoutEffect(() => {
    if (!attachMenuOpen) {
      setAttachCoords(null);
      return;
    }
    updateAttachCoords();
    window.addEventListener("resize", updateAttachCoords);
    window.addEventListener("scroll", updateAttachCoords, true);
    return () => {
      window.removeEventListener("resize", updateAttachCoords);
      window.removeEventListener("scroll", updateAttachCoords, true);
    };
  }, [attachMenuOpen, isSplitMode, canClearSource, demoSongs.length, updateAttachCoords]);

  useEffect(() => {
    if (!modelMenuOpen && !attachMenuOpen) return;
    function handleOutsideClick(e: MouseEvent) {
      const target = e.target as Node;
      if (
        modelMenuOpen &&
        modelPopoverRef.current &&
        !modelPopoverRef.current.contains(target) &&
        (!modelMenuPortalRef.current || !modelMenuPortalRef.current.contains(target))
      ) {
        setModelMenuOpen(false);
      }
      if (
        attachMenuOpen &&
        attachPopoverRef.current &&
        !attachPopoverRef.current.contains(target) &&
        (!attachMenuPortalRef.current || !attachMenuPortalRef.current.contains(target))
      ) {
        setAttachMenuOpen(false);
      }
    }
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setModelMenuOpen(false);
        setAttachMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleOutsideClick);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [modelMenuOpen, attachMenuOpen]);

  function handleCardDragEnter(e: React.DragEvent) {
    e.preventDefault();
    if (!e.dataTransfer.types.includes("Files")) return;
    dragCounterRef.current += 1;
    setIsDraggingOver(true);
  }

  function handleCardDragOver(e: React.DragEvent) {
    e.preventDefault();
    if (e.dataTransfer.types.includes("Files")) {
      e.dataTransfer.dropEffect = "copy";
    }
  }

  function handleCardDragLeave(e: React.DragEvent) {
    e.preventDefault();
    dragCounterRef.current = Math.max(0, dragCounterRef.current - 1);
    if (dragCounterRef.current === 0) {
      setIsDraggingOver(false);
      setDraggingStem(null);
    }
  }

  function handleCardDrop(e: React.DragEvent) {
    e.preventDefault();
    dragCounterRef.current = 0;
    setIsDraggingOver(false);
    setDraggingStem(null);
    const dropped = Array.from(e.dataTransfer.files).filter(isAudioFile);
    if (dropped.length === 0) return;
    if (isSplitMode) {
      if (dropped.length === 1 && !songPickerDisabled) onSongChange(dropped[0]);
      return;
    }
    if (sourceMode !== "upload") onSourceModeChange("upload");
    onBatchDrop(dropped);
  }

  function handleSingleStemDrop(e: React.DragEvent, stemKey: StemKey) {
    e.preventDefault();
    e.stopPropagation();
    dragCounterRef.current = 0;
    setIsDraggingOver(false);
    setDraggingStem(null);
    const dropped = Array.from(e.dataTransfer.files).filter(isAudioFile);
    if (dropped.length === 0) return;
    if (dropped.length > 1) {
      if (sourceMode !== "upload") onSourceModeChange("upload");
      onBatchDrop(dropped);
    } else {
      onStemChange(stemKey, dropped[0]);
    }
  }

  return (
    <section
      onDragEnter={handleCardDragEnter}
      onDragOver={handleCardDragOver}
      onDragLeave={handleCardDragLeave}
      onDrop={handleCardDrop}
      className={`soft-card relative rounded-[28px] p-5 transition-all duration-200 ${
        isDraggingOver ? "ring-2 ring-[#1348d8]/65 dark:ring-[#60a5fa]/75" : ""
      }`}
    >
      {/* Hidden multi-file batch picker */}
      <input
        ref={batchInputRef}
        type="file"
        accept=".wav,.flac,.ogg,.aiff,.aif,audio/*"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            if (sourceMode !== "upload") onSourceModeChange("upload");
            onBatchDrop(e.target.files);
            e.target.value = "";
          }
        }}
      />

      {/* Minimal card header */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="eyebrow-label">Instruksi Mixing</h2>
        <div className="flex items-center gap-3">
          {activeSeparationId && onRateSplit && !isSplitMode && (
            <div className="flex items-center gap-1.5">
              <span className="meta-tracked text-[9.5px]">Split</span>
              <FeedbackButtons
                rating={splitFeedbackRating}
                disabled={savingSplitFeedback}
                onRate={onRateSplit}
                contextLabel="hasil split"
                size="sm"
              />
            </div>
          )}
          {!isSplitMode && sourceMode !== "demo" && (
            <span className="meta-tracked" aria-live="polite">{loadedCount}/4 Stem</span>
          )}
        </div>
      </div>

      <div
        role="group"
        aria-label="Mode Studio"
        data-mode={isSplitMode ? "split" : "mix"}
        className="mb-3 inline-flex max-w-full rounded-full border border-slate-900/8 bg-slate-900/6 p-[3px] dark:border-white/12 dark:bg-white/6"
      >
        <div className="relative grid grid-cols-2">
          <span
            aria-hidden="true"
            className="pointer-events-none absolute top-0 bottom-0 left-0 w-1/2 rounded-full bg-[#d4deee] shadow-[0_1px_5px_rgba(15,23,42,0.12)] transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/22 dark:shadow-[0_2px_10px_rgba(2,6,23,0.4)]"
            style={{
              transform: isSplitMode ? "translateX(100%)" : "translateX(0%)",
            }}
          />
          {SOURCE_MODES.map(({ label, split }) => (
            <button
              key={label}
              type="button"
              aria-pressed={split === isSplitMode}
              onClick={() => {
                if (split === isSplitMode) return;
                onSourceModeChange(split ? "song" : mixSourceMode);
              }}
              className={`relative z-10 min-w-[60px] cursor-pointer rounded-full px-3.5 py-1 text-[11px] font-semibold transition-colors duration-250 focus-visible:outline-2 focus-visible:outline-blue-500 ${
                split === isSplitMode
                  ? "text-[#111626] dark:text-white"
                  : "text-[#59647d] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Unified ChatGPT-style prompt & attachment box */}
      <div
        className={`soft-row rounded-[24px] px-4 pt-2.5 pb-2.5 transition-all duration-200 focus-within:border-[#1348d8]/40 dark:focus-within:border-[#93c5fd]/50 ${
          isDraggingOver ? "border-[#1348d8] bg-white/80 dark:border-[#60a5fa] dark:bg-[#3b82f6]/18" : ""
        }`}
      >
        <div
          className="mb-2.5 overflow-hidden rounded-2xl transition-[height] duration-350 ease-[cubic-bezier(0.22,1,0.36,1)]"
          style={sourceViewportHeight ? { height: `${sourceViewportHeight}px` } : undefined}
        >
          <div
            className="flex w-[200%] items-start transition-transform duration-350 ease-[cubic-bezier(0.22,1,0.36,1)]"
            style={{
              transform: isSplitMode ? "translateX(-50%)" : "translateX(0%)",
            }}
          >
            <div
              ref={mixPaneRef}
              inert={isSplitMode}
              className={`w-1/2 shrink-0 transition-all duration-350 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                isSplitMode ? "scale-[0.97] opacity-0" : "scale-100 opacity-100"
              }`}
            >
            {mixSourceMode !== "demo" ? (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {STEM_ORDER.map((stemKey) => {
                  const meta = STEM_META[stemKey];
                  const StemIcon = STEM_ICONS[stemKey];
                  const file = stems[stemKey];
                  const downloadId = file === undefined ? activeSeparationId : undefined;
                  const isRowDrag = draggingStem === stemKey;

                  if (file || downloadId) {
                    const filename = file?.name ?? `${stemKey}.wav`;
                    const bytes = file?.size ?? separatedSizes?.[stemKey];
                    const fileFormat = file ? audioFileFormat(file) : "WAV";
                    const sizeLabel = bytes === undefined ? null : formatCompactSize(bytes);
                    return (
                      <div
                        key={stemKey}
                        onDragEnter={(e) => {
                          e.preventDefault();
                          if (e.dataTransfer.types.includes("Files")) {
                            setDraggingStem(stemKey);
                          }
                        }}
                        onDragOver={(e) => {
                          e.preventDefault();
                          e.dataTransfer.dropEffect = "copy";
                        }}
                        onDragLeave={() =>
                          setDraggingStem((p) => (p === stemKey ? null : p))
                        }
                        onDrop={(e) => handleSingleStemDrop(e, stemKey)}
                        className={`group flex h-[52px] min-w-0 items-center justify-between gap-1 rounded-2xl border px-2 transition-all duration-200 sm:px-2.5 ${
                          isRowDrag
                            ? "border-[#1348d8] bg-[#e3ecff] dark:border-[#93c5fd] dark:bg-[#3b82f6]/25"
                            : "border-[#1348d8]/25 bg-white/80 shadow-[0_4px_12px_rgba(19,72,216,0.1)] dark:border-[#93c5fd]/35 dark:bg-white/10 dark:shadow-[0_6px_16px_rgba(37,99,235,0.22)]"
                        }`}
                      >
                        <div className="flex min-w-0 items-center gap-1.5">
                          <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-xl bg-[#1348d8] text-white shadow-[0_3px_8px_rgba(19,72,216,0.3)] max-[360px]:hidden sm:h-7 sm:w-7 dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_3px_10px_rgba(59,130,246,0.45)]">
                            <StemIcon className="h-3.5 w-3.5" aria-hidden="true" />
                          </div>
                          <div className="min-w-0">
                            <p className="truncate text-[11.5px] leading-tight font-semibold text-[#111626] dark:text-white">
                              {meta.label}
                            </p>
                            <p className="font-mono-num mt-0.5 flex flex-wrap gap-x-1.5 text-[9.5px] leading-3 text-[#4b556b] dark:text-blue-100/75">
                              <span>{fileFormat}</span>
                              {sizeLabel && <span className="whitespace-nowrap">{sizeLabel}</span>}
                            </p>
                          </div>
                        </div>
                        <div className="flex shrink-0 items-center gap-0.5">
                          {downloadId && (
                            <a
                              href={`/api/separations/${encodeURIComponent(downloadId)}/stems/${stemKey}`}
                              download={filename}
                              aria-label={`Unduh ${meta.label}`}
                              className="flex h-6 w-5 shrink-0 items-center justify-center rounded-full text-[#1348d8] transition-colors hover:bg-[#1348d8]/12 sm:w-6 dark:text-[#93c5fd] dark:hover:bg-white/15"
                            >
                              <Download className="h-3.5 w-3.5" aria-hidden="true" />
                            </a>
                          )}
                          <button
                            type="button"
                            onClick={() => onStemChange(stemKey, null)}
                            aria-label={`Hapus ${meta.label}`}
                            className="flex h-6 w-5 cursor-pointer items-center justify-center rounded-full text-[#59647d] transition-colors hover:bg-[#0f172a]/8 hover:text-[#111626] sm:w-6 dark:text-blue-100/65 dark:hover:bg-white/15 dark:hover:text-white"
                          >
                            <X className="h-3 w-3" aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    );
                  }

                  return (
                    <label
                      key={stemKey}
                      onDragEnter={(e) => {
                        e.preventDefault();
                        if (e.dataTransfer.types.includes("Files")) {
                          setDraggingStem(stemKey);
                        }
                      }}
                      onDragOver={(e) => {
                        e.preventDefault();
                        e.dataTransfer.dropEffect = "copy";
                      }}
                      onDragLeave={() =>
                        setDraggingStem((p) => (p === stemKey ? null : p))
                      }
                      onDrop={(e) => handleSingleStemDrop(e, stemKey)}
                      className={`group flex h-[52px] min-w-0 cursor-pointer items-center justify-between gap-1.5 rounded-2xl border border-dashed px-2.5 transition-all duration-200 active:scale-[0.98] ${
                        isRowDrag
                          ? "border-[#1348d8] bg-[#eef3fd] text-[#1348d8] dark:border-[#93c5fd] dark:bg-[#3b82f6]/22 dark:text-white"
                          : "border-[#0f172a]/16 bg-white/45 text-[#434d63] hover:border-[#1348d8]/50 hover:bg-white/75 dark:border-white/22 dark:bg-white/5 dark:text-blue-100/80 dark:hover:border-[#93c5fd]/55 dark:hover:bg-white/10"
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <div
                          className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-xl transition-colors duration-200 ${
                            isRowDrag
                              ? "bg-[#1348d8] text-white dark:bg-[#3b82f6]"
                              : "bg-[#0f172a]/7 text-[#4b556b] group-hover:bg-[#1348d8]/12 group-hover:text-[#1348d8] dark:bg-white/10 dark:text-blue-100/75 dark:group-hover:bg-[#3b82f6]/30 dark:group-hover:text-white"
                          }`}
                        >
                          <StemIcon className="h-3.5 w-3.5" aria-hidden="true" />
                        </div>
                        <div className="min-w-0">
                          <p className="truncate text-[11.5px] leading-tight font-semibold text-[#1c2336] group-hover:text-[#111626] dark:text-white/90 dark:group-hover:text-white">
                            {meta.label}
                          </p>
                          <p className="mt-0.5 truncate text-[9.5px] leading-tight text-[#59647d] dark:text-blue-200/55">
                            {isRowDrag ? "Lepas" : "Pilih file"}
                          </p>
                        </div>
                      </div>
                      <Plus
                        className="h-3.5 w-3.5 shrink-0 text-[#59647d] transition-colors group-hover:text-[#1348d8] dark:text-blue-200/55 dark:group-hover:text-[#93c5fd]"
                        aria-hidden="true"
                      />
                      <input
                        type="file"
                        accept=".wav,.flac,.ogg,.aiff,.aif,audio/*"
                        aria-label={`Upload ${meta.label}`}
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0] ?? null;
                          if (f) onStemChange(stemKey, f);
                          e.target.value = "";
                        }}
                      />
                    </label>
                  );
                })}
              </div>
            ) : (
              <div className="flex h-[52px] items-center gap-2.5 rounded-2xl border border-[#0f172a]/10 bg-white/60 px-3 dark:border-white/15 dark:bg-white/8">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-xl bg-[#1348d8] text-white shadow-[0_3px_8px_rgba(19,72,216,0.3)] dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb]">
                  <Disc3 className="h-3.5 w-3.5" aria-hidden="true" />
                </div>
                <div className="min-w-0 flex-1">
                  <label htmlFor="composer-demo-select" className="sr-only">
                    Pilih lagu demo
                  </label>
                  <select
                    id="composer-demo-select"
                    value={selectedDemoSong}
                    onChange={(e) => onSelectDemoSong(e.target.value)}
                    className="w-full cursor-pointer truncate bg-transparent text-[12.5px] font-semibold text-[#111626] focus:outline-none dark:text-white"
                  >
                    {demoSongs.map((song) => (
                      <option key={song} value={song}>
                        {song}
                      </option>
                    ))}
                  </select>
                </div>
                <span className="hidden shrink-0 rounded-full bg-[#0f172a]/8 px-2 py-0.5 font-mono-num text-[9.5px] font-semibold text-[#434d63] uppercase dark:border dark:border-white/15 dark:bg-white/10 dark:text-blue-100/80 sm:inline-block">
                  4 Stem
                </span>
              </div>
            )}
            </div>
            <div
              ref={splitPaneRef}
              inert={!isSplitMode}
              className={`w-1/2 shrink-0 transition-all duration-350 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                isSplitMode ? "scale-100 opacity-100" : "scale-[0.97] opacity-0"
              }`}
            >
              <div className="flex min-h-[52px] flex-col justify-center rounded-2xl border border-[#0f172a]/10 bg-white/60 px-2.5 py-1.5 dark:border-white/15 dark:bg-white/8">
                <div className="flex items-center gap-2">
                  <label className={`flex min-w-0 flex-1 items-center gap-2 rounded-lg has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-blue-500 ${songPickerDisabled ? "opacity-70" : "cursor-pointer"}`}>
                    <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-xl bg-[#1348d8] text-white dark:bg-[#2563eb]">
                      <Music2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </span>
                    <span className="min-w-0">
                      <span className="block truncate text-[12.5px] leading-tight font-semibold text-[#111626] dark:text-white">
                        {songFile?.name ?? "Pilih satu lagu"}
                      </span>
                      <span className="mt-0.5 block text-[10px] leading-tight text-[#59647d] dark:text-blue-100/65">
                        {songFile
                          ? `${audioFileFormat(songFile)} · ${formatCompactSize(songFile.size)}`
                          : "WAV atau FLAC"}
                      </span>
                    </span>
                    <input
                      ref={songInputRef}
                      type="file"
                      accept=".wav,.flac,audio/wav,audio/flac"
                      aria-label="Pilih file lagu"
                      disabled={songPickerDisabled}
                      className="sr-only"
                      onChange={(e) => {
                        const file = e.currentTarget.files?.[0];
                        if (file) onSongChange(file);
                        e.currentTarget.value = "";
                      }}
                    />
                  </label>
                  {songFile && (
                    <button
                      type="button"
                      disabled={separationBusy || isSubmitting}
                      onClick={() => onSongChange(null)}
                      aria-label={`Hapus ${songFile.name}`}
                      className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-[#59647d] transition-colors hover:bg-[#0f172a]/8 hover:text-[#111626] disabled:cursor-default disabled:opacity-40 dark:text-blue-100/65 dark:hover:bg-white/15 dark:hover:text-white"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={!songFile || songPickerDisabled || separationReady}
                    onClick={onSeparateSong}
                    aria-label={
                      separationBusy
                        ? "Memisahkan stem"
                        : separationReady
                          ? "Stem siap di-mix"
                          : "Pisahkan lagu menjadi 4 stem"
                    }
                    className={`flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full transition-all duration-200 focus:outline-none focus-visible:ring-4 focus-visible:ring-[#1348d8]/25 ${
                      separationReady
                        ? "cursor-default bg-[#1348d8]/15 text-[#1348d8] dark:bg-[#3b82f6]/25 dark:text-[#93c5fd]"
                        : "bg-[#1348d8] text-white shadow-[0_6px_16px_rgba(19,72,216,0.3)] hover:scale-105 hover:bg-[#0f3ab3] active:scale-95 disabled:scale-100 disabled:cursor-not-allowed disabled:bg-[#0f172a]/18 disabled:text-[#59647d] disabled:shadow-none dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_6px_18px_rgba(59,130,246,0.45)] dark:disabled:bg-white/18 dark:disabled:bg-none dark:disabled:text-white/50"
                    }`}
                  >
                    {separationBusy ? (
                      <Loader2 className="h-4 w-4 animate-spin-calm" aria-hidden="true" />
                    ) : separationReady ? (
                      <Check className="h-4 w-4 stroke-[2.5]" aria-hidden="true" />
                    ) : (
                      <ArrowRight className="h-4 w-4 stroke-[2.5]" aria-hidden="true" />
                    )}
                  </button>
                </div>
                {separationMessage && (
                  <div className="mt-1.5 flex items-center justify-between gap-2">
                    <p
                      role="status"
                      className={`line-clamp-2 text-[11px] leading-3.5 sm:truncate ${
                        separationError && !separationBusy
                          ? "text-red-700 dark:text-red-300"
                          : "text-[#59647d] dark:text-blue-100/75"
                      }`}
                    >
                      {separationMessage}
                    </p>
                    {separationReady && onRateSplit && (
                      <div className="flex shrink-0 items-center gap-1">
                        <span className="meta-tracked text-[9px]">Nilai</span>
                        <FeedbackButtons
                          rating={splitFeedbackRating}
                          disabled={savingSplitFeedback}
                          onRate={onRateSplit}
                          contextLabel="hasil split"
                          size="sm"
                        />
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Prompt textarea (greyed out in Split mode since stem separation does not use text prompts) */}
        <label htmlFor="mixing-prompt" className="sr-only">
          Instruksi mixing
        </label>
        <textarea
          id="mixing-prompt"
          rows={3}
          disabled={isSplitMode}
          value={prompt}
          onChange={(e) => onPromptChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (canSubmit && !isSubmitting) {
                onSubmit();
              }
            }
          }}
          placeholder={
            isSplitMode
              ? "Pemisahan stem tidak memerlukan prompt..."
              : "Deskripsikan keseimbangan mix yang diinginkan..."
          }
          className={`block h-[60px] w-full resize-none bg-transparent text-[14px] leading-relaxed font-medium text-[#111626] transition-opacity duration-300 placeholder:text-[#6b758c] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45 ${
            isSplitMode ? "cursor-not-allowed select-none opacity-35" : "opacity-100"
          }`}
        />

        {/* Minimal ChatGPT-style footer: [+] ... [Model v] [↑] */}
        <div className="mt-2 flex items-center justify-between gap-2 border-t border-[#0f172a]/8 pt-2.5 dark:border-white/12">
          {/* Left: '+' menu button */}
          <div ref={attachPopoverRef} className="relative">
            <button
              type="button"
              onClick={() => {
                setAttachMenuOpen((prev) => !prev);
                setModelMenuOpen(false);
              }}
              aria-haspopup="menu"
              aria-expanded={attachMenuOpen}
              aria-label="Menu lampiran audio"
              className={`flex h-9 w-9 cursor-pointer items-center justify-center rounded-full transition-all duration-150 active:scale-95 ${
                attachMenuOpen
                  ? "bg-[#0f172a]/12 text-[#111626] dark:bg-white/18 dark:text-white"
                  : "text-[#333c52] hover:bg-[#0f172a]/8 hover:text-[#111626] dark:text-blue-100/80 dark:hover:bg-white/12 dark:hover:text-white"
              }`}
            >
              <Plus
                className={`h-[18px] w-[18px] transition-transform duration-200 ${
                  attachMenuOpen ? "rotate-45" : ""
                }`}
                aria-hidden="true"
              />
            </button>

            {attachMenuOpen &&
              createPortal(
                <div
                  ref={attachMenuPortalRef}
                  role="menu"
                  style={{
                    position: "fixed",
                    top: attachCoords?.top ?? 0,
                    left: attachCoords?.left ?? 0,
                    visibility: attachCoords ? "visible" : "hidden",
                  }}
                  className={`glass-popover z-[70] w-44 overflow-hidden rounded-2xl p-1.5 ${
                    attachCoords?.placement === "down"
                      ? "animate-popover-enter-down"
                      : "animate-popover-enter"
                  }`}
                >
                  <button
                    type="button"
                    role="menuitem"
                    disabled={isSplitMode && songPickerDisabled}
                    onClick={() => {
                      setAttachMenuOpen(false);
                      (isSplitMode ? songInputRef : batchInputRef).current?.click();
                    }}
                    className="flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[12.5px] font-medium text-[#111626] transition-colors hover:bg-[#eef3fd] disabled:cursor-default disabled:opacity-45 dark:text-white dark:hover:bg-white/12"
                  >
                    <Upload className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                    <span>Upload</span>
                  </button>
                  {demoSongs.length > 0 && (
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setAttachMenuOpen(false);
                        onSourceModeChange("demo");
                      }}
                      className="flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[12.5px] font-medium text-[#111626] transition-colors hover:bg-[#eef3fd] dark:text-white dark:hover:bg-white/12"
                    >
                      <Disc3 className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                      <span>Demo</span>
                    </button>
                  )}
                  {!isSplitMode && canClearSource && (
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setAttachMenuOpen(false);
                        onClearAllStems();
                      }}
                      className="flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[12.5px] font-medium text-red-700 transition-colors hover:bg-red-50 dark:text-red-300 dark:hover:bg-red-500/20"
                    >
                      <Trash2 className="h-4 w-4" aria-hidden="true" />
                      <span>Hapus Semua</span>
                    </button>
                  )}
                </div>,
                document.body
              )}
          </div>

          {/* Right: inline Model selector + circular icon-only ↑ submit button */}
          <div
            className={`flex items-center gap-1.5 transition-opacity duration-300 ${
              isSplitMode ? "opacity-45" : "opacity-100"
            }`}
          >
            <div ref={modelPopoverRef} className="relative">
              <button
                type="button"
                disabled={models.length === 0 || isSplitMode}
                onClick={() => {
                  setModelMenuOpen((prev) => !prev);
                  setAttachMenuOpen(false);
                }}
                aria-haspopup="listbox"
                aria-expanded={modelMenuOpen}
                aria-label="Pilih model"
                className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1.5 text-[12px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                  modelMenuOpen
                    ? "bg-[#0f172a]/10 text-[#111626] dark:bg-white/16 dark:text-white"
                    : "text-[#3d475e] hover:bg-[#0f172a]/7 hover:text-[#111626] dark:text-blue-100/80 dark:hover:bg-white/10 dark:hover:text-white"
                }`}
              >
                <span className="max-w-[165px] truncate">
                  {shortModelTriggerLabel(selectedModel)}
                </span>
                <ChevronDown
                  className={`h-3.5 w-3.5 shrink-0 text-[#59647d] transition-transform duration-200 dark:text-blue-200/70 ${
                    modelMenuOpen && modelCoords?.placement === "up" ? "rotate-180" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {modelMenuOpen &&
                models.length > 0 &&
                createPortal(
                  <div
                    ref={modelMenuPortalRef}
                    role="listbox"
                    aria-label="Daftar model"
                    style={{
                      position: "fixed",
                      top: modelCoords?.top ?? 0,
                      left: modelCoords?.left ?? 0,
                      visibility: modelCoords ? "visible" : "hidden",
                    }}
                    className={`glass-popover z-[70] w-68 overflow-hidden rounded-2xl p-1.5 ${
                      modelCoords?.placement === "down"
                        ? "animate-popover-enter-down"
                        : "animate-popover-enter"
                    }`}
                  >
                    <p className="px-2.5 pt-1.5 pb-1 text-[10px] font-semibold tracking-[0.16em] text-[#59647d] uppercase dark:text-blue-200/55">
                      Model
                    </p>
                    <div
                      ref={modelListRef}
                      style={
                        modelCoords
                          ? { maxHeight: `${modelCoords.maxListHeight}px` }
                          : undefined
                      }
                      className="space-y-0.5 overflow-y-auto"
                    >
                      {models.map((m) => {
                        const active = m.id === selectedModel?.id;
                        const subtitle = modelSubtitle(m);
                        return (
                          <button
                            key={m.id}
                            type="button"
                            role="option"
                            aria-selected={active}
                            onClick={() => {
                              onSelectModel(m.id);
                              setModelMenuOpen(false);
                            }}
                            className={`flex w-full cursor-pointer items-center justify-between gap-2.5 rounded-xl px-2.5 py-2 text-left transition-colors ${
                              active
                                ? "bg-[#e8effd] text-[#111626] dark:bg-[#19337a] dark:text-white"
                                : "text-[#111626] hover:bg-[#f2f6fc] dark:text-blue-50/90 dark:hover:bg-white/10 dark:hover:text-white"
                            }`}
                          >
                            <div className="min-w-0">
                              <p className="truncate text-[12.5px] font-semibold">
                                {m.label}
                              </p>
                              {subtitle && (
                                <p className="mt-0.5 truncate text-[10.5px] text-[#59647d] dark:text-blue-200/65">
                                  {subtitle}
                                </p>
                              )}
                            </div>
                            {active && (
                              <Check
                                className="h-4 w-4 shrink-0 text-[#1348d8] dark:text-[#93c5fd]"
                                aria-hidden="true"
                              />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>,
                  document.body
                )}
            </div>

            <button
              type="button"
              disabled={!canSubmit || isSubmitting}
              onClick={onSubmit}
              aria-label={isSubmitting ? "Memproses" : "Mulai mix"}
              data-tip="Enter kirim · Shift+Enter baris baru"
              data-tip-align="right"
              className="relative flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full bg-[#1348d8] text-white shadow-[0_6px_16px_rgba(19,72,216,0.3)] transition-all duration-150 hover:scale-105 hover:bg-[#0f3ab3] active:scale-95 focus:outline-none focus-visible:ring-4 focus-visible:ring-[#1348d8]/25 disabled:scale-100 disabled:cursor-not-allowed disabled:bg-[#0f172a]/18 disabled:text-[#59647d] disabled:shadow-none dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_6px_18px_rgba(59,130,246,0.45)] dark:disabled:bg-white/18 dark:disabled:bg-none dark:disabled:text-white/50"
            >
              {isSubmitting ? (
                <Loader2
                  className="h-4 w-4 animate-spin-calm"
                  aria-hidden="true"
                />
              ) : (
                <ArrowUp className="h-4 w-4 stroke-[2.5]" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}

export function PresetPromptsCard({
  presetPrompts,
  activePrompt,
  onSelectPrompt,
}: PresetPromptsCardProps) {
  if (presetPrompts.length === 0) return null;

  return (
    <section className="soft-card flex flex-1 flex-col rounded-[28px] p-5">
      <div className="mb-3.5 flex items-center justify-between gap-2">
        <h2 className="eyebrow-label">Quick Prompts</h2>
      </div>

      <div className="flex flex-1 flex-col justify-between gap-2">
        {presetPrompts.map((item, idx) => {
          const active = activePrompt.trim() === item.trim();
          const styleMeta = PRESET_STYLE_META[idx] ?? {
            Icon: Music2,
            tag: `Preset 0${idx + 1}`,
          };
          const PresetIcon = styleMeta.Icon;

          return (
            <button
              key={item}
              type="button"
              onClick={() => onSelectPrompt(item)}
              className={`soft-row group flex w-full cursor-pointer items-center justify-between gap-3 rounded-2xl p-2.5 pr-3.5 text-left transition-all duration-200 hover:border-[#1348d8]/40 hover:bg-white/75 active:scale-[0.99] dark:hover:border-[#93c5fd]/40 dark:hover:bg-white/10 ${
                active
                  ? "border-[#1348d8]/35 bg-white/80 ring-1 ring-[#1348d8]/35 dark:border-[#93c5fd]/50 dark:bg-white/12 dark:ring-[#60a5fa]/40"
                  : ""
              }`}
            >
              <div className="flex min-w-0 items-center gap-3">
                <div
                  className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl transition-all duration-200 group-hover:scale-105 ${
                    active
                      ? "bg-[#1348d8] text-white shadow-xs dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_4px_14px_rgba(59,130,246,0.45)]"
                      : "bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/14 dark:bg-white/10 dark:text-[#93c5fd]"
                  }`}
                  aria-hidden="true"
                >
                  <PresetIcon className="h-[17px] w-[17px]" />
                </div>
                <div className="min-w-0">
                  <p className="truncate text-[12.5px] font-semibold text-[#111626] dark:text-white">
                    {item}
                  </p>
                  <p className="meta-tracked mt-0.5">
                    {styleMeta.tag}
                    {active ? " · Aktif" : ""}
                  </p>
                </div>
              </div>
              <ArrowUpRight
                className={`h-4 w-4 shrink-0 transition-all duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 ${
                  active
                    ? "text-[#1348d8] dark:text-[#93c5fd]"
                    : "text-[#6b758c] group-hover:text-[#1348d8] dark:text-blue-200/55 dark:group-hover:text-white"
                }`}
                aria-hidden="true"
              />
            </button>
          );
        })}
      </div>
    </section>
  );
}
