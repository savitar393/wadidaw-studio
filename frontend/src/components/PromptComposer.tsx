import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  ArrowUpRight,
  AudioWaveform,
  Check,
  ChevronDown,
  Disc3,
  Drum,
  Guitar,
  Headphones,
  Loader2,
  Mic2,
  Music2,
  Plus,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  STEM_META,
  STEM_ORDER,
  type MixResponse,
  type ModelInfo,
  type StemKey,
} from "../types/api";

interface PromptComposerProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  models: ModelInfo[];
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
  sourceMode: "upload" | "demo";
  onSourceModeChange: (mode: "upload" | "demo") => void;
  stems: Partial<Record<StemKey, File>>;
  onStemChange: (stem: StemKey, file: File | null) => void;
  onBatchDrop: (files: FileList | File[]) => void;
  onClearAllStems: () => void;
  demoSongs: string[];
  selectedDemoSong: string;
  onSelectDemoSong: (song: string) => void;
  mixResult: MixResponse | null;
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
];

function modelSubtitle(m: ModelInfo): string | null {
  if (m.is_default && m.id.startsWith("production:")) {
    return "Current Best Model";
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
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function PromptComposer({
  prompt,
  onPromptChange,
  models,
  selectedModelId,
  onSelectModel,
  sourceMode,
  onSourceModeChange,
  stems,
  onStemChange,
  onBatchDrop,
  onClearAllStems,
  demoSongs,
  selectedDemoSong,
  onSelectDemoSong,
  mixResult,
  isSubmitting,
  canSubmit,
  onSubmit,
}: PromptComposerProps) {
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [attachMenuOpen, setAttachMenuOpen] = useState(false);
  const [isDraggingOver, setIsDraggingOver] = useState(false);
  const [draggingStem, setDraggingStem] = useState<StemKey | null>(null);

  const modelPopoverRef = useRef<HTMLDivElement | null>(null);
  const attachPopoverRef = useRef<HTMLDivElement | null>(null);
  const batchInputRef = useRef<HTMLInputElement | null>(null);
  const dragCounterRef = useRef(0);

  const selectedModel =
    models.find((m) => m.id === selectedModelId) ?? models[0];
  const loadedCount = STEM_ORDER.filter((s) => Boolean(stems[s])).length;

  useEffect(() => {
    if (!modelMenuOpen && !attachMenuOpen) return;
    function handleOutsideClick(e: MouseEvent) {
      const target = e.target as Node;
      if (
        modelMenuOpen &&
        modelPopoverRef.current &&
        !modelPopoverRef.current.contains(target)
      ) {
        setModelMenuOpen(false);
      }
      if (
        attachMenuOpen &&
        attachPopoverRef.current &&
        !attachPopoverRef.current.contains(target)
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
    if (sourceMode !== "upload") onSourceModeChange("upload");
    if (dropped.length > 1) {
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
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="eyebrow-label">Instruksi Mixing</h2>
        <span className="meta-tracked">
          {sourceMode === "demo" ? "Demo" : `${loadedCount}/4 Stem`}
        </span>
      </div>

      {/* Unified ChatGPT-style prompt & attachment box */}
      <div
        className={`soft-row rounded-[24px] px-4 pt-3.5 pb-2.5 transition-all duration-200 focus-within:border-[#1348d8]/40 dark:focus-within:border-[#93c5fd]/50 ${
          isDraggingOver ? "border-[#1348d8] bg-white/80 dark:border-[#60a5fa] dark:bg-[#3b82f6]/18" : ""
        }`}
      >
        {/* Uniform tactile stem upload boxes */}
        {sourceMode === "upload" ? (
          <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {STEM_ORDER.map((stemKey) => {
              const meta = STEM_META[stemKey];
              const StemIcon = STEM_ICONS[stemKey];
              const file = stems[stemKey];
              const isRowDrag = draggingStem === stemKey;
              const measuredDb = mixResult?.loudness_measured_db[stemKey];

              if (file) {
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
                    title={`${meta.label}: ${file.name} (${formatCompactSize(file.size)})`}
                    className={`group flex h-[52px] min-w-0 items-center justify-between gap-1.5 rounded-2xl border px-2.5 transition-all duration-200 ${
                      isRowDrag
                        ? "border-[#1348d8] bg-[#e3ecff] dark:border-[#93c5fd] dark:bg-[#3b82f6]/25"
                        : "border-[#1348d8]/25 bg-white/80 shadow-[0_4px_12px_rgba(19,72,216,0.1)] dark:border-[#93c5fd]/35 dark:bg-white/10 dark:shadow-[0_6px_16px_rgba(37,99,235,0.22)]"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-xl bg-[#1348d8] text-white shadow-[0_3px_8px_rgba(19,72,216,0.3)] dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_3px_10px_rgba(59,130,246,0.45)]">
                        <StemIcon className="h-3.5 w-3.5" aria-hidden="true" />
                      </div>
                      <div className="min-w-0">
                        <p className="truncate text-[11.5px] leading-tight font-semibold text-[#111626] dark:text-white">
                          {meta.label}
                        </p>
                        <p className="font-mono-num mt-0.5 truncate text-[9.5px] leading-tight text-[#4b556b] dark:text-blue-100/75">
                          {measuredDb !== undefined
                            ? `${measuredDb.toFixed(1)} dB`
                            : formatCompactSize(file.size)}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onStemChange(stemKey, null)}
                      aria-label={`Hapus ${meta.label}`}
                      className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded-full text-[#59647d] transition-colors hover:bg-[#0f172a]/8 hover:text-[#111626] dark:text-blue-100/65 dark:hover:bg-white/15 dark:hover:text-white"
                    >
                      <X className="h-3 w-3" aria-hidden="true" />
                    </button>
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
          <div className="mb-3 flex h-[52px] items-center gap-2.5 rounded-2xl border border-[#0f172a]/10 bg-white/60 px-3 dark:border-white/15 dark:bg-white/8">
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

        {/* Drag feedback banner */}
        {isDraggingOver && (
          <div className="mb-2.5 rounded-xl border border-dashed border-[#1348d8] bg-[#eef3fd] px-3 py-1.5 text-center text-[11px] font-semibold text-[#1348d8] dark:border-[#93c5fd] dark:bg-[#3b82f6]/20 dark:text-white">
            Lepaskan berkas stem di sini
          </div>
        )}

        {/* Prompt textarea */}
        <label htmlFor="mixing-prompt" className="sr-only">
          Instruksi mixing
        </label>
        <textarea
          id="mixing-prompt"
          rows={2}
          value={prompt}
          onChange={(e) => onPromptChange(e.target.value)}
          onKeyDown={(e) => {
            if (
              (e.ctrlKey || e.metaKey) &&
              e.key === "Enter" &&
              canSubmit &&
              !isSubmitting
            ) {
              e.preventDefault();
              onSubmit();
            }
          }}
          placeholder="Deskripsikan keseimbangan mix yang diinginkan..."
          className="w-full resize-none bg-transparent text-[14px] leading-relaxed font-medium text-[#111626] placeholder:text-[#6b758c] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45"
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
              aria-label="Menu lampiran stem"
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

            {attachMenuOpen && (
              <div
                role="menu"
                className="glass-popover animate-popover-enter absolute bottom-full left-0 z-40 mb-2 w-44 overflow-hidden rounded-2xl p-1.5"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setAttachMenuOpen(false);
                    batchInputRef.current?.click();
                  }}
                  className="flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[12.5px] font-medium text-[#111626] transition-colors hover:bg-[#eef3fd] dark:text-white dark:hover:bg-white/12"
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
                      onSourceModeChange(sourceMode === "demo" ? "upload" : "demo");
                    }}
                    className="flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[12.5px] font-medium text-[#111626] transition-colors hover:bg-[#eef3fd] dark:text-white dark:hover:bg-white/12"
                  >
                    <Disc3 className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                    <span>{sourceMode === "demo" ? "Upload Stem" : "Lagu Demo"}</span>
                  </button>
                )}
                {sourceMode === "upload" && loadedCount > 0 && (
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
              </div>
            )}
          </div>

          {/* Right: inline Model selector + circular icon-only ↑ submit button */}
          <div className="flex items-center gap-1.5">
            <div ref={modelPopoverRef} className="relative">
              <button
                type="button"
                disabled={models.length === 0}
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
                    modelMenuOpen ? "rotate-180" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {modelMenuOpen && models.length > 0 && (
                <div
                  role="listbox"
                  aria-label="Daftar model"
                  className="glass-popover animate-popover-enter absolute right-0 bottom-full z-40 mb-2 w-68 overflow-hidden rounded-2xl p-1.5"
                >
                  <p className="px-2.5 pt-1.5 pb-1 text-[10px] font-semibold tracking-[0.16em] text-[#59647d] uppercase dark:text-blue-200/55">
                    Model
                  </p>
                  <div className="max-h-64 space-y-0.5 overflow-y-auto">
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
                </div>
              )}
            </div>

            <button
              type="button"
              disabled={!canSubmit || isSubmitting}
              onClick={onSubmit}
              aria-label={isSubmitting ? "Memproses" : "Mulai mix"}
              title="Mulai mix (Ctrl+Enter)"
              className="flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full bg-[#1348d8] text-white shadow-[0_6px_16px_rgba(19,72,216,0.3)] transition-all duration-150 hover:scale-105 hover:bg-[#0f3ab3] active:scale-95 focus:outline-none focus-visible:ring-4 focus-visible:ring-[#1348d8]/25 disabled:scale-100 disabled:cursor-not-allowed disabled:bg-[#0f172a]/18 disabled:text-[#59647d] disabled:shadow-none dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_6px_18px_rgba(59,130,246,0.45)] dark:disabled:bg-white/18 dark:disabled:bg-none dark:disabled:text-white/50"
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
