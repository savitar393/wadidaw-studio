import { useRef } from "react";
import { CheckCircle2, Disc3, FolderUp, Upload, X } from "lucide-react";
import { STEM_META, STEM_ORDER, type StemKey } from "../types/api";

interface StemUploaderProps {
  sourceMode: "upload" | "demo";
  onSourceModeChange: (mode: "upload" | "demo") => void;
  stems: Partial<Record<StemKey, File>>;
  onStemChange: (stem: StemKey, file: File | null) => void;
  onBatchDrop: (files: FileList) => void;
  demoSongs: string[];
  selectedDemoSong: string;
  onSelectDemoSong: (song: string) => void;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(0)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function StemUploader({
  sourceMode,
  onSourceModeChange,
  stems,
  onStemChange,
  onBatchDrop,
  demoSongs,
  selectedDemoSong,
  onSelectDemoSong,
}: StemUploaderProps) {
  const batchInputRef = useRef<HTMLInputElement | null>(null);
  const loadedCount = STEM_ORDER.filter((s) => Boolean(stems[s])).length;

  return (
    <section className="rounded-xl border border-[#262d3b] bg-[#161a22] p-4 sm:p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            1. Sumber Audio 4 Stem
          </h2>
          <p className="text-xs text-slate-400">
            Format WAV atau FLAC (stereo/mono), diselaraskan otomatis ke 44.1 kHz
          </p>
        </div>

        <div
          className="inline-flex rounded-lg border border-[#2a3140] bg-[#0e1116] p-0.5 text-xs"
          role="tablist"
          aria-label="Mode sumber audio"
        >
          <button
            type="button"
            role="tab"
            aria-selected={sourceMode === "upload"}
            onClick={() => onSourceModeChange("upload")}
            className={`cursor-pointer rounded-md px-3 py-1.5 font-medium transition-colors ${
              sourceMode === "upload"
                ? "bg-[#232a38] text-slate-100"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Unggah WAV/FLAC
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={sourceMode === "demo"}
            disabled={demoSongs.length === 0}
            onClick={() => onSourceModeChange("demo")}
            title={
              demoSongs.length === 0
                ? "Folder data/raw/musdb18hq/test tidak tersedia di mesin lokal"
                : "Pilih lagu test MUSDB18-HQ"
            }
            className={`cursor-pointer rounded-md px-3 py-1.5 font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              sourceMode === "demo"
                ? "bg-[#232a38] text-slate-100"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Demo MUSDB18 ({demoSongs.length})
          </button>
        </div>
      </div>

      {sourceMode === "upload" ? (
        <div className="space-y-3">
          <div className="flex items-center justify-between rounded-lg border border-dashed border-[#30394b] bg-[#11151d] px-3 py-2.5">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <FolderUp className="h-4 w-4 text-sky-400" aria-hidden="true" />
              <span>
                Pilih 4 berkas sekaligus (<code className="text-slate-200">vocals</code>,{" "}
                <code className="text-slate-200">drums</code>,{" "}
                <code className="text-slate-200">bass</code>,{" "}
                <code className="text-slate-200">other</code>)
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="font-mono-num text-xs text-slate-400">
                {loadedCount}/4
              </span>
              <input
                ref={batchInputRef}
                type="file"
                accept=".wav,.flac,.ogg,.aiff,.aif,audio/*"
                multiple
                className="hidden"
                onChange={(e) => {
                  if (e.target.files && e.target.files.length > 0) {
                    onBatchDrop(e.target.files);
                    e.target.value = "";
                  }
                }}
              />
              <button
                type="button"
                onClick={() => batchInputRef.current?.click()}
                className="cursor-pointer rounded-md border border-[#323c50] bg-[#1c2330] px-2.5 py-1 text-xs font-medium text-slate-200 transition-colors hover:border-sky-400/60 hover:text-white"
              >
                Pilih Sekaligus
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {STEM_ORDER.map((stemKey) => {
              const meta = STEM_META[stemKey];
              const file = stems[stemKey];
              return (
                <div
                  key={stemKey}
                  onDragOver={(e) => {
                    e.preventDefault();
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    if (e.dataTransfer.files.length > 1) {
                      onBatchDrop(e.dataTransfer.files);
                    } else if (e.dataTransfer.files[0]) {
                      onStemChange(stemKey, e.dataTransfer.files[0]);
                    }
                  }}
                  className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2.5 transition-colors ${
                    file
                      ? "border-emerald-500/40 bg-emerald-500/5"
                      : "border-[#2a3140] bg-[#12161f] hover:border-[#3c465c]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className={`h-2 w-2 rounded-full ${meta.dotClass}`} aria-hidden="true" />
                      <span className="text-xs font-semibold uppercase tracking-wide text-slate-200">
                        {meta.label}
                      </span>
                      {file && (
                        <CheckCircle2
                          className="h-3.5 w-3.5 text-emerald-400"
                          aria-hidden="true"
                        />
                      )}
                    </div>
                    {file ? (
                      <p className="mt-1 truncate font-mono-num text-[11px] text-slate-300" title={file.name}>
                        {file.name} ({formatFileSize(file.size)})
                      </p>
                    ) : (
                      <p className="mt-1 truncate text-[11px] text-slate-500">
                        {meta.description}
                      </p>
                    )}
                  </div>

                  <div className="flex items-center gap-1">
                    {file ? (
                      <button
                        type="button"
                        onClick={() => onStemChange(stemKey, null)}
                        aria-label={`Hapus berkas ${meta.label}`}
                        className="cursor-pointer rounded p-1 text-slate-400 transition-colors hover:bg-[#252d3d] hover:text-slate-100"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    ) : (
                      <label className="cursor-pointer rounded-md border border-[#30394b] bg-[#1b212d] px-2.5 py-1 text-[11px] font-medium text-slate-200 transition-colors hover:border-sky-400/60 hover:text-white">
                        <span className="inline-flex items-center gap-1">
                          <Upload className="h-3 w-3" aria-hidden="true" />
                          Pilih
                        </span>
                        <input
                          type="file"
                          accept=".wav,.flac,.ogg,.aiff,.aif,audio/*"
                          aria-label={`Unggah stem ${meta.label}`}
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0] ?? null;
                            if (f) onStemChange(stemKey, f);
                            e.target.value = "";
                          }}
                        />
                      </label>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="rounded-lg border border-[#2a3140] bg-[#12161f] p-3">
          <label className="block text-xs font-medium text-slate-300" htmlFor="demo-song-select">
            <span className="inline-flex items-center gap-1.5">
              <Disc3 className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              Pilih Lagu Test Set MUSDB18-HQ
            </span>
          </label>
          <select
            id="demo-song-select"
            value={selectedDemoSong}
            onChange={(e) => onSelectDemoSong(e.target.value)}
            className="mt-2 w-full cursor-pointer rounded-md border border-[#2f384a] bg-[#1a202c] px-3 py-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/25"
          >
            {demoSongs.map((song) => (
              <option key={song} value={song}>
                {song}
              </option>
            ))}
          </select>
        </div>
      )}
    </section>
  );
}
