import { useEffect, useState } from "react";
import { AlertCircle, AudioWaveform } from "lucide-react";
import { AudioABPlayer } from "./components/AudioABPlayer";
import { MixerConsole } from "./components/MixerConsole";
import { PromptComposer } from "./components/PromptComposer";
import { StemUploader } from "./components/StemUploader";
import { TopBar } from "./components/TopBar";
import {
  createMix,
  fetchHealth,
  fetchModels,
  fetchPresets,
  rerenderMix,
} from "./lib/api";
import {
  STEM_ORDER,
  type AnalysisMode,
  type HealthResponse,
  type MixResponse,
  type ModelInfo,
  type StemKey,
} from "./types/api";

function detectStemKeyFromFilename(filename: string): StemKey | null {
  const lower = filename.toLowerCase();
  if (lower.includes("vocal")) return "vocals";
  if (lower.includes("drum")) return "drums";
  if (lower.includes("bass")) return "bass";
  if (lower.includes("other") || lower.includes("inst") || lower.includes("accomp")) return "other";
  return null;
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("auto");
  const [presetPrompts, setPresetPrompts] = useState<string[]>([]);
  const [demoSongs, setDemoSongs] = useState<string[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const [sourceMode, setSourceMode] = useState<"upload" | "demo">("upload");
  const [stems, setStems] = useState<Partial<Record<StemKey, File>>>({});
  const [selectedDemoSong, setSelectedDemoSong] = useState<string>("");

  const [prompt, setPrompt] = useState<string>(
    "vokal paling menonjol, bass agak mundur, drum seimbang"
  );
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>("auto_active");
  const [analysisStartSec, setAnalysisStartSec] = useState<number>(0);
  const [maxRenderDurationSec, setMaxRenderDurationSec] = useState<number | null>(30);
  const [enableLimiter, setEnableLimiter] = useState<boolean>(true);
  const [targetPeakDbfs, setTargetPeakDbfs] = useState<number>(-1.0);

  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isRerendering, setIsRerendering] = useState<boolean>(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [mixResult, setMixResult] = useState<MixResponse | null>(null);
  const [draftGains, setDraftGains] = useState<Record<StemKey, number>>({
    vocals: 0,
    drums: 0,
    bass: 0,
    other: 0,
  });

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      try {
        const [h, m, p] = await Promise.all([
          fetchHealth(),
          fetchModels(),
          fetchPresets(),
        ]);
        if (cancelled) return;
        setHealth(h);
        setModels(m);
        if (m.length > 0) {
          setSelectedModelId(m[0].id);
        }
        setPresetPrompts(p.prompts);
        setDemoSongs(p.demo_songs);
        if (p.demo_songs.length > 0) {
          setSelectedDemoSong(p.demo_songs[0]);
        }
        setApiError(null);
      } catch (err) {
        if (cancelled) return;
        setApiError(
          err instanceof Error
            ? err.message
            : "Tidak dapat terhubung ke server FastAPI."
        );
      }
    }
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  function handleStemChange(stem: StemKey, file: File | null) {
    setFormError(null);
    setStems((prev) => {
      const next = { ...prev };
      if (file) {
        next[stem] = file;
      } else {
        delete next[stem];
      }
      return next;
    });
  }

  function handleBatchDrop(fileList: FileList) {
    setFormError(null);
    const files = Array.from(fileList);
    setStems((prev) => {
      const next = { ...prev };
      const unmatched: File[] = [];
      for (const f of files) {
        const key = detectStemKeyFromFilename(f.name);
        if (key) {
          next[key] = f;
        } else {
          unmatched.push(f);
        }
      }
      for (const f of unmatched) {
        const emptySlot = STEM_ORDER.find((s) => !next[s]);
        if (emptySlot) {
          next[emptySlot] = f;
        }
      }
      return next;
    });
  }

  const stemsReady =
    sourceMode === "demo"
      ? Boolean(selectedDemoSong)
      : STEM_ORDER.every((s) => Boolean(stems[s]));
  const canSubmit = stemsReady && prompt.trim().length > 0 && health !== null;

  async function handleSubmitMix() {
    setFormError(null);
    if (!stemsReady) {
      setFormError("Lengkapi seluruh 4 stem audio sebelum memproses.");
      return;
    }
    if (!prompt.trim()) {
      setFormError("Instruksi teks Bahasa Indonesia tidak boleh kosong.");
      return;
    }

    setIsSubmitting(true);
    try {
      const result = await createMix({
        prompt: prompt.trim(),
        modelId: selectedModelId,
        analysisMode,
        analysisStartSec,
        maxRenderDurationSec,
        enableLimiter,
        targetPeakDbfs,
        demoSong: sourceMode === "demo" ? selectedDemoSong : null,
        stems: sourceMode === "upload" ? stems : undefined,
      });
      setMixResult(result);
      setDraftGains({ ...result.gains_db });
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Gagal memproses audio mix."
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleApplyManualGains() {
    if (!mixResult) return;
    setFormError(null);
    setIsRerendering(true);
    try {
      const updated = await rerenderMix(
        mixResult.mix_id,
        draftGains,
        enableLimiter,
        targetPeakDbfs
      );
      setMixResult((prev) =>
        prev
          ? {
              ...prev,
              gains_db: updated.gains_db,
              enable_limiter: updated.enable_limiter,
              target_peak_dbfs: updated.target_peak_dbfs,
              metrics: updated.metrics,
              mixed_audio_url: updated.mixed_audio_url,
            }
          : prev
      );
      setDraftGains({ ...updated.gains_db });
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Gagal merender ulang fader manual."
      );
    } finally {
      setIsRerendering(false);
    }
  }

  function handleResetToAI() {
    if (!mixResult) return;
    setDraftGains({ ...mixResult.ai_gains_db });
  }

  return (
    <div className="min-h-screen bg-[#0e1116] text-slate-100">
      <TopBar
        health={health}
        models={models}
        selectedModelId={selectedModelId}
        onSelectModel={setSelectedModelId}
        apiError={apiError}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
        {(apiError || formError) && (
          <div
            role="alert"
            className="mb-4 flex items-start gap-2.5 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
            <div>
              <p className="font-semibold text-red-100">
                {apiError ? "Koneksi Backend Bermasalah" : "Validasi / Pemrosesan Gagal"}
              </p>
              <p className="mt-0.5">{apiError || formError}</p>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left Rail: Stem Input + Prompt Composer */}
          <div className="space-y-5 lg:col-span-5">
            <StemUploader
              sourceMode={sourceMode}
              onSourceModeChange={setSourceMode}
              stems={stems}
              onStemChange={handleStemChange}
              onBatchDrop={handleBatchDrop}
              demoSongs={demoSongs}
              selectedDemoSong={selectedDemoSong}
              onSelectDemoSong={setSelectedDemoSong}
            />

            <PromptComposer
              prompt={prompt}
              onPromptChange={setPrompt}
              presetPrompts={presetPrompts}
              analysisMode={analysisMode}
              onAnalysisModeChange={setAnalysisMode}
              analysisStartSec={analysisStartSec}
              onAnalysisStartSecChange={setAnalysisStartSec}
              maxRenderDurationSec={maxRenderDurationSec}
              onMaxRenderDurationChange={setMaxRenderDurationSec}
              enableLimiter={enableLimiter}
              onEnableLimiterChange={setEnableLimiter}
              targetPeakDbfs={targetPeakDbfs}
              onTargetPeakDbfsChange={setTargetPeakDbfs}
              isSubmitting={isSubmitting}
              canSubmit={canSubmit}
              onSubmit={handleSubmitMix}
            />
          </div>

          {/* Right Stage: Console Output + A/B Player */}
          <div className="space-y-5 lg:col-span-7">
            {mixResult ? (
              <>
                <MixerConsole
                  mix={mixResult}
                  draftGains={draftGains}
                  onDraftGainChange={(stem, value) =>
                    setDraftGains((prev) => ({ ...prev, [stem]: value }))
                  }
                  onResetToAI={handleResetToAI}
                  onApplyManualGains={handleApplyManualGains}
                  isRerendering={isRerendering}
                />

                <AudioABPlayer mix={mixResult} />
              </>
            ) : (
              <section className="flex min-h-[460px] flex-col items-center justify-center rounded-xl border border-dashed border-[#2b3344] bg-[#131720] p-8 text-center">
                <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-[#2b3344] bg-[#181e2a] text-slate-400">
                  <AudioWaveform className="h-6 w-6" aria-hidden="true" />
                </div>
                <h2 className="mt-4 text-sm font-semibold text-slate-200">
                  Belum Ada Mix yang Diproses
                </h2>
                <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                  Unggah keempat stem audio (<code className="text-slate-300">vocals</code>,{" "}
                  <code className="text-slate-300">drums</code>,{" "}
                  <code className="text-slate-300">bass</code>,{" "}
                  <code className="text-slate-300">other</code>) atau pilih lagu demo, tulis
                  instruksi mixing Bahasa Indonesia, lalu klik{" "}
                  <strong className="text-slate-200">Proses Gain Staging</strong>.
                </p>
              </section>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
