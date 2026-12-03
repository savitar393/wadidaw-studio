import { useEffect, useRef, useState } from "react";
import { AlertCircle } from "lucide-react";
import { AudioABPlayer } from "./components/AudioABPlayer";
import { ExplorePage } from "./components/ExplorePage";
import { LibraryPage } from "./components/LibraryPage";
import { MixerConsole } from "./components/MixerConsole";
import { ProfilePage } from "./components/ProfilePage";
import { PresetPromptsCard, PromptComposer } from "./components/PromptComposer";
import { SoundSettingsCard } from "./components/SoundSettingsCard";
import { StudioDock } from "./components/StudioDock";
import { TopBar } from "./components/TopBar";
import {
  createMix,
  fetchCurrentUser,
  fetchHealth,
  fetchModels,
  fetchPresets,
  getStoredToken,
  rerenderMix,
  setStoredToken,
} from "./lib/api";
import {
  STEM_ORDER,
  type AnalysisMode,
  type DemoTrackInfo,
  type HealthResponse,
  type ManualInterval,
  type MixHistoryItem,
  type MixResponse,
  type ModelInfo,
  type PageTab,
  type PromptRecipe,
  type StemKey,
  type UserPublic,
} from "./types/api";

function detectStemKeyFromFilename(filename: string): StemKey | null {
  const lower = filename.toLowerCase();
  if (lower.includes("vocal")) return "vocals";
  if (lower.includes("drum")) return "drums";
  if (lower.includes("bass")) return "bass";
  if (
    lower.includes("other") ||
    lower.includes("inst") ||
    lower.includes("accomp")
  ) {
    return "other";
  }
  return null;
}

function readAudioFileDuration(file: File): Promise<number> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const audio = new Audio();
    const done = (dur: number) => {
      URL.revokeObjectURL(url);
      resolve(Number.isFinite(dur) && dur > 0 ? dur : 60);
    };
    audio.preload = "metadata";
    audio.onloadedmetadata = () => done(audio.duration);
    audio.onerror = () => done(60);
    audio.src = url;
  });
}

export default function App() {
  const [activeTab, setActiveTab] = useState<PageTab>("home");
  const [currentUser, setCurrentUser] = useState<UserPublic | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      return localStorage.getItem("wadidaw_theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const [isScrolled, setIsScrolled] = useState(false);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    try {
      localStorage.setItem("wadidaw_theme", theme);
    } catch {
      // ignore storage quota errors
    }
  }, [theme]);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("auto");
  const [presetPrompts, setPresetPrompts] = useState<string[]>([]);
  const [promptRecipes, setPromptRecipes] = useState<PromptRecipe[]>([]);
  const [demoTracks, setDemoTracks] = useState<DemoTrackInfo[]>([]);
  const [apiError, setApiError] = useState<string | null>(null);

  const [sourceMode, setSourceMode] = useState<"upload" | "demo">("upload");
  const [stems, setStems] = useState<Partial<Record<StemKey, File>>>({});
  const [selectedDemoSong, setSelectedDemoSong] = useState<string>("");
  const [uploadedDurationSec, setUploadedDurationSec] = useState<number>(60);

  const [prompt, setPrompt] = useState<string>(
    "vokal paling menonjol, bass agak mundur, drum seimbang"
  );
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>("auto_active");
  const [manualIntervals, setManualIntervals] = useState<ManualInterval[]>([
    { id: "seg-1", startSec: 0, endSec: 24 },
  ]);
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

  // Bootstrap API metadata + restore auth session if token stored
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
        if (m.length > 0) setSelectedModelId(m[0].id);
        setPresetPrompts(p.prompts);
        setPromptRecipes(p.prompt_recipes ?? []);
        setDemoTracks(p.demo_tracks ?? []);
        if (p.demo_tracks && p.demo_tracks.length > 0) {
          setSelectedDemoSong(p.demo_tracks[0].name);
        } else if (p.demo_songs.length > 0) {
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

      if (getStoredToken()) {
        try {
          const me = await fetchCurrentUser();
          if (!cancelled) setCurrentUser(me);
        } catch {
          setStoredToken(null);
        }
      }
    }
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  // Prevent browser tab from opening raw audio file if dropped outside the uploader card
  useEffect(() => {
    const preventDefault = (e: DragEvent) => {
      if (e.dataTransfer?.types.includes("Files")) {
        e.preventDefault();
      }
    };
    window.addEventListener("dragover", preventDefault);
    window.addEventListener("drop", preventDefault);
    return () => {
      window.removeEventListener("dragover", preventDefault);
      window.removeEventListener("drop", preventDefault);
    };
  }, []);

  // Detect real audio duration from uploaded stem files for the Manual full-song interval slider
  useEffect(() => {
    const sampleFile =
      stems.vocals ?? stems.drums ?? stems.bass ?? stems.other ?? null;
    if (!sampleFile) return;
    let cancelled = false;
    void readAudioFileDuration(sampleFile).then((dur) => {
      if (!cancelled) setUploadedDurationSec(Math.max(8, Math.round(dur)));
    });
    return () => {
      cancelled = true;
    };
  }, [stems.vocals, stems.drums, stems.bass, stems.other]);

  const activeDemoTrack = demoTracks.find((t) => t.name === selectedDemoSong);
  const trackDurationSec =
    sourceMode === "demo"
      ? Math.max(8, Math.round(activeDemoTrack?.duration_sec ?? 180))
      : Math.max(8, uploadedDurationSec);

  // Keep manual segments within bounds whenever active track duration changes
  useEffect(() => {
    const maxD = Math.max(8, trackDurationSec);
    const minSpan = Math.min(8, maxD);
    setManualIntervals((prev) => {
      if (prev.length === 0) {
        return [{ id: "seg-1", startSec: 0, endSec: Math.min(maxD, Math.max(minSpan, 24)) }];
      }
      return prev.map((seg) => {
        const s = Math.max(0, Math.min(seg.startSec, maxD - minSpan));
        const e = Math.max(s + minSpan, Math.min(seg.endSec, maxD));
        return { ...seg, startSec: s, endSec: e };
      });
    });
  }, [trackDurationSec]);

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

  function handleBatchDrop(fileList: FileList | File[]) {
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

  const activeModelObj = models.find((m) => m.id === selectedModelId);
  const trackTitle =
    sourceMode === "demo" && selectedDemoSong
      ? selectedDemoSong
      : stems.vocals
        ? stems.vocals.name.replace(/\.[^.]+$/, "")
        : "Studio Gain Staging Mix";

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
      const sortedIntervals = [...manualIntervals].sort(
        (a, b) => a.startSec - b.startSec
      );
      const primarySeg = sortedIntervals[0] ?? { startSec: 0, endSec: 24 };
      const result = await createMix({
        prompt: prompt.trim(),
        modelId: selectedModelId,
        analysisMode,
        analysisStartSec: analysisMode === "manual" ? primarySeg.startSec : 0,
        analysisEndSec: analysisMode === "manual" ? primarySeg.endSec : null,
        analysisIntervals:
          analysisMode === "manual"
            ? sortedIntervals.map((s) => [s.startSec, s.endSec] as [number, number])
            : null,
        maxRenderDurationSec,
        enableLimiter,
        targetPeakDbfs,
        demoSong: sourceMode === "demo" ? selectedDemoSong : null,
        trackTitle,
        stems: sourceMode === "upload" ? stems : undefined,
      });
      setMixResult(result);
      setDraftGains({ ...result.gains_db });
      if (result.saved_history_id && currentUser) {
        setCurrentUser((prev) =>
          prev ? { ...prev, mix_count: prev.mix_count + 1 } : prev
        );
      }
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

  function handleTabChange(nextTab: PageTab) {
    if (nextTab === activeTab) return;
    setActiveTab(nextTab);
    setIsScrolled(false);
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTo({ top: 0, behavior: "smooth" });
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleOpenTrackFromExplore(songName: string) {
    setSourceMode("demo");
    setSelectedDemoSong(songName);
    handleTabChange("home");
  }

  function handleApplyPromptFromExplore(nextPrompt: string) {
    setPrompt(nextPrompt);
    handleTabChange("home");
  }

  function handleLoadHistoryToStudio(item: MixHistoryItem) {
    setPrompt(item.prompt);
    if (item.demo_song && demoTracks.some((t) => t.name === item.demo_song)) {
      setSourceMode("demo");
      setSelectedDemoSong(item.demo_song);
    }
    if (
      item.analysis_mode === "auto_active" ||
      item.analysis_mode === "full_sliding" ||
      item.analysis_mode === "manual"
    ) {
      setAnalysisMode(item.analysis_mode);
      if (item.analysis_mode === "manual" && item.analysis_windows_sec.length > 0) {
        const sortedStarts = [...item.analysis_windows_sec].sort((a, b) => a - b);
        const restored: ManualInterval[] = [];
        for (const w of sortedStarts) {
          const s = Math.max(0, Math.round(w));
          const e = s + 8;
          const prev = restored[restored.length - 1];
          if (prev && s <= prev.endSec) {
            prev.endSec = Math.max(prev.endSec, e);
          } else {
            restored.push({ id: `hist-${restored.length + 1}`, startSec: s, endSec: e });
          }
        }
        if (restored.length > 0) {
          setManualIntervals(restored);
        }
      }
    }
    if (models.some((m) => m.id === item.model_id)) {
      setSelectedModelId(item.model_id);
    }
    handleTabChange("home");
  }

  function handleLogout() {
    setStoredToken(null);
    setCurrentUser(null);
  }

  const demoSongs = demoTracks.map((t) => t.name);

  // Track window scroll on mobile where outer document scrolls
  useEffect(() => {
    const onWinScroll = () => {
      if (window.innerWidth < 768) {
        setIsScrolled(window.scrollY > 8);
      }
    };
    window.addEventListener("scroll", onWinScroll, { passive: true });
    return () => window.removeEventListener("scroll", onWinScroll);
  }, []);

  const isDark = theme === "dark";

  return (
    <div className="relative flex min-h-screen flex-col bg-[#dceeff] text-[#111626] dark:bg-[#040b24] dark:text-[#f6f9ff] md:h-screen md:overflow-hidden">
      {/* Dual Theme Fixed Backdrop: Light Airy Sky Prism vs Dark Midnight Cobalt 3D */}
      {isDark ? (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-0 overflow-hidden"
          style={{
            background:
              "radial-gradient(ellipse 90% 80% at 22% 14%, #0f2c7c 0%, #071542 46%, #03091f 100%)",
          }}
        >
          {/* Top-left sculpted cobalt sphere */}
          <div
            className="absolute -top-28 -left-16 h-[440px] w-[440px] rounded-full opacity-90 sm:left-[2%] sm:h-[520px] sm:w-[520px]"
            style={{
              background:
                "radial-gradient(circle at 18% 42%, #8cd3ff 0%, #3b8ef6 20%, #1d54e8 50%, #0c2473 78%, #061340 100%)",
              boxShadow:
                "inset 10px 4px 28px rgba(175, 226, 255, 0.55), 0 0 110px rgba(37, 99, 235, 0.42)",
            }}
          />
          {/* Upper-right soft glowing cobalt-ice lobe */}
          <div
            className="absolute top-[10%] right-[12%] h-[360px] w-[240px] -rotate-[22deg] rounded-full opacity-65 blur-[48px]"
            style={{
              background:
                "radial-gradient(circle at 38% 36%, #93d5ff 0%, #3b82f6 44%, #1d4ed8 74%, transparent 100%)",
            }}
          />
          {/* Mid-left royal cobalt diffused plume */}
          <div
            className="absolute top-[42%] left-[18%] h-[380px] w-[520px] -rotate-12 rounded-full opacity-55 blur-[76px]"
            style={{
              background:
                "radial-gradient(ellipse at center, #2563eb 0%, #1d4ed8 45%, transparent 78%)",
            }}
          />
          {/* Bottom-left tilted floating 3D metallic cobalt disc */}
          <div
            className="absolute -bottom-16 -left-10 h-[190px] w-[480px] rotate-[13deg] rounded-full opacity-85 sm:left-[4%]"
            style={{
              background:
                "linear-gradient(115deg, #8cc8ff 0%, #387cf2 30%, #1a47cc 64%, #091952 100%)",
              boxShadow:
                "inset 0 6px 18px rgba(186, 230, 255, 0.5), 0 24px 60px rgba(3, 8, 28, 0.85)",
            }}
          />
          {/* Cerulean floor reflection glow */}
          <div
            className="absolute inset-x-0 bottom-0 h-44"
            style={{
              background:
                "linear-gradient(to top, rgba(56, 146, 255, 0.3) 0%, rgba(29, 78, 216, 0.12) 55%, transparent 100%)",
            }}
          />
          <div className="art-grain absolute inset-0 opacity-35" />
        </div>
      ) : (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-0 overflow-hidden"
          style={{
            background:
              "radial-gradient(ellipse 68% 62% at 48% 58%, #f7fbff 0%, #e4f2ff 45%, #cde5ff 78%, #b3d7ff 100%)",
          }}
        >
          {/* Left dreamy azure-sky soft silk wash */}
          <div
            className="absolute top-[8%] -left-[12%] h-[680px] w-[560px] -rotate-[18deg] rounded-full opacity-85 blur-[64px]"
            style={{
              background:
                "radial-gradient(circle at 40% 45%, #66b2ff 0%, #8cc6ff 42%, rgba(168,214,255,0) 76%)",
            }}
          />
          {/* Upper-right soft cerulean silk cloud */}
          <div
            className="absolute -top-[10%] -right-[8%] h-[620px] w-[560px] rotate-[16deg] rounded-full opacity-80 blur-[68px]"
            style={{
              background:
                "radial-gradient(circle at 55% 42%, #75b9ff 0%, #a4d2ff 46%, rgba(206,232,255,0) 78%)",
            }}
          />
          {/* Bottom-right soft sky-blue corner pool */}
          <div
            className="absolute -right-[6%] -bottom-[14%] h-[420px] w-[520px] -rotate-[12deg] rounded-full opacity-75 blur-[58px]"
            style={{
              background:
                "radial-gradient(circle at 55% 60%, #72b6ff 0%, #aed7ff 48%, transparent 78%)",
            }}
          />
          {/* Sweeping diagonal silky crystal fold across center-left */}
          <div
            className="absolute top-[28%] -left-[8%] h-[540px] w-[320px] -rotate-[28deg] rounded-full opacity-90 blur-[26px]"
            style={{
              background:
                "linear-gradient(155deg, rgba(255,255,255,0.95) 0%, rgba(242,249,255,0.65) 48%, rgba(186,222,255,0) 100%)",
            }}
          />
          {/* Upper-left subtle iridescent lavender-pink crystal refraction */}
          <div
            className="absolute top-[16%] left-[14%] h-[290px] w-[78px] -rotate-[24deg] rounded-full opacity-70 blur-[18px]"
            style={{
              background:
                "linear-gradient(180deg, rgba(246,196,255,0.72) 0%, rgba(196,216,255,0.65) 55%, rgba(255,255,255,0) 100%)",
            }}
          />
          {/* Upper-right signature rainbow prism shard */}
          <div
            className="absolute top-[18%] right-[4%] h-[320px] w-[110px] rotate-[30deg] rounded-full opacity-85 blur-[14px]"
            style={{
              background:
                "linear-gradient(115deg, rgba(255,212,232,0.78) 0%, rgba(255,255,255,0.95) 36%, rgba(154,244,255,0.82) 66%, rgba(130,192,255,0.15) 100%)",
            }}
          />
          {/* Mid-upper gentle white diagonal crystal rays */}
          <div
            className="absolute top-[26%] left-[44%] h-[280px] w-[52px] rotate-[28deg] rounded-full opacity-75 blur-[16px]"
            style={{
              background:
                "linear-gradient(180deg, rgba(255,255,255,0.92) 0%, rgba(235,247,255,0.35) 70%, transparent 100%)",
            }}
          />
          {/* Lower-right warm rose-pearl prism refraction */}
          <div
            className="absolute right-[8%] bottom-[10%] h-[250px] w-[72px] rotate-[28deg] rounded-full opacity-65 blur-[18px]"
            style={{
              background:
                "linear-gradient(180deg, rgba(255,210,232,0.72) 0%, rgba(255,255,255,0.85) 45%, rgba(154,224,255,0.4) 100%)",
            }}
          />
          {/* Delicate crisp hairline light streak (right) */}
          <div
            className="absolute top-[42%] -right-4 h-[1.5px] w-44 -rotate-[38deg] opacity-85"
            style={{
              background:
                "linear-gradient(90deg, #ffffff 0%, rgba(255,255,255,0.85) 35%, rgba(255,255,255,0) 100%)",
            }}
          >
            <span className="absolute -top-[2.5px] left-0 h-1.5 w-1.5 rounded-full bg-white shadow-[0_0_8px_#ffffff]" />
          </div>
          {/* Delicate crisp hairline light streak (left) */}
          <div
            className="absolute top-[56%] -left-6 h-[1.5px] w-40 rotate-[24deg] opacity-75"
            style={{
              background:
                "linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.85) 65%, #ffffff 100%)",
            }}
          />
        </div>
      )}

      <div className="relative z-10 flex min-h-screen flex-1 flex-col md:h-screen md:flex-row md:overflow-hidden">
        {/* Left Main Column: Seamless Fixed TopBar + Internal Themed Scroll Container right beside Sidebar */}
        <div className="flex min-w-0 flex-1 flex-col md:h-full md:overflow-hidden">
          <TopBar
            isScrolled={isScrolled}
            theme={theme}
            onToggleTheme={() =>
              setTheme((prev) => (prev === "dark" ? "light" : "dark"))
            }
          />

          <div
            ref={scrollContainerRef}
            onScroll={(e) => setIsScrolled(e.currentTarget.scrollTop > 8)}
            className={`studio-scroll flex-1 transition-all md:overflow-y-auto md:pr-1 ${
              isScrolled ? "md:scroll-top-fade" : ""
            }`}
          >
            <main className="mx-auto w-full max-w-[1440px] px-5 pt-2 pb-28 sm:px-8 md:pb-12 lg:px-10">
          {(apiError || formError) && activeTab === "home" && (
              <div
                role="alert"
                className="animate-page-enter mb-5 flex items-start gap-3 rounded-2xl border border-red-300/80 bg-white/85 px-4 py-3 text-xs text-red-800 shadow-lg backdrop-blur-xl dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
              >
                <AlertCircle
                  className="mt-0.5 h-4 w-4 shrink-0 text-red-600 dark:text-red-300"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-semibold text-red-950 dark:text-white">
                    {apiError ? "Koneksi Backend Bermasalah" : "Validasi / Pemrosesan Gagal"}
                  </p>
                  <p className="mt-0.5 text-red-800 dark:text-red-100/85">{apiError || formError}</p>
                </div>
              </div>
          )}

        <div key={activeTab} className="animate-page-enter">
          {activeTab === "home" && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-stretch">
              {/* Left Column: Hero Audio Player + Sound Settings */}
              <div className="flex flex-col gap-6 lg:col-span-5">
                <AudioABPlayer
                  mix={mixResult}
                  trackTitle={trackTitle}
                  activeModelLabel={activeModelObj?.label ?? "AST + IndoBERT"}
                  isDark={isDark}
                />

                <SoundSettingsCard
                  enableLimiter={enableLimiter}
                  onEnableLimiterChange={setEnableLimiter}
                  targetPeakDbfs={targetPeakDbfs}
                  onTargetPeakDbfsChange={setTargetPeakDbfs}
                  analysisMode={analysisMode}
                  onAnalysisModeChange={(mode) => {
                    setAnalysisMode(mode);
                    if (mode !== "manual") {
                      setFormError(null);
                    }
                  }}
                  manualIntervals={manualIntervals}
                  trackDurationSec={trackDurationSec}
                  onManualIntervalsChange={setManualIntervals}
                  maxRenderDurationSec={maxRenderDurationSec}
                  onMaxRenderDurationChange={setMaxRenderDurationSec}
                />
              </div>

              {/* Right Column: Unified GPT Prompt + Gain Staging Curve + Quick Prompts */}
              <div className="flex flex-col gap-6 lg:col-span-7">
                <PromptComposer
                  prompt={prompt}
                  onPromptChange={setPrompt}
                  models={models}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                  sourceMode={sourceMode}
                  onSourceModeChange={setSourceMode}
                  stems={stems}
                  onStemChange={handleStemChange}
                  onBatchDrop={handleBatchDrop}
                  onClearAllStems={() => setStems({})}
                  demoSongs={demoSongs}
                  selectedDemoSong={selectedDemoSong}
                  onSelectDemoSong={setSelectedDemoSong}
                  mixResult={mixResult}
                  isSubmitting={isSubmitting}
                  canSubmit={canSubmit}
                  onSubmit={handleSubmitMix}
                />

                <MixerConsole
                  mix={mixResult}
                  draftGains={draftGains}
                  onDraftGainChange={(stem, value) =>
                    setDraftGains((prev) => ({ ...prev, [stem]: value }))
                  }
                  onResetToAI={handleResetToAI}
                  onApplyManualGains={handleApplyManualGains}
                  isRerendering={isRerendering}
                  isDark={isDark}
                />

                <PresetPromptsCard
                  presetPrompts={presetPrompts}
                  activePrompt={prompt}
                  onSelectPrompt={setPrompt}
                />
              </div>
            </div>
          )}

          {activeTab === "explore" && (
            <ExplorePage
              demoTracks={demoTracks}
              promptRecipes={promptRecipes}
              onOpenTrackInStudio={handleOpenTrackFromExplore}
              onApplyPromptInStudio={handleApplyPromptFromExplore}
            />
          )}

          {activeTab === "library" && (
            <LibraryPage
              currentUser={currentUser}
              onGoToProfile={() => handleTabChange("profile")}
              onLoadHistoryToStudio={handleLoadHistoryToStudio}
            />
          )}

          {activeTab === "profile" && (
            <ProfilePage
              currentUser={currentUser}
              onAuthSuccess={(user) => setCurrentUser(user)}
              onLogout={handleLogout}
            />
          )}
              </div>
            </main>
          </div>
        </div>

        <StudioDock
          activeTab={activeTab}
          onTabChange={handleTabChange}
          currentUser={currentUser}
        />
      </div>
    </div>
  );
}
