import { useEffect, useRef, useState } from "react";
import {
  Download,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  SkipBack,
  Volume1,
  Volume2,
} from "lucide-react";
import type { MixResponse } from "../types/api";

interface AudioABPlayerProps {
  mix: MixResponse | null;
  trackTitle: string;
  activeModelLabel: string;
  isDark?: boolean;
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function AudioABPlayer({
  mix,
  trackTitle,
  activeModelLabel,
  isDark = false,
}: AudioABPlayerProps) {
  const [activeVariant, setActiveVariant] = useState<"mixed" | "original">("mixed");
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLooping, setIsLooping] = useState(false);
  const [volume, setVolume] = useState(0.9);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(mix?.duration_sec ?? 0);
  const [peaks, setPeaks] = useState<number[]>([]);

  const mixedAudioRef = useRef<HTMLAudioElement | null>(null);
  const origAudioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Sync volume & loop attributes to both audio elements
  useEffect(() => {
    if (mixedAudioRef.current) {
      mixedAudioRef.current.volume = volume;
      mixedAudioRef.current.loop = isLooping;
    }
    if (origAudioRef.current) {
      origAudioRef.current.volume = volume;
      origAudioRef.current.loop = isLooping;
    }
  }, [volume, isLooping, mix?.mix_id]);

  // Reset playback state on new mix session
  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(mix?.duration_sec ?? 0);
    setActiveVariant("mixed");
    if (mixedAudioRef.current) {
      mixedAudioRef.current.pause();
      mixedAudioRef.current.currentTime = 0;
    }
    if (origAudioRef.current) {
      origAudioRef.current.pause();
      origAudioRef.current.currentTime = 0;
    }
  }, [mix?.mix_id]);

  // Reload mixed audio seamlessly after manual fader rerender
  useEffect(() => {
    const audio = mixedAudioRef.current;
    if (!audio || !mix) return;
    const wasPlaying = !audio.paused && activeVariant === "mixed";
    const resumeAt = audio.currentTime;
    audio.load();
    if (wasPlaying) {
      audio.currentTime = resumeAt;
      void audio.play().catch(() => setIsPlaying(false));
    }
  }, [mix?.mixed_audio_url]);

  // Decode audio peaks for subtle waveform bar overlay on the cobalt cover canvas
  useEffect(() => {
    if (!mix) {
      setPeaks([]);
      return;
    }
    let cancelled = false;
    const url =
      activeVariant === "mixed" ? mix.mixed_audio_url : mix.original_audio_url;

    async function decodeWaveform() {
      try {
        const res = await fetch(url);
        const buf = await res.arrayBuffer();
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext })
            .webkitAudioContext;
        if (!AudioCtx) return;
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(buf);
        const channel = decoded.getChannelData(0);
        const bars = 72;
        const step = Math.max(1, Math.floor(channel.length / bars));
        const computed: number[] = [];
        for (let i = 0; i < bars; i++) {
          let maxVal = 0;
          const start = i * step;
          const end = Math.min(channel.length, start + step);
          for (let j = start; j < end; j += 12) {
            const v = Math.abs(channel[j]);
            if (v > maxVal) maxVal = v;
          }
          computed.push(maxVal);
        }
        await ctx.close();
        if (!cancelled) {
          setPeaks(computed);
          setDuration(decoded.duration);
        }
      } catch {
        if (!cancelled) setPeaks([]);
      }
    }

    void decodeWaveform();
    return () => {
      cancelled = true;
    };
  }, [activeVariant, mix?.mixed_audio_url, mix?.original_audio_url]);

  // Draw crisp white/ice-blue waveform overlay along the lower edge of the cover artwork
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const progress =
      duration > 0 ? Math.min(1, Math.max(0, currentTime / duration)) : 0;
    const barCount = peaks.length > 0 ? peaks.length : 56;
    const gap = 3;
    const barW = Math.max(2, (width - gap * (barCount - 1)) / barCount);

    for (let i = 0; i < barCount; i++) {
      const amp =
        peaks.length > 0
          ? Math.max(0.12, Math.min(1, peaks[i]))
          : 0.18 + 0.14 * Math.sin(i * 0.45) ** 2;
      const barH = amp * (height - 8);
      const x = i * (barW + gap);
      const y = height - barH - 2;
      const isPassed = mix !== null && i / barCount <= progress;

      ctx.fillStyle = isPassed
        ? "rgba(255, 255, 255, 0.96)"
        : "rgba(255, 255, 255, 0.34)";
      ctx.beginPath();
      ctx.roundRect(x, y, barW, barH, 2);
      ctx.fill();
    }
  }, [peaks, currentTime, duration, mix]);

  const activeAudio = () =>
    activeVariant === "mixed" ? mixedAudioRef.current : origAudioRef.current;
  const inactiveAudio = () =>
    activeVariant === "mixed" ? origAudioRef.current : mixedAudioRef.current;

  function handleTogglePlay() {
    if (!mix) return;
    const el = activeAudio();
    const other = inactiveAudio();
    if (!el) return;
    if (other && !other.paused) other.pause();

    if (isPlaying) {
      el.pause();
      setIsPlaying(false);
    } else {
      el.currentTime = currentTime;
      void el.play().then(
        () => setIsPlaying(true),
        () => setIsPlaying(false)
      );
    }
  }

  function handleRestart() {
    if (!mix) return;
    setCurrentTime(0);
    if (mixedAudioRef.current) mixedAudioRef.current.currentTime = 0;
    if (origAudioRef.current) origAudioRef.current.currentTime = 0;
  }

  function handleSwitchVariant(nextVariant: "mixed" | "original") {
    if (!mix || nextVariant === activeVariant) return;
    const prevEl =
      activeVariant === "mixed" ? mixedAudioRef.current : origAudioRef.current;
    const nextEl =
      nextVariant === "mixed" ? mixedAudioRef.current : origAudioRef.current;
    const syncTime = prevEl ? prevEl.currentTime : currentTime;
    const shouldPlay = isPlaying;

    if (prevEl) prevEl.pause();
    setActiveVariant(nextVariant);
    setCurrentTime(syncTime);

    if (nextEl) {
      nextEl.currentTime = syncTime;
      if (shouldPlay) {
        void nextEl.play().catch(() => setIsPlaying(false));
      }
    }
  }

  function handleSeek(nextSec: number) {
    if (!mix) return;
    const clamped = Math.max(0, Math.min(duration, nextSec));
    setCurrentTime(clamped);
    if (mixedAudioRef.current) mixedAudioRef.current.currentTime = clamped;
    if (origAudioRef.current) origAudioRef.current.currentTime = clamped;
  }

  const seekPct = duration > 0 ? (currentTime / duration) * 100 : 0;
  const volPct = volume * 100;
  const downloadUrl = mix
    ? `/api/mix/${encodeURIComponent(mix.mix_id)}/audio?variant=mixed&download=1`
    : undefined;

  return (
    <section className="soft-card rounded-[28px] p-5">
      {mix && (
        <>
          <audio
            ref={mixedAudioRef}
            src={mix.mixed_audio_url}
            preload="auto"
            onTimeUpdate={(e) => {
              if (activeVariant === "mixed") {
                setCurrentTime(e.currentTarget.currentTime);
              }
            }}
            onEnded={() => {
              if (activeVariant === "mixed" && !isLooping) setIsPlaying(false);
            }}
          />
          <audio
            ref={origAudioRef}
            src={mix.original_audio_url}
            preload="auto"
            onTimeUpdate={(e) => {
              if (activeVariant === "original") {
                setCurrentTime(e.currentTarget.currentTime);
              }
            }}
            onEnded={() => {
              if (activeVariant === "original" && !isLooping) setIsPlaying(false);
            }}
          />
        </>
      )}

      {/* Signature Cobalt Atmospheric Sphere Artwork */}
      <div className="relative aspect-[1.08/1] w-full overflow-hidden rounded-[22px] border border-white/20 bg-[#08194b] shadow-[inset_0_1px_0_rgba(255,255,255,0.28)]">
        {/* Soft overlapping atmospheric blue light spheres */}
        <div
          className="absolute inset-0 transition-transform duration-700"
          style={{
            background:
              activeVariant === "mixed"
                ? "radial-gradient(circle at 68% 36%, #93d5ff 0%, #3b82f6 28%, #1d4ed8 58%, #071645 92%), radial-gradient(circle at 22% 80%, #1d4ed8 0%, #0b246b 46%, transparent 78%)"
                : "radial-gradient(circle at 68% 36%, #94a3b8 0%, #475569 32%, #1e293b 64%, #091229 92%)",
          }}
        />
        {/* Translucent intersecting geometric orb arcs */}
        <div
          className="pointer-events-none absolute -top-6 -right-8 h-[68%] w-[68%] rounded-full border border-white/45 bg-white/10 backdrop-blur-[1px]"
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute -bottom-16 -left-10 h-[76%] w-[76%] rounded-full border border-white/35"
          style={{
            background:
              activeVariant === "mixed"
                ? "radial-gradient(circle at 55% 32%, rgba(210,240,255,0.45) 0%, rgba(37,99,235,0.52) 64%, rgba(7,22,69,0.88) 100%)"
                : "radial-gradient(circle at 55% 32%, rgba(226,232,240,0.35) 0%, rgba(71,85,105,0.52) 64%, rgba(15,23,42,0.88) 100%)",
          }}
          aria-hidden="true"
        />
        <div className="art-grain pointer-events-none absolute inset-0" aria-hidden="true" />

        {/* Editorial corner annotations */}
        <div className="relative z-10 flex h-full flex-col justify-between p-4">
          <div className="flex items-start justify-between">
            <p className="text-[10px] leading-[1.55] font-semibold tracking-[0.22em] text-white/90 uppercase drop-shadow-xs">
              WadiDAW
              <br />
              Studio
              <br />
              {mix ? (activeVariant === "mixed" ? "AI Mix" : "Original 0 dB") : "Ready"}
            </p>
            <span className="font-mono-num rounded-full border border-white/25 bg-white/15 px-2.5 py-0.5 text-[10px] font-semibold tracking-[0.14em] text-white backdrop-blur-md">
              {mix
                ? mix.analysis_windows_sec.length > 1
                  ? `${mix.analysis_windows_sec.length}W · ${mix.analysis_windows_sec[0]?.toFixed(0) ?? "0"}S`
                  : `${mix.analysis_windows_sec[0]?.toFixed(0) ?? "0"}S`
                : "01"}
            </span>
          </div>

          {/* Interactive waveform overlay along bottom of cover */}
          <div className="space-y-2">
            {mix && (
              <div className="flex items-center justify-between">
                <div
                  className="inline-flex rounded-full border border-white/20 bg-black/30 p-0.5 text-[10px] font-semibold tracking-[0.12em] uppercase backdrop-blur-md"
                  role="group"
                  aria-label="Pembanding A/B audio"
                >
                  <button
                    type="button"
                    onClick={() => handleSwitchVariant("original")}
                    className={`cursor-pointer rounded-full px-3 py-1 transition-colors ${
                      activeVariant === "original"
                        ? "bg-white text-[#071542]"
                        : "text-white/80 hover:text-white"
                    }`}
                  >
                    A · Original
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSwitchVariant("mixed")}
                    className={`cursor-pointer rounded-full px-3 py-1 transition-colors ${
                      activeVariant === "mixed"
                        ? "bg-white text-[#1d4ed8]"
                        : "text-white/80 hover:text-white"
                    }`}
                  >
                    B · AI Mix
                  </button>
                </div>

                <span className="font-mono-num rounded-full border border-white/20 bg-black/30 px-2.5 py-1 text-[10px] font-medium text-white/95 backdrop-blur-md">
                  {mix.metrics.peak_dbfs.toFixed(1)} dBFS
                </span>
              </div>
            )}

            <canvas
              ref={canvasRef}
              width={440}
              height={46}
              onClick={(e) => {
                if (!mix) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = Math.min(
                  1,
                  Math.max(0, (e.clientX - rect.left) / rect.width)
                );
                handleSeek(ratio * duration);
              }}
              aria-label="Visualisasi waveform audio"
              className={`h-11 w-full rounded-lg ${mix ? "cursor-pointer" : "opacity-80"}`}
            />
          </div>
        </div>
      </div>

      {/* Track Title + Download Action Row */}
      <div className="mt-5 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="truncate text-[20px] font-bold tracking-[-0.02em] text-[#111626] dark:text-white">
            {trackTitle}
          </h2>
          <p className="meta-tracked mt-1 truncate">
            {mix
              ? `${activeModelLabel} · ${(mix.sample_rate / 1000).toFixed(1)} KHZ STEREO`
              : "Unggah 4 stem atau pilih demo untuk mulai mixing"}
          </p>
        </div>

        {downloadUrl ? (
          <a
            href={downloadUrl}
            download="final_mix.wav"
            title="Unduh final_mix.wav (44.1 kHz Stereo)"
            aria-label="Unduh final_mix.wav"
            className="flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-full border border-[#0f172a]/10 bg-white/70 text-[#1348d8] shadow-xs transition-colors hover:border-[#1348d8] hover:bg-[#1348d8] hover:text-white dark:border-white/20 dark:bg-white/10 dark:text-[#93c5fd] dark:hover:border-[#60a5fa] dark:hover:bg-[#3b82f6] dark:hover:text-white"
          >
            <Download className="h-[18px] w-[18px]" aria-hidden="true" />
          </a>
        ) : (
          <span
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-[#0f172a]/8 bg-white/45 text-[#9aa3b8] dark:border-white/12 dark:bg-white/5 dark:text-white/25"
            aria-hidden="true"
          >
            <Download className="h-[18px] w-[18px]" />
          </span>
        )}
      </div>

      {/* Cobalt Seek Slider + Timestamps */}
      <div className="mt-4">
        <input
          type="range"
          aria-label="Posisi pemutaran audio"
          min={0}
          max={Math.max(duration, 0.1)}
          step={0.05}
          disabled={!mix}
          value={currentTime}
          onChange={(e) => handleSeek(Number(e.target.value))}
          className="cobalt-slider w-full"
          style={{
            background: isDark
              ? `linear-gradient(to right, #60a5fa ${seekPct}%, rgba(255,255,255,0.2) ${seekPct}%)`
              : `linear-gradient(to right, #1348d8 ${seekPct}%, rgba(15,23,42,0.14) ${seekPct}%)`,
          }}
        />
        <div className="mt-1.5 flex items-center justify-between font-mono-num text-[11px] text-[#59647d] dark:text-blue-100/60">
          <span>{formatTime(currentTime)}</span>
          <span>{formatTime(duration)}</span>
        </div>
      </div>

      {/* Centered Editorial Transport Controls */}
      <div className="mt-3 flex items-center justify-center gap-5">
        <button
          type="button"
          disabled={!mix}
          onClick={() =>
            handleSwitchVariant(activeVariant === "mixed" ? "original" : "mixed")
          }
          title="Tukar cepat A (Original) / B (AI Mix)"
          aria-label="Tukar A Original atau B AI Mix"
          className={`cursor-pointer rounded-full px-2.5 py-1 font-mono-num text-[11px] font-bold transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${
            activeVariant === "original"
              ? "bg-[#111626] text-white dark:bg-white dark:text-[#071542]"
              : "text-[#434d63] hover:bg-[#0f172a]/8 hover:text-[#111626] dark:text-blue-100/75 dark:hover:bg-white/12 dark:hover:text-white"
          }`}
        >
          A/B
        </button>

        <button
          type="button"
          disabled={!mix}
          onClick={handleRestart}
          aria-label="Kembali ke awal"
          className="cursor-pointer rounded-full p-2 text-[#111626] transition-colors hover:bg-[#0f172a]/8 disabled:cursor-not-allowed disabled:opacity-35 dark:text-white/90 dark:hover:bg-white/12 dark:hover:text-white"
        >
          <SkipBack className="h-5 w-5 fill-current" aria-hidden="true" />
        </button>

        <button
          type="button"
          disabled={!mix}
          onClick={handleTogglePlay}
          aria-label={isPlaying ? "Jeda pemutaran" : "Putar mix"}
          className="flex h-14 w-14 cursor-pointer items-center justify-center rounded-full bg-[#1348d8] text-white shadow-[0_10px_24px_rgba(19,72,216,0.34)] transition-transform hover:scale-[1.04] hover:bg-[#0f3ab3] focus:outline-none focus-visible:ring-4 focus-visible:ring-[#1348d8]/30 disabled:cursor-not-allowed disabled:bg-[#0f172a]/16 disabled:text-[#64708a] disabled:shadow-none dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_10px_28px_rgba(59,130,246,0.48)] dark:disabled:bg-white/15 dark:disabled:bg-none dark:disabled:text-white/40"
        >
          {isPlaying ? (
            <Pause className="h-6 w-6 fill-current" aria-hidden="true" />
          ) : (
            <Play className="h-6 w-6 translate-x-0.5 fill-current" aria-hidden="true" />
          )}
        </button>

        <button
          type="button"
          disabled={!mix}
          onClick={handleRestart}
          aria-label="Ulangi trek"
          className="cursor-pointer rounded-full p-2 text-[#111626] transition-colors hover:bg-[#0f172a]/8 disabled:cursor-not-allowed disabled:opacity-35 dark:text-white/90 dark:hover:bg-white/12 dark:hover:text-white"
        >
          <RotateCcw className="h-[18px] w-[18px]" aria-hidden="true" />
        </button>

        <button
          type="button"
          disabled={!mix}
          onClick={() => setIsLooping((v) => !v)}
          aria-label="Ulang otomatis"
          aria-pressed={isLooping}
          className={`cursor-pointer rounded-full p-2 transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${
            isLooping
              ? "bg-[#1348d8]/12 text-[#1348d8] dark:bg-[#3b82f6]/25 dark:text-[#93c5fd]"
              : "text-[#434d63] hover:bg-[#0f172a]/8 hover:text-[#111626] dark:text-blue-100/70 dark:hover:bg-white/12 dark:hover:text-white"
          }`}
        >
          <Repeat className="h-[18px] w-[18px]" aria-hidden="true" />
        </button>
      </div>

      {/* Bottom Volume Slider */}
      <div className="mt-5 flex items-center gap-3 px-1">
        <Volume1 className="h-4 w-4 shrink-0 text-[#59647d] dark:text-blue-100/60" aria-hidden="true" />
        <input
          type="range"
          aria-label="Volume pemutaran"
          min={0}
          max={1}
          step={0.02}
          value={volume}
          onChange={(e) => setVolume(Number(e.target.value))}
          className="cobalt-slider w-full"
          style={{
            background: isDark
              ? `linear-gradient(to right, #60a5fa ${volPct}%, rgba(255,255,255,0.2) ${volPct}%)`
              : `linear-gradient(to right, #1348d8 ${volPct}%, rgba(15,23,42,0.14) ${volPct}%)`,
          }}
        />
        <Volume2 className="h-4 w-4 shrink-0 text-[#333c52] dark:text-blue-100/80" aria-hidden="true" />
      </div>

      {/* Compact Audio Safety Readout */}
      {mix && (
        <div className="mt-4 grid grid-cols-4 gap-1.5 rounded-[16px] border border-[#0f172a]/8 bg-white/55 px-2.5 py-2 text-center dark:border-white/14 dark:bg-white/6">
          <div>
            <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
              Peak
            </p>
            <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#111626] dark:text-white">
              {mix.metrics.peak_dbfs.toFixed(1)}
            </p>
          </div>
          <div>
            <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
              Clip
            </p>
            <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#111626] dark:text-white">
              {(mix.metrics.clipping_rate * 100).toFixed(2)}%
            </p>
          </div>
          <div>
            <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
              Limiter
            </p>
            <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#1348d8] dark:text-[#93c5fd]">
              {mix.metrics.limiter_gain_reduction_db.toFixed(1)} dB
            </p>
          </div>
          <div>
            <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
              Latensi
            </p>
            <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#111626] dark:text-white">
              {mix.latency_ms >= 1000
                ? `${(mix.latency_ms / 1000).toFixed(1)}s`
                : `${mix.latency_ms.toFixed(0)}ms`}
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
