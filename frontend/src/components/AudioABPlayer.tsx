import { useEffect, useRef, useState } from "react";
import { Download, Pause, Play, RotateCcw, Volume2 } from "lucide-react";
import type { MixResponse } from "../types/api";

interface AudioABPlayerProps {
  mix: MixResponse;
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function AudioABPlayer({ mix }: AudioABPlayerProps) {
  const [activeVariant, setActiveVariant] = useState<"mixed" | "original">("mixed");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(mix.duration_sec);
  const [peaks, setPeaks] = useState<number[]>([]);

  const mixedAudioRef = useRef<HTMLAudioElement | null>(null);
  const origAudioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Reset playback state when mix session changes
  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(mix.duration_sec);
    if (mixedAudioRef.current) {
      mixedAudioRef.current.pause();
      mixedAudioRef.current.currentTime = 0;
    }
    if (origAudioRef.current) {
      origAudioRef.current.pause();
      origAudioRef.current.currentTime = 0;
    }
  }, [mix.mix_id]);

  // Reload mixed audio element seamlessly after manual fader rerender
  useEffect(() => {
    const audio = mixedAudioRef.current;
    if (!audio) return;
    const wasPlaying = !audio.paused && activeVariant === "mixed";
    const resumeAt = audio.currentTime;
    audio.load();
    if (wasPlaying) {
      audio.currentTime = resumeAt;
      void audio.play().catch(() => setIsPlaying(false));
    }
  }, [mix.mixed_audio_url]);

  // Decode lightweight waveform bars for canvas visualization
  useEffect(() => {
    let cancelled = false;
    const url = activeVariant === "mixed" ? mix.mixed_audio_url : mix.original_audio_url;

    async function decodeWaveform() {
      try {
        const res = await fetch(url);
        const buf = await res.arrayBuffer();
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (!AudioCtx) return;
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(buf);
        const channel = decoded.getChannelData(0);
        const bars = 120;
        const step = Math.max(1, Math.floor(channel.length / bars));
        const computed: number[] = [];
        for (let i = 0; i < bars; i++) {
          let maxVal = 0;
          const start = i * step;
          const end = Math.min(channel.length, start + step);
          for (let j = start; j < end; j += 8) {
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
  }, [activeVariant, mix.mixed_audio_url, mix.original_audio_url]);

  // Draw waveform canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const progress = duration > 0 ? Math.min(1, Math.max(0, currentTime / duration)) : 0;
    const barCount = peaks.length > 0 ? peaks.length : 80;
    const gap = 2;
    const barW = Math.max(2, (width - gap * (barCount - 1)) / barCount);

    for (let i = 0; i < barCount; i++) {
      const amp = peaks.length > 0 ? Math.max(0.06, Math.min(1, peaks[i])) : 0.25;
      const barH = amp * (height - 12);
      const x = i * (barW + gap);
      const y = (height - barH) / 2;
      const isPassed = i / barCount <= progress;

      if (activeVariant === "mixed") {
        ctx.fillStyle = isPassed ? "#38bdf8" : "#334155";
      } else {
        ctx.fillStyle = isPassed ? "#94a3b8" : "#2b3344";
      }
      ctx.fillRect(x, y, barW, barH);
    }
  }, [peaks, currentTime, duration, activeVariant]);

  const activeAudio = () =>
    activeVariant === "mixed" ? mixedAudioRef.current : origAudioRef.current;
  const inactiveAudio = () =>
    activeVariant === "mixed" ? origAudioRef.current : mixedAudioRef.current;

  function handleTogglePlay() {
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
    setCurrentTime(0);
    if (mixedAudioRef.current) mixedAudioRef.current.currentTime = 0;
    if (origAudioRef.current) origAudioRef.current.currentTime = 0;
  }

  function handleSwitchVariant(nextVariant: "mixed" | "original") {
    if (nextVariant === activeVariant) return;
    const prevEl = activeVariant === "mixed" ? mixedAudioRef.current : origAudioRef.current;
    const nextEl = nextVariant === "mixed" ? mixedAudioRef.current : origAudioRef.current;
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

  function handleSeekCanvas(e: React.MouseEvent<HTMLCanvasElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const targetTime = ratio * duration;
    setCurrentTime(targetTime);
    if (mixedAudioRef.current) mixedAudioRef.current.currentTime = targetTime;
    if (origAudioRef.current) origAudioRef.current.currentTime = targetTime;
  }

  const m = mix.metrics;
  const peakColorClass =
    m.clipping_rate > 0
      ? "text-red-400"
      : m.peak_dbfs > -3.0
        ? "text-amber-300"
        : "text-emerald-400";

  const downloadUrl = `/api/mix/${encodeURIComponent(mix.mix_id)}/audio?variant=mixed&download=1`;

  return (
    <section className="rounded-xl border border-[#262d3b] bg-[#161a22] p-4 sm:p-5">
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
          if (activeVariant === "mixed") setIsPlaying(false);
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
          if (activeVariant === "original") setIsPlaying(false);
        }}
      />

      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Volume2 className="h-4 w-4 text-sky-400" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-slate-100">
            A/B Audio Preview & Keselamatan Sinyal
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex rounded-lg border border-[#2a3140] bg-[#0e1116] p-0.5 text-xs"
            role="group"
            aria-label="Pembanding A/B Audio"
          >
            <button
              type="button"
              onClick={() => handleSwitchVariant("original")}
              className={`cursor-pointer rounded-md px-3 py-1.5 font-medium transition-colors ${
                activeVariant === "original"
                  ? "bg-slate-600/40 text-slate-100"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              A: Original (0 dB)
            </button>
            <button
              type="button"
              onClick={() => handleSwitchVariant("mixed")}
              className={`cursor-pointer rounded-md px-3 py-1.5 font-medium transition-colors ${
                activeVariant === "mixed"
                  ? "bg-sky-500/20 text-sky-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              B: WadiDAW Mix
            </button>
          </div>

          <a
            href={downloadUrl}
            download="final_mix.wav"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-sky-400/50 bg-sky-500/10 px-3 py-1.5 text-xs font-semibold text-sky-300 transition-colors hover:bg-sky-500/20 hover:text-sky-200"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Unduh final_mix.wav</span>
          </a>
        </div>
      </div>

      {/* Waveform & Transport */}
      <div className="rounded-lg border border-[#252c3b] bg-[#10141c] p-3">
        <canvas
          ref={canvasRef}
          width={760}
          height={84}
          onClick={handleSeekCanvas}
          aria-label="Visualisasi waveform audio, klik untuk melompat ke posisi waktu"
          className="h-20 w-full cursor-pointer rounded"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleTogglePlay}
              aria-label={isPlaying ? "Jeda pemutaran" : "Putar audio"}
              className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg bg-sky-500 text-slate-950 transition-colors hover:bg-sky-400 focus:outline-none focus:ring-2 focus:ring-sky-400/50"
            >
              {isPlaying ? (
                <Pause className="h-4 w-4 fill-current" aria-hidden="true" />
              ) : (
                <Play className="h-4 w-4 translate-x-0.5 fill-current" aria-hidden="true" />
              )}
            </button>
            <button
              type="button"
              onClick={handleRestart}
              aria-label="Ulangi dari awal"
              className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg border border-[#2d3545] bg-[#181e2a] text-slate-300 transition-colors hover:border-slate-500 hover:text-white"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
            </button>
            <span className="ml-1 font-mono-num text-xs text-slate-300">
              {formatTime(currentTime)} / {formatTime(duration)}
            </span>
          </div>

          <div className="font-mono-num text-[11px] text-slate-400">
            {(mix.sample_rate / 1000).toFixed(1)} kHz Stereo PCM-16 |{" "}
            {activeVariant === "mixed" ? "Mendengarkan: WadiDAW Mix" : "Mendengarkan: Original 0 dB"}
          </div>
        </div>
      </div>

      {/* Audio Safety & Diagnostics Strip */}
      <dl className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-[#252c3b] bg-[#11151d] px-3 py-2">
          <dt className="text-[11px] text-slate-400">Peak Output</dt>
          <dd className={`mt-0.5 font-mono-num text-sm font-semibold ${peakColorClass}`}>
            {m.peak_dbfs.toFixed(2)} dBFS
          </dd>
        </div>

        <div className="rounded-lg border border-[#252c3b] bg-[#11151d] px-3 py-2">
          <dt className="text-[11px] text-slate-400">Raw Peak</dt>
          <dd className="mt-0.5 font-mono-num text-sm font-semibold text-slate-200">
            {m.raw_peak_dbfs.toFixed(2)} dBFS
          </dd>
        </div>

        <div className="rounded-lg border border-[#252c3b] bg-[#11151d] px-3 py-2">
          <dt className="text-[11px] text-slate-400">Clipping Rate</dt>
          <dd
            className={`mt-0.5 font-mono-num text-sm font-semibold ${
              m.clipping_rate > 0 ? "text-red-400" : "text-emerald-400"
            }`}
          >
            {(m.clipping_rate * 100).toFixed(3)}%
          </dd>
        </div>

        <div className="rounded-lg border border-[#252c3b] bg-[#11151d] px-3 py-2">
          <dt className="text-[11px] text-slate-400">Limiter GR</dt>
          <dd className="mt-0.5 font-mono-num text-sm font-semibold text-slate-200">
            {m.limiter_applied ? `${m.limiter_gain_reduction_db.toFixed(2)} dB` : "0.00 dB"}
          </dd>
        </div>

        <div className="rounded-lg border border-[#252c3b] bg-[#11151d] px-3 py-2">
          <dt className="text-[11px] text-slate-400">Latensi Inferensi</dt>
          <dd className="mt-0.5 font-mono-num text-sm font-semibold text-slate-200">
            {mix.latency_ms.toFixed(0)} ms
          </dd>
        </div>

        <div className="rounded-lg border border-[#252c3b] bg-[#11151d] px-3 py-2">
          <dt className="text-[11px] text-slate-400">Segmen Analisis</dt>
          <dd className="mt-0.5 truncate font-mono-num text-sm font-semibold text-slate-200" title={mix.analysis_windows_sec.map((s) => `${s}s`).join(", ")}>
            {mix.analysis_windows_sec.map((s) => `${s.toFixed(0)}s`).join(", ")}
          </dd>
        </div>
      </dl>
    </section>
  );
}
