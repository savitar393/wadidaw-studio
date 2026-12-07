import { useCallback, useEffect, useRef, useState } from "react";
import {
  AudioLines,
  Check,
  Download,
  Loader2,
  Pause,
  Pencil,
  Play,
  Repeat,
  RotateCcw,
  Share2,
  SkipBack,
  Volume1,
  Volume2,
} from "lucide-react";
import type { FeedbackRating, MixResponse } from "../types/api";
import { FavoriteButton } from "./FavoriteButton";
import { FeedbackButtons } from "./FeedbackButtons";

interface AudioABPlayerProps {
  mix: MixResponse | null;
  favorite: boolean;
  savingFavorite: boolean;
  onToggleFavorite: () => void;
  mixFeedbackRating: -1 | 1 | null;
  savingMixFeedback: boolean;
  onRateMix: (rating: FeedbackRating) => void;
  onOpenShare?: () => void;
  trackTitle: string;
  onTrackTitleChange?: (nextTitle: string) => void;
  activeModelLabel: string;
  isDark?: boolean;
}

type Variant = "mixed" | "original";

interface PlaybackGeneration {
  id: number;
  origSource: AudioBufferSourceNode;
  mixedSource: AudioBufferSourceNode;
  origGain: GainNode;
  mixedGain: GainNode;
  generationGain: GainNode;
  startCtxTime: number;
  startOffsetSec: number;
  durationSec: number;
}

const AB_CROSSFADE_SEC = 0.035; // 35ms linear crossfade: click-free & zero loudness bump on coherent stems
const TRANSPORT_FADE_SEC = 0.014; // 14ms anti-click micro-fade on play / pause / seek
const VOLUME_RAMP_SEC = 0.02; // 20ms de-zipper ramp for volume changes
const LOOKAHEAD_SEC = 0.015; // 15ms hardware lookahead for exact A/B sample lock
const WAVEFORM_BARS = 72;
const SPECTRUM_BARS = 72;
const SPECTRUM_FLOOR_DB = -68;
const SPECTRUM_CEILING_DB = -16;
const SPECTRUM_ATTACK_MS = 42;
const SPECTRUM_RELEASE_MS = 135;
const VISUAL_MORPH_MS = 280;

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function getAudioContextCtor(): typeof AudioContext | null {
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext ||
    null
  );
}

function rampAudioParam(
  param: AudioParam,
  target: number,
  now: number,
  durationSec: number
): void {
  const safeTarget = Number.isFinite(target) ? target : 0;
  if (durationSec <= 0) {
    param.cancelScheduledValues(now);
    param.setValueAtTime(safeTarget, now);
    return;
  }
  const paramWithHold = param as AudioParam & {
    cancelAndHoldAtTime?: (cancelTime: number) => AudioParam;
  };
  if (typeof paramWithHold.cancelAndHoldAtTime === "function") {
    paramWithHold.cancelAndHoldAtTime(now);
  } else {
    const current = param.value;
    param.cancelScheduledValues(now);
    param.setValueAtTime(current, now);
  }
  param.linearRampToValueAtTime(safeTarget, now + durationSec);
}

function extractWaveformPeaks(
  buffer: AudioBuffer,
  bars: number = WAVEFORM_BARS
): number[] {
  const chCount = Math.min(2, buffer.numberOfChannels);
  const channels: Float32Array[] = [];
  for (let c = 0; c < chCount; c++) {
    channels.push(buffer.getChannelData(c));
  }
  const length = buffer.length;
  const step = Math.max(1, Math.floor(length / bars));
  const stride = Math.max(1, Math.floor(step / 128));
  const peaks: number[] = new Array(bars);

  for (let i = 0; i < bars; i++) {
    let maxVal = 0;
    const start = i * step;
    const end = Math.min(length, start + step);
    for (let c = 0; c < chCount; c++) {
      const data = channels[c];
      for (let j = start; j < end; j += stride) {
        const v = Math.abs(data[j]);
        if (v > maxVal) maxVal = v;
      }
    }
    peaks[i] = maxVal;
  }
  return peaks;
}

function drawSpectrum(canvas: HTMLCanvasElement, levels: Float32Array) {
  const context = canvas.getContext("2d");
  if (!context) return;

  const { width, height } = canvas;
  const center = height / 2;
  const slotWidth = width / levels.length;
  const barWidth = slotWidth * 0.68;
  const gradient = context.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, "#3b82f6");
  gradient.addColorStop(0.5, "#93d5ff");
  gradient.addColorStop(1, "#3b82f6");
  context.fillStyle = gradient;
  context.shadowColor = "rgba(59, 130, 246, 0.72)";
  context.shadowBlur = 7;
  context.clearRect(0, 0, width, height);
  context.beginPath();
  levels.forEach((level, index) => {
    const halfHeight = 2 + level ** 1.25 * (center - 14);
    const x = index * slotWidth + (slotWidth - barWidth) / 2;
    context.roundRect(x, center - halfHeight, barWidth, 2 * halfHeight, barWidth / 2);
  });
  context.fill();
}

function buildDownloadFilename(title: string): string {
  const cleaned = title
    .replace(/[<>:"/\\|?*\x00-\x1f]+/g, " ")
    .replace(/\s+/g, " ")
    .replace(/\.wav$/i, "")
    .trim();
  const base = cleaned.length > 0 ? cleaned.slice(0, 100) : "mixture";
  return `${base}.wav`;
}

export function AudioABPlayer({
  mix,
  favorite,
  savingFavorite,
  onToggleFavorite,
  mixFeedbackRating,
  savingMixFeedback,
  onRateMix,
  onOpenShare,
  trackTitle,
  onTrackTitleChange,
  activeModelLabel,
  isDark = false,
}: AudioABPlayerProps) {
  const [activeVariant, setActiveVariant] = useState<Variant>("mixed");
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLooping, setIsLooping] = useState(false);
  const [isAudioLoading, setIsAudioLoading] = useState(false);
  const [visualizerEnabled, setVisualizerEnabled] = useState(true);
  const [volume, setVolume] = useState(0.9);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(mix?.duration_sec ?? 0);
  const [isEditingTitle, setIsEditingTitle] = useState(false);
  const [draftTitle, setDraftTitle] = useState(trackTitle);
  const titleInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!isEditingTitle) {
      setDraftTitle(trackTitle);
    }
  }, [trackTitle, isEditingTitle]);

  useEffect(() => {
    if (isEditingTitle && titleInputRef.current) {
      titleInputRef.current.focus();
      titleInputRef.current.select();
    }
  }, [isEditingTitle]);

  function commitTrackTitle() {
    setIsEditingTitle(false);
    if (!onTrackTitleChange) return;
    const cleaned = draftTitle.replace(/\.wav$/i, "").trim();
    onTrackTitleChange(cleaned);
  }

  // Refs for Web Audio engine (persistent across re-renders)
  const audioCtxRef = useRef<AudioContext | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const origBufferRef = useRef<AudioBuffer | null>(null);
  const mixedBufferRef = useRef<AudioBuffer | null>(null);
  const loadedMixIdRef = useRef<string | null>(null);
  const loadedMixedUrlRef = useRef<string | null>(null);

  const activeGenRef = useRef<PlaybackGeneration | null>(null);
  const genSeqRef = useRef(0);
  const pauseOffsetRef = useRef(0);
  const durationRef = useRef(mix?.duration_sec ?? 0);
  const activeVariantRef = useRef<Variant>("mixed");
  const isPlayingRef = useRef(false);
  const isLoopingRef = useRef(false);
  const volumeRef = useRef(0.9);
  const pendingPlayRef = useRef(false);
  const isScrubbingRef = useRef(false);
  const scrubValueRef = useRef(0);

  // Refs for smooth 60fps canvas waveform & A/B bar morphing
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectrumCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectrumLevelsRef = useRef<Float32Array | null>(null);
  const hasLiveSpectrumRef = useRef(false);
  const paintSpectrumRef = useRef<((timestamp: number) => void) | null>(null);
  const origPeaksRef = useRef<number[]>([]);
  const mixedPeaksRef = useRef<number[]>([]);
  const visualBlendRef = useRef(1); // 0 = original, 1 = mixed
  const morphAnimRef = useRef<{
    from: number;
    to: number;
    startTs: number;
  } | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastUiSyncTsRef = useRef(0);

  useEffect(() => {
    activeVariantRef.current = activeVariant;
  }, [activeVariant]);

  useEffect(() => {
    isLoopingRef.current = isLooping;
  }, [isLooping]);

  useEffect(() => {
    volumeRef.current = volume;
  }, [volume]);

  const ensureAudioContext = useCallback((): AudioContext | null => {
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      return audioCtxRef.current;
    }
    const Ctor = getAudioContextCtor();
    if (!Ctor) return null;
    const ctx = new Ctor();
    const master = ctx.createGain();
    master.gain.setValueAtTime(volumeRef.current, ctx.currentTime);
    master.connect(ctx.destination);
    audioCtxRef.current = ctx;
    masterGainRef.current = master;
    return ctx;
  }, []);

  const getLivePositionSec = useCallback((): number => {
    const gen = activeGenRef.current;
    const ctx = audioCtxRef.current;
    if (!gen || !ctx || !isPlayingRef.current) {
      return pauseOffsetRef.current;
    }
    const elapsed = Math.max(0, ctx.currentTime - gen.startCtxTime);
    const raw = gen.startOffsetSec + elapsed;
    const dur = gen.durationSec;
    if (dur <= 0) return 0;
    if (isLoopingRef.current) {
      return ((raw % dur) + dur) % dur;
    }
    return Math.min(dur, raw);
  }, []);

  const drawWaveform = useCallback(
    (timeSec: number, blend: number, hasMix: boolean) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx2d = canvas.getContext("2d");
      if (!ctx2d) return;

      const width = canvas.width;
      const height = canvas.height;
      ctx2d.clearRect(0, 0, width, height);

      const dur = durationRef.current;
      const progress =
        dur > 0 ? Math.min(1, Math.max(0, timeSec / dur)) : 0;
      const origPeaks = origPeaksRef.current;
      const mixedPeaks = mixedPeaksRef.current;
      const hasDecoded = origPeaks.length > 0 || mixedPeaks.length > 0;
      const barCount = hasDecoded
        ? Math.max(origPeaks.length, mixedPeaks.length)
        : 56;
      const gap = 3;
      const barW = Math.max(2, (width - gap * (barCount - 1)) / barCount);

      for (let i = 0; i < barCount; i++) {
        let amp: number;
        if (hasDecoded) {
          const pOrig = origPeaks[i] ?? mixedPeaks[i] ?? 0.12;
          const pMixed = mixedPeaks[i] ?? origPeaks[i] ?? 0.12;
          const interpolated = pOrig + (pMixed - pOrig) * blend;
          amp = Math.max(0.12, Math.min(1, interpolated));
        } else {
          amp = 0.18 + 0.14 * Math.sin(i * 0.45) ** 2;
        }
        const barH = amp * (height - 8);
        const x = i * (barW + gap);
        const y = height - barH - 2;
        const isPassed = hasMix && i / barCount <= progress;

        ctx2d.fillStyle = isPassed
          ? `rgba(255, 255, 255, ${(0.88 + 0.08 * blend).toFixed(2)})`
          : `rgba(255, 255, 255, ${(0.3 + 0.05 * blend).toFixed(2)})`;
        ctx2d.beginPath();
        ctx2d.roundRect(x, y, barW, barH, 2);
        ctx2d.fill();
      }
    },
    []
  );

  const resetSpectrumToResting = useCallback(() => {
    hasLiveSpectrumRef.current = false;
    if (!spectrumLevelsRef.current) {
      spectrumLevelsRef.current = new Float32Array(SPECTRUM_BARS);
    }
    const levels = spectrumLevelsRef.current;
    for (let i = 0; i < levels.length; i++) {
      const centerWeight = Math.sin((i / (levels.length - 1)) * Math.PI);
      levels[i] = 0.06 + 0.1 * centerWeight * (0.55 + 0.45 * Math.sin(i * 0.38));
    }
    if (spectrumCanvasRef.current) {
      drawSpectrum(spectrumCanvasRef.current, levels);
    }
  }, []);

  const stopGeneration = useCallback(
    (gen: PlaybackGeneration | null, fadeOut: boolean) => {
      if (!gen) return;
      gen.origSource.onended = null;
      gen.mixedSource.onended = null;
      const ctx = audioCtxRef.current;

      if (!ctx || ctx.state === "closed") {
        try {
          gen.origSource.stop();
          gen.mixedSource.stop();
        } catch {
          // already stopped
        }
        gen.origSource.disconnect();
        gen.mixedSource.disconnect();
        gen.origGain.disconnect();
        gen.mixedGain.disconnect();
        gen.generationGain.disconnect();
        return;
      }

      const now = ctx.currentTime;
      const stopAt = fadeOut ? now + TRANSPORT_FADE_SEC + 0.005 : now;
      if (fadeOut) {
        rampAudioParam(gen.generationGain.gain, 0, now, TRANSPORT_FADE_SEC);
      } else {
        gen.generationGain.gain.cancelScheduledValues(now);
        gen.generationGain.gain.setValueAtTime(0, now);
      }

      try {
        gen.origSource.stop(stopAt);
      } catch {
        // already stopped
      }
      try {
        gen.mixedSource.stop(stopAt);
      } catch {
        // already stopped
      }

      const cleanupDelayMs = fadeOut ? Math.ceil((TRANSPORT_FADE_SEC + 0.04) * 1000) : 20;
      window.setTimeout(() => {
        try {
          gen.origSource.disconnect();
          gen.mixedSource.disconnect();
          gen.origGain.disconnect();
          gen.mixedGain.disconnect();
          gen.generationGain.disconnect();
        } catch {
          // ignore disconnect errors
        }
      }, cleanupDelayMs);
    },
    []
  );

  const startSynchronizedPlayback = useCallback(
    (offsetSec: number, fadeIn: boolean = true) => {
      const ctx = ensureAudioContext();
      const master = masterGainRef.current;
      const origBuf = origBufferRef.current;
      const mixedBuf = mixedBufferRef.current;
      if (!ctx || !master || !origBuf || !mixedBuf) return false;

      const trackDur = Math.min(origBuf.duration, mixedBuf.duration);
      if (trackDur <= 0) return false;

      // Smoothly retire any existing generation (prevents overlap clicks during seek)
      const prevGen = activeGenRef.current;
      genSeqRef.current += 1;
      const genId = genSeqRef.current;
      if (prevGen) {
        activeGenRef.current = null;
        stopGeneration(prevGen, true);
      }

      const clampedOffset = Math.max(
        0,
        Math.min(Math.max(0, trackDur - 0.002), offsetSec)
      );
      const startAt = ctx.currentTime + LOOKAHEAD_SEC;

      const generationGain = ctx.createGain();
      generationGain.gain.setValueAtTime(fadeIn ? 0 : 1, ctx.currentTime);
      generationGain.gain.setValueAtTime(fadeIn ? 0 : 1, startAt);
      if (fadeIn) {
        generationGain.gain.linearRampToValueAtTime(
          1,
          startAt + TRANSPORT_FADE_SEC
        );
      }
      generationGain.connect(master);

      const origGain = ctx.createGain();
      const mixedGain = ctx.createGain();
      const isMixed = activeVariantRef.current === "mixed";
      origGain.gain.setValueAtTime(isMixed ? 0 : 1, ctx.currentTime);
      mixedGain.gain.setValueAtTime(isMixed ? 1 : 0, ctx.currentTime);
      origGain.connect(generationGain);
      mixedGain.connect(generationGain);

      const origSource = ctx.createBufferSource();
      origSource.buffer = origBuf;
      origSource.loop = isLoopingRef.current;
      origSource.loopStart = 0;
      origSource.loopEnd = trackDur;
      origSource.connect(origGain);

      const mixedSource = ctx.createBufferSource();
      mixedSource.buffer = mixedBuf;
      mixedSource.loop = isLoopingRef.current;
      mixedSource.loopStart = 0;
      mixedSource.loopEnd = trackDur;
      mixedSource.connect(mixedGain);

      const gen: PlaybackGeneration = {
        id: genId,
        origSource,
        mixedSource,
        origGain,
        mixedGain,
        generationGain,
        startCtxTime: startAt,
        startOffsetSec: clampedOffset,
        durationSec: trackDur,
      };

      origSource.onended = () => {
        if (genSeqRef.current !== genId || activeGenRef.current?.id !== genId) {
          return;
        }
        activeGenRef.current = null;
        stopGeneration(gen, false);
        pauseOffsetRef.current = 0;
        hasLiveSpectrumRef.current = false;
        isPlayingRef.current = false;
        setIsPlaying(false);
        setCurrentTime(0);
      };

      // Start both tracks on the exact same hardware clock timestamp
      origSource.start(startAt, clampedOffset);
      mixedSource.start(startAt, clampedOffset);

      activeGenRef.current = gen;
      pauseOffsetRef.current = clampedOffset;
      isPlayingRef.current = true;
      setIsPlaying(true);
      setCurrentTime(clampedOffset);
      return true;
    },
    [ensureAudioContext, stopGeneration]
  );

  // Hot-swap ONLY the mixed buffer with a sample-locked 35ms crossfade after manual rerender
  const hotSwapMixedBuffer = useCallback((newMixedBuf: AudioBuffer) => {
    const gen = activeGenRef.current;
    const ctx = audioCtxRef.current;
    if (!gen || !ctx || !isPlayingRef.current) return;

    const startAt = ctx.currentTime + LOOKAHEAD_SEC;
    const elapsedAtSwap = Math.max(0, startAt - gen.startCtxTime);
    const rawPos = gen.startOffsetSec + elapsedAtSwap;
    const trackDur = Math.min(gen.durationSec, newMixedBuf.duration);
    if (trackDur <= 0) return;

    const targetOffset = isLoopingRef.current
      ? ((rawPos % trackDur) + trackDur) % trackDur
      : rawPos;

    if (!isLoopingRef.current && targetOffset >= trackDur - 0.04) {
      return;
    }

    const oldMixedSource = gen.mixedSource;
    const oldMixedGain = gen.mixedGain;
    oldMixedSource.onended = null;

    const newMixedGain = ctx.createGain();
    newMixedGain.gain.setValueAtTime(0, ctx.currentTime);
    newMixedGain.gain.setValueAtTime(0, startAt);
    newMixedGain.connect(gen.generationGain);

    const newMixedSource = ctx.createBufferSource();
    newMixedSource.buffer = newMixedBuf;
    newMixedSource.loop = isLoopingRef.current;
    newMixedSource.loopStart = 0;
    newMixedSource.loopEnd = trackDur;
    newMixedSource.connect(newMixedGain);

    newMixedSource.start(startAt, Math.min(Math.max(0, trackDur - 0.002), targetOffset));

    if (activeVariantRef.current === "mixed") {
      // Seamless 35ms phase-locked crossfade from old mix to newly rerendered mix
      rampAudioParam(oldMixedGain.gain, 0, startAt, AB_CROSSFADE_SEC);
      newMixedGain.gain.linearRampToValueAtTime(1, startAt + AB_CROSSFADE_SEC);
    }

    gen.mixedSource = newMixedSource;
    gen.mixedGain = newMixedGain;

    const stopOldAt = startAt + AB_CROSSFADE_SEC + 0.015;
    try {
      oldMixedSource.stop(stopOldAt);
    } catch {
      // already stopped
    }
    window.setTimeout(() => {
      try {
        oldMixedSource.disconnect();
        oldMixedGain.disconnect();
      } catch {
        // ignore
      }
    }, Math.ceil((LOOKAHEAD_SEC + AB_CROSSFADE_SEC + 0.06) * 1000));
  }, []);

  // Smooth volume de-zipper ramp
  useEffect(() => {
    const ctx = audioCtxRef.current;
    const master = masterGainRef.current;
    if (!ctx || !master || ctx.state === "closed") return;
    rampAudioParam(master.gain, volume, ctx.currentTime, VOLUME_RAMP_SEC);
  }, [volume]);

  // Dynamically sync loop flag on running sources without interrupting playback
  useEffect(() => {
    const gen = activeGenRef.current;
    const ctx = audioCtxRef.current;
    if (!gen || !ctx || !isPlayingRef.current) return;

    // Re-anchor offset before toggling loop so elapsed time stays normalized within [0, duration)
    const livePos = getLivePositionSec();
    gen.startOffsetSec = livePos;
    gen.startCtxTime = ctx.currentTime;
    gen.origSource.loop = isLooping;
    gen.mixedSource.loop = isLooping;
  }, [isLooping, getLivePositionSec]);

  // Decode BOTH original and mixed WAVs ONCE per new mix session (zero re-fetch on A/B toggle)
  useEffect(() => {
    const prevGen = activeGenRef.current;
    genSeqRef.current += 1;
    if (prevGen) {
      activeGenRef.current = null;
      stopGeneration(prevGen, true);
    }

    pendingPlayRef.current = false;
    isPlayingRef.current = false;
    pauseOffsetRef.current = 0;
    setIsPlaying(false);
    setCurrentTime(0);
    setActiveVariant("mixed");
    activeVariantRef.current = "mixed";
    visualBlendRef.current = 1;
    morphAnimRef.current = null;
    resetSpectrumToResting();

    if (!mix) {
      origBufferRef.current = null;
      mixedBufferRef.current = null;
      origPeaksRef.current = [];
      mixedPeaksRef.current = [];
      loadedMixIdRef.current = null;
      loadedMixedUrlRef.current = null;
      durationRef.current = 0;
      setDuration(0);
      setIsAudioLoading(false);
      drawWaveform(0, 1, false);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;
    const targetMixId = mix.mix_id;
    const origUrl = mix.original_audio_url;
    const mixedUrl = mix.mixed_audio_url;

    origBufferRef.current = null;
    mixedBufferRef.current = null;
    origPeaksRef.current = [];
    mixedPeaksRef.current = [];
    loadedMixIdRef.current = targetMixId;
    loadedMixedUrlRef.current = mixedUrl;
    durationRef.current = mix.duration_sec;
    setDuration(mix.duration_sec);
    setIsAudioLoading(true);
    drawWaveform(0, 1, true);

    async function loadSessionBuffers() {
      const ctx = ensureAudioContext();
      if (!ctx) {
        if (!cancelled) setIsAudioLoading(false);
        return;
      }
      try {
        const [origRes, mixedRes] = await Promise.all([
          fetch(origUrl, { signal: controller.signal }),
          fetch(mixedUrl, { signal: controller.signal }),
        ]);
        if (!origRes.ok || !mixedRes.ok) {
          throw new Error("Gagal mengunduh buffer audio A/B.");
        }
        const [origArr, mixedArr] = await Promise.all([
          origRes.arrayBuffer(),
          mixedRes.arrayBuffer(),
        ]);
        const [origBuf, mixedBuf] = await Promise.all([
          ctx.decodeAudioData(origArr),
          ctx.decodeAudioData(mixedArr),
        ]);
        if (cancelled) return;

        const trackDur = Math.min(origBuf.duration, mixedBuf.duration);
        origBufferRef.current = origBuf;
        mixedBufferRef.current = mixedBuf;
        origPeaksRef.current = extractWaveformPeaks(origBuf);
        mixedPeaksRef.current = extractWaveformPeaks(mixedBuf);
        durationRef.current = trackDur;
        setDuration(trackDur);
        setIsAudioLoading(false);
        drawWaveform(pauseOffsetRef.current, visualBlendRef.current, true);

        if (pendingPlayRef.current) {
          pendingPlayRef.current = false;
          if (ctx.state === "suspended") {
            await ctx.resume().catch(() => {});
          }
          if (!cancelled) {
            startSynchronizedPlayback(pauseOffsetRef.current, true);
          }
        }
      } catch {
        if (!cancelled) {
          setIsAudioLoading(false);
        }
      }
    }

    void loadSessionBuffers();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [mix?.mix_id, ensureAudioContext, stopGeneration, startSynchronizedPlayback, drawWaveform, resetSpectrumToResting]);

  // Seamlessly fetch, decode, and hot-swap ONLY mixed_audio_url after manual fader / EQ rerender
  useEffect(() => {
    if (!mix) return;
    if (loadedMixIdRef.current !== mix.mix_id) return;
    if (loadedMixedUrlRef.current === mix.mixed_audio_url) return;

    const controller = new AbortController();
    let cancelled = false;
    const nextMixedUrl = mix.mixed_audio_url;
    loadedMixedUrlRef.current = nextMixedUrl;

    async function reloadMixedBuffer() {
      const ctx = ensureAudioContext();
      if (!ctx) return;
      try {
        const res = await fetch(nextMixedUrl, { signal: controller.signal });
        if (!res.ok) return;
        const arr = await res.arrayBuffer();
        const decoded = await ctx.decodeAudioData(arr);
        if (cancelled) return;

        mixedBufferRef.current = decoded;
        mixedPeaksRef.current = extractWaveformPeaks(decoded);
        if (origBufferRef.current) {
          const trackDur = Math.min(
            origBufferRef.current.duration,
            decoded.duration
          );
          durationRef.current = trackDur;
          setDuration(trackDur);
        }

        if (isPlayingRef.current && activeGenRef.current) {
          hotSwapMixedBuffer(decoded);
        }
        drawWaveform(getLivePositionSec(), visualBlendRef.current, true);
      } catch {
        // aborted or decode failed
      }
    }

    void reloadMixedBuffer();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [
    mix?.mixed_audio_url,
    mix?.mix_id,
    ensureAudioContext,
    hotSwapMixedBuffer,
    drawWaveform,
    getLivePositionSec,
  ]);

  // Preserve the exact last live spectrum frame when paused mid-song; draw resting baseline only when idle/reset
  useEffect(() => {
    const canvas = spectrumCanvasRef.current;
    if (!canvas) return;
    if (!spectrumLevelsRef.current) {
      spectrumLevelsRef.current = new Float32Array(SPECTRUM_BARS);
    }
    const levels = spectrumLevelsRef.current;
    if (!isPlaying && visualizerEnabled) {
      if (!hasLiveSpectrumRef.current) {
        resetSpectrumToResting();
      } else {
        drawSpectrum(canvas, levels);
      }
    }
  }, [visualizerEnabled, isPlaying, resetSpectrumToResting]);

  useEffect(() => {
    const master = masterGainRef.current;
    const canvas = spectrumCanvasRef.current;
    const levels = spectrumLevelsRef.current;
    if (!visualizerEnabled || !isPlaying || !master || !canvas || !levels) return;

    // Analyse each channel so stereo content survives phase cancellation in the display.
    const audioContext = master.context;
    const splitter = audioContext.createChannelSplitter(2);
    const fftSize = 8192;
    const channels = [0, 1].map((channel) => {
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = fftSize;
      analyser.smoothingTimeConstant = 0;
      splitter.connect(analyser, channel);
      return { analyser, bins: new Float32Array(analyser.frequencyBinCount) };
    });
    master.connect(splitter);

    const [left, right] = channels;
    const hzPerBin = audioContext.sampleRate / fftSize;
    const maxHz = Math.min(16000, audioContext.sampleRate / 2);
    const bandEdge = (index: number) =>
      Math.round((42 * (maxHz / 42) ** (index / SPECTRUM_BARS)) / hzPerBin);
    let nextBin = Math.max(1, bandEdge(0));
    const bands = Array.from({ length: SPECTRUM_BARS }, (_, index) => {
      const start = nextBin;
      nextBin = Math.min(left.bins.length, Math.max(start + 1, bandEdge(index + 1)));
      const centerHz = Math.sqrt(start * nextBin) * hzPerBin;
      // A gentle display-only tilt keeps treble visible alongside stronger low bands.
      const liftDb = 1.6 * Math.max(0, Math.log2(centerHz / 500));
      return { start, end: nextBin, liftDb };
    });

    const rangeDb = SPECTRUM_CEILING_DB - SPECTRUM_FLOOR_DB;
    let lastDraw: number | null = null;
    paintSpectrumRef.current = (timestamp) => {
      const elapsed = lastDraw === null ? 1000 / 30 : timestamp - lastDraw;
      if (elapsed < 30) return;
      lastDraw = timestamp;
      const attack = 1 - Math.exp(-elapsed / SPECTRUM_ATTACK_MS);
      const release = 1 - Math.exp(-elapsed / SPECTRUM_RELEASE_MS);
      for (const { analyser, bins } of channels) analyser.getFloatFrequencyData(bins);
      bands.forEach(({ start, end, liftDb }, index) => {
        let peakDb = -Infinity;
        for (let bin = start; bin < end; bin++) {
          peakDb = Math.max(peakDb, left.bins[bin], right.bins[bin]);
        }
        const target = Math.min(1, Math.max(0, (peakDb + liftDb - SPECTRUM_FLOOR_DB) / rangeDb));
        const current = levels[index];
        levels[index] = current + (target - current) * (target > current ? attack : release);
      });
      hasLiveSpectrumRef.current = true;
      drawSpectrum(canvas, levels);
    };

    return () => {
      paintSpectrumRef.current = null;
      master.disconnect(splitter);
      splitter.disconnect();
    };
  }, [isPlaying, visualizerEnabled]);

  // Shared animation loop for the playhead, waveform morph and live spectrum.
  useEffect(() => {
    let running = true;

    const tick = (nowTs: number) => {
      if (!running) return;

      let needsNextFrame = false;

      if (morphAnimRef.current) {
        const { from, to, startTs } = morphAnimRef.current;
        const t = Math.min(1, (nowTs - startTs) / VISUAL_MORPH_MS);
        const eased = 1 - (1 - t) ** 3; // cubic ease-out
        visualBlendRef.current = from + (to - from) * eased;
        if (t >= 1) {
          visualBlendRef.current = to;
          morphAnimRef.current = null;
        } else {
          needsNextFrame = true;
        }
      }

      const livePos = isScrubbingRef.current
        ? scrubValueRef.current
        : getLivePositionSec();

      if (isPlayingRef.current) {
        needsNextFrame = true;
        paintSpectrumRef.current?.(nowTs);
        if (!isScrubbingRef.current && nowTs - lastUiSyncTsRef.current >= 33) {
          lastUiSyncTsRef.current = nowTs;
          setCurrentTime(livePos);
        }
      }

      drawWaveform(livePos, visualBlendRef.current, mix !== null);

      if (needsNextFrame) {
        rafRef.current = window.requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };

    if (isPlaying || morphAnimRef.current) {
      rafRef.current = window.requestAnimationFrame(tick);
    } else {
      drawWaveform(
        isScrubbingRef.current ? scrubValueRef.current : pauseOffsetRef.current,
        visualBlendRef.current,
        mix !== null
      );
    }

    return () => {
      running = false;
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [isPlaying, activeVariant, duration, mix?.mix_id, drawWaveform, getLivePositionSec]);

  // Clean up Web Audio resources on unmount
  useEffect(() => {
    return () => {
      genSeqRef.current += 1;
      if (activeGenRef.current) {
        stopGeneration(activeGenRef.current, false);
        activeGenRef.current = null;
      }
      if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
        void audioCtxRef.current.close().catch(() => {});
      }
    };
  }, [stopGeneration]);

  function handleTogglePlay() {
    if (!mix) return;
    const ctx = ensureAudioContext();
    if (!ctx) return;

    if (isPlayingRef.current) {
      const livePos = getLivePositionSec();
      pauseOffsetRef.current = livePos;
      setCurrentTime(livePos);
      pendingPlayRef.current = false;
      isPlayingRef.current = false;
      setIsPlaying(false);

      const gen = activeGenRef.current;
      genSeqRef.current += 1;
      activeGenRef.current = null;
      stopGeneration(gen, true);
      return;
    }

    // Unlock AudioContext immediately inside click gesture
    const resumePromise =
      ctx.state === "suspended" ? ctx.resume() : Promise.resolve();

    if (!origBufferRef.current || !mixedBufferRef.current) {
      pendingPlayRef.current = true;
      void resumePromise.catch(() => {});
      return;
    }

    void resumePromise
      .then(() => {
        const startOffset =
          pauseOffsetRef.current >= durationRef.current - 0.05
            ? 0
            : pauseOffsetRef.current;
        startSynchronizedPlayback(startOffset, true);
      })
      .catch(() => setIsPlaying(false));
  }

  function handleRestart() {
    if (!mix) return;
    pauseOffsetRef.current = 0;
    setCurrentTime(0);
    if (isPlayingRef.current && origBufferRef.current && mixedBufferRef.current) {
      startSynchronizedPlayback(0, true);
    } else {
      resetSpectrumToResting();
      drawWaveform(0, visualBlendRef.current, true);
    }
  }

  function handleSwitchVariant(nextVariant: Variant) {
    if (!mix || nextVariant === activeVariantRef.current) return;

    activeVariantRef.current = nextVariant;
    setActiveVariant(nextVariant);

    // Smooth visual waveform bar morph
    morphAnimRef.current = {
      from: visualBlendRef.current,
      to: nextVariant === "mixed" ? 1 : 0,
      startTs: performance.now(),
    };

    // Sample-accurate, zero-gap 35ms hardware crossfade while playing
    const gen = activeGenRef.current;
    const ctx = audioCtxRef.current;
    if (gen && ctx && isPlayingRef.current) {
      const now = ctx.currentTime;
      rampAudioParam(
        gen.origGain.gain,
        nextVariant === "original" ? 1 : 0,
        now,
        AB_CROSSFADE_SEC
      );
      rampAudioParam(
        gen.mixedGain.gain,
        nextVariant === "mixed" ? 1 : 0,
        now,
        AB_CROSSFADE_SEC
      );
    }
  }

  function handleSeek(nextSec: number) {
    if (!mix) return;
    const dur = durationRef.current;
    const clamped = Math.max(0, Math.min(dur, nextSec));
    pauseOffsetRef.current = clamped;
    setCurrentTime(clamped);

    if (isPlayingRef.current && origBufferRef.current && mixedBufferRef.current) {
      startSynchronizedPlayback(clamped, true);
    } else {
      drawWaveform(clamped, visualBlendRef.current, true);
    }
  }

  const seekPct = duration > 0 ? (currentTime / duration) * 100 : 0;
  const volPct = volume * 100;
  const downloadFilename = buildDownloadFilename(trackTitle);
  const downloadUrl = mix
    ? `/api/mix/${encodeURIComponent(mix.mix_id)}/audio?variant=mixed&download=1&filename=${encodeURIComponent(downloadFilename)}`
    : undefined;

  return (
    <section className="soft-card rounded-[28px] p-5">
      {/* Signature Cobalt Atmospheric Sphere Artwork with Smooth Crossfade & Visualizer Transitions */}
      <div className="relative aspect-[1.08/1] w-full overflow-hidden rounded-[22px] border border-white/20 bg-[#08194b] shadow-[inset_0_1px_0_rgba(255,255,255,0.28)]">
        {/* Atmospheric artwork layer with subtle breathing depth when visualizer toggles */}
        <div
          className={`pointer-events-none absolute inset-0 transition-transform duration-700 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            visualizerEnabled ? "scale-[1.06]" : "scale-100"
          }`}
        >
          {/* Base Layer: A · Original (Deep Slate Atmosphere) */}
          <div
            className="absolute inset-0"
            style={{
              background:
                "radial-gradient(circle at 68% 36%, #94a3b8 0%, #475569 32%, #1e293b 64%, #091229 92%)",
            }}
          />
          {/* Crossfade Overlay Layer: B · AI Mix (Signature Cobalt Atmosphere) */}
          <div
            className={`absolute inset-0 transition-opacity duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
              activeVariant === "mixed" ? "opacity-100" : "opacity-0"
            }`}
            style={{
              background:
                "radial-gradient(circle at 68% 36%, #93d5ff 0%, #3b82f6 28%, #1d4ed8 58%, #071645 92%), radial-gradient(circle at 22% 80%, #1d4ed8 0%, #0b246b 46%, transparent 78%)",
            }}
          />
          {/* Translucent intersecting geometric orb arcs */}
          <div
            className="pointer-events-none absolute -top-6 -right-8 h-[68%] w-[68%] rounded-full border border-white/45 bg-white/10 backdrop-blur-[1px]"
            aria-hidden="true"
          />
          <div
            className="pointer-events-none absolute -bottom-16 -left-10 h-[76%] w-[76%] overflow-hidden rounded-full border border-white/35"
            aria-hidden="true"
          >
            <div
              className="absolute inset-0"
              style={{
                background:
                  "radial-gradient(circle at 55% 32%, rgba(226,232,240,0.35) 0%, rgba(71,85,105,0.52) 64%, rgba(15,23,42,0.88) 100%)",
              }}
            />
            <div
              className={`absolute inset-0 transition-opacity duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                activeVariant === "mixed" ? "opacity-100" : "opacity-0"
              }`}
              style={{
                background:
                  "radial-gradient(circle at 55% 32%, rgba(210,240,255,0.45) 0%, rgba(37,99,235,0.52) 64%, rgba(7,22,69,0.88) 100%)",
              }}
            />
          </div>
          <div className="art-grain pointer-events-none absolute inset-0" aria-hidden="true" />
        </div>

        {/* Visualizer dark stage veil with smooth opacity & blur transition */}
        <div
          aria-hidden="true"
          className={`pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_48%,rgba(6,16,44,0.58)_0%,rgba(2,6,20,0.82)_100%)] transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            visualizerEnabled ? "opacity-100 backdrop-blur-[2px]" : "opacity-0 backdrop-blur-0"
          }`}
        />
        <canvas
          id="audio-spectrum"
          ref={spectrumCanvasRef}
          width={720}
          height={200}
          aria-hidden="true"
          style={{
            filter: visualizerEnabled
              ? activeVariant === "mixed"
                ? "saturate(1) brightness(1) blur(0px)"
                : "saturate(0.18) brightness(0.88) blur(0px)"
              : "saturate(0.6) brightness(0.85) blur(5px)",
          }}
          className={`pointer-events-none absolute top-[47%] left-[7%] h-[40%] w-[86%] origin-center transition-all duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            visualizerEnabled
              ? "-translate-y-1/2 scale-x-100 scale-y-100 opacity-100"
              : "-translate-y-1/2 scale-x-95 scale-y-[0.14] opacity-0"
          }`}
        />

        {/* Editorial corner annotations */}
        <div className="relative z-10 flex h-full flex-col justify-between p-4">
          <div className="flex items-start justify-between gap-2">
            <p className="text-[10px] leading-[1.55] font-semibold tracking-[0.22em] text-white/90 uppercase drop-shadow-xs">
              WadiDAW
              <br />
              Studio
              <br />
              <span className="inline-block transition-opacity duration-300">
                {mix ? (activeVariant === "mixed" ? "AI Mix" : "Original 0 dB") : "Ready"}
              </span>
            </p>
            <div className="flex items-center gap-2">
              <span className="font-mono-num rounded-full border border-white/25 bg-white/15 px-2.5 py-0.5 text-[10px] font-semibold tracking-[0.14em] whitespace-nowrap text-white backdrop-blur-md">
                {mix
                  ? mix.analysis_windows_sec.length > 1
                    ? `${mix.analysis_windows_sec.length}W · ${mix.analysis_windows_sec[0]?.toFixed(0) ?? "0"}S`
                    : `${mix.analysis_windows_sec[0]?.toFixed(0) ?? "0"}S`
                  : "01"}
              </span>
              <button
                type="button"
                aria-label="Audio visualizer"
                aria-controls="audio-spectrum"
                aria-pressed={visualizerEnabled}
                data-tip={visualizerEnabled ? "Matikan visualizer" : "Nyalakan visualizer"}
                data-tip-pos="bottom"
                data-tip-align="right"
                onClick={() => setVisualizerEnabled((enabled) => !enabled)}
                className={`relative flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full border backdrop-blur-md transition-all duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] hover:scale-105 active:scale-90 focus-visible:ring-2 focus-visible:ring-white/90 focus-visible:outline-none ${
                  visualizerEnabled
                    ? "border-sky-100/80 bg-sky-100 text-[#143780] shadow-[0_0_16px_rgba(147,197,253,0.5)] hover:bg-white"
                    : "border-white/25 bg-black/25 text-white/85 shadow-xs hover:bg-black/45 hover:text-white"
                }`}
              >
                <AudioLines
                  className={`h-4 w-4 transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                    visualizerEnabled ? "scale-110" : "scale-95"
                  }`}
                  aria-hidden="true"
                />
              </button>
            </div>
          </div>

          {/* Interactive waveform overlay along bottom of cover */}
          <div className="space-y-2">
            {mix && (
              <div className="flex items-center justify-between gap-2">
                <div
                  className="relative inline-grid grid-cols-2 rounded-full border border-white/20 bg-black/30 p-0.5 text-[10px] font-semibold tracking-[0.12em] uppercase backdrop-blur-md"
                  role="group"
                  aria-label="Pembanding A/B audio"
                >
                  {/* Smooth sliding white pill thumb */}
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]"
                    style={{
                      transform:
                        activeVariant === "mixed"
                          ? "translateX(100%)"
                          : "translateX(0%)",
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => handleSwitchVariant("original")}
                    aria-pressed={activeVariant === "original"}
                    className={`relative z-10 cursor-pointer rounded-full px-3 py-1 text-center whitespace-nowrap transition-colors duration-300 ${
                      activeVariant === "original"
                        ? "text-[#071542]"
                        : "text-white/80 hover:text-white"
                    }`}
                  >
                    A · Original
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSwitchVariant("mixed")}
                    aria-pressed={activeVariant === "mixed"}
                    className={`relative z-10 cursor-pointer rounded-full px-3 py-1 text-center whitespace-nowrap transition-colors duration-300 ${
                      activeVariant === "mixed"
                        ? "text-[#1d4ed8]"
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
                handleSeek(ratio * durationRef.current);
              }}
              aria-label="Visualisasi waveform audio"
              aria-hidden={visualizerEnabled}
              className={`h-11 w-full origin-bottom rounded-lg transition-all duration-450 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                visualizerEnabled
                  ? "pointer-events-none translate-y-2.5 scale-y-75 opacity-0"
                  : mix
                    ? "cursor-pointer translate-y-0 scale-y-100 opacity-100"
                    : "translate-y-0 scale-y-100 opacity-80"
              }`}
            />
          </div>
        </div>
      </div>

      {/* Track Title (Inline Editable Filename) + Download Action Row */}
      <div className="mt-5 flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex h-[32px] items-center">
            {isEditingTitle && onTrackTitleChange ? (
              <div className="flex w-full items-center gap-1.5">
                <input
                  ref={titleInputRef}
                  type="text"
                  value={draftTitle}
                  maxLength={100}
                  aria-label="Ubah nama file unduhan"
                  placeholder="Nama file mix..."
                  onChange={(e) => setDraftTitle(e.target.value)}
                  onBlur={commitTrackTitle}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      commitTrackTitle();
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      setDraftTitle(trackTitle);
                      setIsEditingTitle(false);
                    }
                  }}
                  className="h-[30px] min-w-0 flex-1 rounded-lg border border-[#1348d8]/45 bg-white/75 px-2 text-[18px] font-bold tracking-[-0.02em] text-[#111626] focus:border-[#1348d8] focus:outline-none dark:border-[#60a5fa]/55 dark:bg-white/10 dark:text-white dark:focus:border-[#93c5fd]"
                />
                <span className="shrink-0 font-mono-num text-[11px] font-semibold text-[#59647d] dark:text-blue-200/60">
                  .wav
                </span>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={commitTrackTitle}
                  aria-label="Simpan nama file"
                  className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full bg-[#1348d8] text-white transition-colors hover:bg-[#0f3ab3] dark:bg-[#3b82f6] dark:hover:bg-[#2563eb]"
                >
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            ) : onTrackTitleChange ? (
              <button
                type="button"
                onClick={() => {
                  setDraftTitle(trackTitle);
                  setIsEditingTitle(true);
                }}
                aria-label="Ubah nama file unduhan"
                className="group -ml-1.5 inline-flex h-[32px] max-w-full cursor-pointer items-center gap-2 rounded-xl px-1.5 text-left transition-colors hover:bg-[#0f172a]/6 dark:hover:bg-white/8"
              >
                <h2 className="truncate text-[20px] leading-tight font-bold tracking-[-0.02em] text-[#111626] dark:text-white">
                  {trackTitle}
                </h2>
                <Pencil
                  className="h-3.5 w-3.5 shrink-0 text-[#59647d] opacity-55 transition-opacity group-hover:text-[#1348d8] group-hover:opacity-100 dark:text-blue-200/70 dark:group-hover:text-[#93c5fd]"
                  aria-hidden="true"
                />
              </button>
            ) : (
              <h2 className="truncate text-[20px] leading-tight font-bold tracking-[-0.02em] text-[#111626] dark:text-white">
                {trackTitle}
              </h2>
            )}
          </div>
          <p className="meta-tracked mt-1 truncate">
            {mix
              ? `${activeModelLabel} · ${(mix.sample_rate / 1000).toFixed(1)} KHZ STEREO`
              : "Unggah lagu, 4 stem, atau pilih demo"}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {mix && (
            <div className="mr-0.5 flex items-center gap-0.5">
              <FeedbackButtons
                rating={mixFeedbackRating}
                disabled={savingMixFeedback}
                onRate={onRateMix}
                contextLabel="hasil mix"
              />
              <FavoriteButton
                favorite={favorite}
                disabled={savingFavorite}
                onToggle={onToggleFavorite}
              />
              {onOpenShare && (
                <button
                  type="button"
                  onClick={onOpenShare}
                  aria-label="Bagikan hasil mix ke Explore"
                  className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg bg-transparent text-[#59647d] transition-all duration-200 hover:scale-110 hover:text-[#1348d8] active:scale-95 focus-visible:ring-2 focus-visible:ring-[#1348d8]/50 focus-visible:outline-none dark:text-blue-200/65 dark:hover:text-[#93c5fd]"
                >
                  <Share2 className="h-[17px] w-[17px]" aria-hidden="true" />
                </button>
              )}
            </div>
          )}

          {downloadUrl ? (
            <a
              href={downloadUrl}
              download={downloadFilename}
              aria-label={`Unduh ${downloadFilename}`}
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
          onPointerDown={() => {
            isScrubbingRef.current = true;
            scrubValueRef.current = currentTime;
            const finishScrub = () => {
              window.removeEventListener("pointerup", finishScrub);
              window.removeEventListener("pointercancel", finishScrub);
              if (!isScrubbingRef.current) return;
              isScrubbingRef.current = false;
              handleSeek(scrubValueRef.current);
            };
            window.addEventListener("pointerup", finishScrub);
            window.addEventListener("pointercancel", finishScrub);
          }}
          onChange={(e) => {
            const val = Number(e.target.value);
            scrubValueRef.current = val;
            setCurrentTime(val);
            if (!isScrubbingRef.current) {
              handleSeek(val);
            } else {
              drawWaveform(val, visualBlendRef.current, mix !== null);
            }
          }}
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
      <div className="mt-3 flex items-center justify-center gap-1 sm:gap-2 xl:gap-5">
          <button
            type="button"
            disabled={!mix}
            onClick={() =>
              handleSwitchVariant(activeVariant === "mixed" ? "original" : "mixed")
            }
            data-tip="Tukar A (Original) / B (AI Mix)"
            aria-label="Tukar A Original atau B AI Mix"
            className={`relative cursor-pointer rounded-full px-1.5 py-1 font-mono-num sm:px-2.5 text-[11px] font-bold transition-colors duration-300 disabled:cursor-not-allowed disabled:opacity-35 ${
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
            className="cursor-pointer rounded-full p-1.5 sm:p-2 text-[#111626] transition-colors hover:bg-[#0f172a]/8 disabled:cursor-not-allowed disabled:opacity-35 dark:text-white/90 dark:hover:bg-white/12 dark:hover:text-white"
          >
            <SkipBack className="h-4 w-4 fill-current sm:h-5 sm:w-5" aria-hidden="true" />
          </button>

          <button
            type="button"
            disabled={!mix}
            onClick={handleTogglePlay}
            aria-label={
              isAudioLoading
                ? "Menyiapkan audio sinkron"
                : isPlaying
                  ? "Jeda pemutaran"
                  : "Putar mix"
            }
            className="flex h-12 w-12 shrink-0 cursor-pointer sm:h-14 sm:w-14 items-center justify-center rounded-full bg-[#1348d8] text-white shadow-[0_10px_24px_rgba(19,72,216,0.34)] transition-transform hover:scale-[1.04] hover:bg-[#0f3ab3] focus:outline-none focus-visible:ring-4 focus-visible:ring-[#1348d8]/30 disabled:cursor-not-allowed disabled:bg-[#0f172a]/16 disabled:text-[#64708a] disabled:shadow-none dark:bg-gradient-to-br dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_10px_28px_rgba(59,130,246,0.48)] dark:disabled:bg-white/15 dark:disabled:bg-none dark:disabled:text-white/40"
          >
            {isAudioLoading ? (
              <Loader2 className="h-6 w-6 animate-spin" aria-hidden="true" />
            ) : isPlaying ? (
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
            className="cursor-pointer rounded-full p-1.5 sm:p-2 text-[#111626] transition-colors hover:bg-[#0f172a]/8 disabled:cursor-not-allowed disabled:opacity-35 dark:text-white/90 dark:hover:bg-white/12 dark:hover:text-white"
          >
            <RotateCcw className="h-4 w-4 sm:h-[18px] sm:w-[18px]" aria-hidden="true" />
          </button>

          <button
            type="button"
            disabled={!mix}
            onClick={() => setIsLooping((v) => !v)}
            aria-label="Ulang otomatis"
            aria-pressed={isLooping}
            className={`cursor-pointer rounded-full p-1.5 sm:p-2 transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${
              isLooping
                ? "bg-[#1348d8]/12 text-[#1348d8] dark:bg-[#3b82f6]/25 dark:text-[#93c5fd]"
                : "text-[#434d63] hover:bg-[#0f172a]/8 hover:text-[#111626] dark:text-blue-100/70 dark:hover:bg-white/12 dark:hover:text-white"
            }`}
          >
            <Repeat className="h-4 w-4 sm:h-[18px] sm:w-[18px]" aria-hidden="true" />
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

      {/* Compact Audio Safety Readout (always mounted to prevent layout shift before/after mix) */}
      <div
        className={`mt-4 grid grid-cols-4 gap-1.5 rounded-[16px] border border-[#0f172a]/8 bg-white/55 px-2.5 py-2 text-center transition-opacity duration-200 dark:border-white/14 dark:bg-white/6 ${
          mix ? "opacity-100" : "opacity-65"
        }`}
      >
        <div>
          <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
            Peak
          </p>
          <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#111626] dark:text-white">
            {mix ? mix.metrics.peak_dbfs.toFixed(1) : "--"}
          </p>
        </div>
        <div>
          <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
            Clip
          </p>
          <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#111626] dark:text-white">
            {mix ? `${(mix.metrics.clipping_rate * 100).toFixed(2)}%` : "--"}
          </p>
        </div>
        <div>
          <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
            Limiter
          </p>
          <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#1348d8] dark:text-[#93c5fd]">
            {mix ? `${mix.metrics.limiter_gain_reduction_db.toFixed(1)} dB` : "--"}
          </p>
        </div>
        <div>
          <p className="text-[9px] font-semibold tracking-[0.14em] text-[#59647d] uppercase dark:text-blue-200/60">
            Latensi
          </p>
          <p className="font-mono-num mt-0.5 text-[11px] font-semibold text-[#111626] dark:text-white">
            {mix
              ? mix.latency_ms >= 1000
                ? `${(mix.latency_ms / 1000).toFixed(1)}s`
                : `${mix.latency_ms.toFixed(0)}ms`
              : "--"}
          </p>
        </div>
      </div>
    </section>
  );
}
