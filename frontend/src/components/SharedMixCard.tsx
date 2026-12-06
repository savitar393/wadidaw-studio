import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  ChevronDown,
  Globe,
  Heart,
  Loader2,
  Lock,
  Pause,
  Pin,
  Play,
  Shield,
  ThumbsUp,
  Trash2,
} from "lucide-react";
import { authHeaders } from "../lib/api";
import {
  EQ_BAND_ORDER,
  STEM_META,
  STEM_ORDER,
  type CreatorProfile,
  type SharedMixPost,
} from "../types/api";
import { CreatorAvatar, FollowActionButton } from "./SocialAtoms";

interface SharedMixCardProps {
  post: SharedMixPost;
  isAuthenticated: boolean;
  showFollowButton?: boolean;
  showOwnerControls?: boolean;
  busyFollow?: boolean;
  onOpenAuthor: (username: string) => void;
  onToggleFollow?: (author: CreatorProfile) => void;
  onToggleLike: (post: SharedMixPost) => void;
  onToggleSave: (post: SharedMixPost) => void;
  onTryInStudio: (post: SharedMixPost) => void;
  onTogglePin?: (post: SharedMixPost) => void;
  onToggleVisibility?: (post: SharedMixPost) => void;
  onDelete?: (post: SharedMixPost) => void;
  onRequireAuth: () => void;
}

const FEED_PLAY_EVENT = "wadidaw:feed-play";
const AB_FADE_SEC = 0.03;

function formatSharedModelLabel(modelUsed: string): string {
  const lower = modelUsed.toLowerCase();
  if (lower === "encoder_probe_ast") return "AST + IndoBERT";
  if (lower === "encoder_probe_cnn_scratch") return "CNN Scratch + IndoBERT";
  if (lower === "encoder_probe_beats") return "BEATs + IndoBERT";
  if (lower === "encoder_probe_mert") return "MERT + IndoBERT";
  if (lower === "dsp_fallback") return "DSP Rule Parser";
  return modelUsed;
}

function formatSec(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const s = Math.floor(sec);
  return `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, "0")}`;
}

function formatRelativeTime(tsSec: number): string {
  try {
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - tsSec));
    if (diff < 60) return "Baru saja";
    if (diff < 3600) return `${Math.floor(diff / 60)} mnt lalu`;
    if (diff < 86400) return `${Math.floor(diff / 3600)} jam lalu`;
    if (diff < 86400 * 7) return `${Math.floor(diff / 86400)} hari lalu`;
    return new Intl.DateTimeFormat("id-ID", {
      day: "numeric",
      month: "short",
    }).format(new Date(tsSec * 1000));
  } catch {
    return "";
  }
}

function formatPanShort(v: number): string {
  if (Math.abs(v) < 0.01) return "C";
  return `${Math.round(Math.abs(v) * 100)}${v < 0 ? "L" : "R"}`;
}

export function SharedMixCard({
  post,
  isAuthenticated,
  showFollowButton = false,
  showOwnerControls = false,
  busyFollow = false,
  onOpenAuthor,
  onToggleFollow,
  onToggleLike,
  onToggleSave,
  onTryInStudio,
  onTogglePin,
  onToggleVisibility,
  onDelete,
  onRequireAuth,
}: SharedMixCardProps) {
  const [variant, setVariant] = useState<"mixed" | "original">("mixed");
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLoadingAudio, setIsLoadingAudio] = useState(false);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(post.duration_sec);
  const [recipeOpen, setRecipeOpen] = useState(false);
  const [likePop, setLikePop] = useState(false);
  const [savePop, setSavePop] = useState(false);

  const ctxRef = useRef<AudioContext | null>(null);
  const mixBufRef = useRef<AudioBuffer | null>(null);
  const origBufRef = useRef<AudioBuffer | null>(null);
  const activeRef = useRef<{
    mixSrc: AudioBufferSourceNode;
    origSrc: AudioBufferSourceNode;
    mixGain: GainNode;
    origGain: GainNode;
    startCtxTime: number;
    startOffset: number;
    dur: number;
  } | null>(null);
  const offsetRef = useRef(0);
  const variantRef = useRef<"mixed" | "original">("mixed");
  const rafRef = useRef<number | null>(null);

  const stopPlayback = useCallback((resetOffset = false) => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    const cur = activeRef.current;
    const ctx = ctxRef.current;
    if (cur && ctx) {
      const elapsed = Math.max(0, ctx.currentTime - cur.startCtxTime);
      offsetRef.current = resetOffset ? 0 : Math.min(cur.dur, cur.startOffset + elapsed);
      cur.mixSrc.onended = null;
      try {
        cur.mixSrc.stop();
        cur.origSrc.stop();
      } catch {
        // already stopped
      }
      cur.mixSrc.disconnect();
      cur.origSrc.disconnect();
      cur.mixGain.disconnect();
      cur.origGain.disconnect();
      activeRef.current = null;
    } else if (resetOffset) {
      offsetRef.current = 0;
    }
    setIsPlaying(false);
    if (resetOffset) {
      setCurrentTime(0);
    }
  }, []);

  // Pause this card if another feed card starts playing
  useEffect(() => {
    const onOtherPlay = (e: Event) => {
      const custom = e as CustomEvent<number>;
      if (custom.detail !== post.id) {
        stopPlayback(false);
      }
    };
    window.addEventListener(FEED_PLAY_EVENT, onOtherPlay);
    return () => {
      window.removeEventListener(FEED_PLAY_EVENT, onOtherPlay);
      stopPlayback(false);
      if (ctxRef.current) {
        void ctxRef.current.close().catch(() => {});
        ctxRef.current = null;
      }
    };
  }, [post.id, stopPlayback]);

  const ensureBuffers = useCallback(async (): Promise<boolean> => {
    if (mixBufRef.current && origBufRef.current && ctxRef.current) {
      if (ctxRef.current.state === "suspended") {
        await ctxRef.current.resume();
      }
      return true;
    }
    setIsLoadingAudio(true);
    setAudioError(null);
    try {
      const Ctor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!Ctor) throw new Error("Browser tidak mendukung Web Audio API.");
      const ctx = ctxRef.current ?? new Ctor();
      ctxRef.current = ctx;
      if (ctx.state === "suspended") await ctx.resume();

      const headers = authHeaders();
      const [mixResp, origResp] = await Promise.all([
        fetch(post.mixed_audio_url, { headers }),
        fetch(post.original_audio_url, { headers }),
      ]);
      if (!mixResp.ok || !origResp.ok) {
        throw new Error("Audio preview tidak tersedia.");
      }
      const [mixArr, origArr] = await Promise.all([
        mixResp.arrayBuffer(),
        origResp.arrayBuffer(),
      ]);
      const [mixBuf, origBuf] = await Promise.all([
        ctx.decodeAudioData(mixArr),
        ctx.decodeAudioData(origArr),
      ]);
      mixBufRef.current = mixBuf;
      origBufRef.current = origBuf;
      setDuration(Math.min(mixBuf.duration, origBuf.duration));
      return true;
    } catch (err) {
      setAudioError(err instanceof Error ? err.message : "Gagal memuat audio.");
      return false;
    } finally {
      setIsLoadingAudio(false);
    }
  }, [post.mixed_audio_url, post.original_audio_url]);

  const startAtOffset = useCallback(
    (startOffset: number) => {
      const ctx = ctxRef.current;
      const mixBuf = mixBufRef.current;
      const origBuf = origBufRef.current;
      if (!ctx || !mixBuf || !origBuf) return;

      stopPlayback(false);
      window.dispatchEvent(new CustomEvent(FEED_PLAY_EVENT, { detail: post.id }));

      const dur = Math.min(mixBuf.duration, origBuf.duration);
      const clamped = Math.max(0, Math.min(Math.max(0, dur - 0.05), startOffset));
      const startCtxTime = ctx.currentTime + 0.015;

      const mixGain = ctx.createGain();
      const origGain = ctx.createGain();
      const isMix = variantRef.current === "mixed";
      mixGain.gain.setValueAtTime(isMix ? 1 : 0, ctx.currentTime);
      origGain.gain.setValueAtTime(isMix ? 0 : 1, ctx.currentTime);
      mixGain.connect(ctx.destination);
      origGain.connect(ctx.destination);

      const mixSrc = ctx.createBufferSource();
      const origSrc = ctx.createBufferSource();
      mixSrc.buffer = mixBuf;
      origSrc.buffer = origBuf;
      mixSrc.connect(mixGain);
      origSrc.connect(origGain);

      mixSrc.onended = () => {
        if (activeRef.current?.mixSrc === mixSrc) {
          stopPlayback(true);
        }
      };

      mixSrc.start(startCtxTime, clamped);
      origSrc.start(startCtxTime, clamped);

      activeRef.current = {
        mixSrc,
        origSrc,
        mixGain,
        origGain,
        startCtxTime,
        startOffset: clamped,
        dur,
      };
      offsetRef.current = clamped;
      setIsPlaying(true);

      const tick = () => {
        const cur = activeRef.current;
        const c = ctxRef.current;
        if (!cur || !c) return;
        const pos = Math.min(cur.dur, cur.startOffset + Math.max(0, c.currentTime - cur.startCtxTime));
        setCurrentTime(pos);
        rafRef.current = window.requestAnimationFrame(tick);
      };
      rafRef.current = window.requestAnimationFrame(tick);
    },
    [post.id, stopPlayback]
  );

  async function handleTogglePlay() {
    if (isPlaying) {
      stopPlayback(false);
      return;
    }
    const ready = await ensureBuffers();
    if (!ready) return;
    const startFrom = offsetRef.current >= duration - 0.1 ? 0 : offsetRef.current;
    startAtOffset(startFrom);
  }

  async function handleSeekRatio(ratio: number) {
    const targetSec = Math.max(0, Math.min(duration, ratio * duration));
    offsetRef.current = targetSec;
    setCurrentTime(targetSec);
    if (isPlaying) {
      startAtOffset(targetSec);
    } else {
      const ready = await ensureBuffers();
      if (ready) startAtOffset(targetSec);
    }
  }

  function handleSwitchVariant(next: "mixed" | "original") {
    if (next === variantRef.current) return;
    variantRef.current = next;
    setVariant(next);
    const cur = activeRef.current;
    const ctx = ctxRef.current;
    if (cur && ctx) {
      const now = ctx.currentTime;
      cur.mixGain.gain.cancelScheduledValues(now);
      cur.origGain.gain.cancelScheduledValues(now);
      cur.mixGain.gain.setValueAtTime(cur.mixGain.gain.value, now);
      cur.origGain.gain.setValueAtTime(cur.origGain.gain.value, now);
      cur.mixGain.gain.linearRampToValueAtTime(next === "mixed" ? 1 : 0, now + AB_FADE_SEC);
      cur.origGain.gain.linearRampToValueAtTime(next === "original" ? 1 : 0, now + AB_FADE_SEC);
    }
  }

  const peaks = post.peaks.length > 0 ? post.peaks : Array.from({ length: 48 }, (_, i) => 0.25 + 0.4 * Math.abs(Math.sin(i * 0.45)));
  const progressRatio = duration > 0 ? Math.min(1, currentTime / duration) : 0;

  // Build synthetic CreatorProfile adapter for FollowActionButton
  const authorAsCreator: CreatorProfile = {
    id: post.author.id,
    username: post.author.username,
    display_name: post.author.display_name,
    bio: "",
    style_tags: [],
    avatar_url: post.author.avatar_url,
    avatar_color: post.author.avatar_color,
    is_admin: post.author.is_admin,
    created_at: post.created_at,
    mix_count: 0,
    shared_mix_count: 0,
    followers_count: 0,
    following_count: 0,
    mutuals_count: 0,
    is_following: post.author.is_following,
    is_followed_by: post.author.is_followed_by,
    is_mutual: post.author.is_mutual,
    is_self: post.author.is_self,
  };

  return (
    <article className="soft-card rounded-[26px] p-5 transition-all duration-200">
      {/* Author Header */}
      <div className="flex items-start justify-between gap-3">
        <button
          type="button"
          onClick={() => onOpenAuthor(post.author.username)}
          className="group flex min-w-0 cursor-pointer items-center gap-3 text-left"
        >
          <CreatorAvatar
            displayName={post.author.display_name}
            avatarUrl={post.author.avatar_url}
            avatarColor={post.author.avatar_color}
            size="md"
          />
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="truncate text-[14px] font-semibold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
                {post.author.display_name}
              </span>
              {post.author.is_admin && (
                <Shield
                  className="h-3.5 w-3.5 shrink-0 text-[#1348d8] dark:text-[#93c5fd]"
                  aria-hidden="true"
                />
              )}
              {post.is_pinned && (
                <span className="inline-flex items-center gap-0.5 rounded-full bg-[#1348d8]/10 px-2 py-0.5 text-[9.5px] font-semibold text-[#1348d8] dark:bg-[#3b82f6]/20 dark:text-[#93c5fd]">
                  <Pin className="h-2.5 w-2.5" aria-hidden="true" />
                  Dipin
                </span>
              )}
              {post.visibility === "mutuals" && (
                <span className="inline-flex items-center gap-0.5 rounded-full bg-[#0f172a]/7 px-2 py-0.5 text-[9.5px] font-semibold text-[#4b556b] dark:bg-white/12 dark:text-blue-100/80">
                  <Lock className="h-2.5 w-2.5" aria-hidden="true" />
                  Mutual
                </span>
              )}
            </div>
            <p className="text-[11.5px] text-[#59647d] dark:text-blue-200/60">
              @{post.author.username} · {formatRelativeTime(post.created_at)}
            </p>
          </div>
        </button>

        <div className="flex shrink-0 items-center gap-1.5">
          {showFollowButton && !post.author.is_self && onToggleFollow && (
            <FollowActionButton
              creator={authorAsCreator}
              isAuthenticated={isAuthenticated}
              busy={busyFollow}
              compact
              onToggleFollow={onToggleFollow}
              onRequireAuth={onRequireAuth}
            />
          )}

          {showOwnerControls && post.is_owner && (
            <div className="flex items-center gap-1">
              {onTogglePin && (
                <button
                  type="button"
                  onClick={() => onTogglePin(post)}
                  aria-label={post.is_pinned ? "Lepas pin mix" : "Pin mix di profil"}
                  className={`flex h-8 w-8 cursor-pointer items-center justify-center rounded-full transition-colors ${
                    post.is_pinned
                      ? "bg-[#1348d8]/12 text-[#1348d8] dark:bg-[#3b82f6]/25 dark:text-[#93c5fd]"
                      : "text-[#64708a] hover:bg-[#0f172a]/6 hover:text-[#111626] dark:text-blue-200/55 dark:hover:bg-white/10 dark:hover:text-white"
                  }`}
                >
                  <Pin className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              )}
              {onToggleVisibility && (
                <button
                  type="button"
                  onClick={() => onToggleVisibility(post)}
                  aria-label={
                    post.visibility === "public"
                      ? "Ubah ke Hanya Mutual"
                      : "Ubah ke Publik"
                  }
                  className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full text-[#64708a] transition-colors hover:bg-[#0f172a]/6 hover:text-[#111626] dark:text-blue-200/55 dark:hover:bg-white/10 dark:hover:text-white"
                >
                  {post.visibility === "public" ? (
                    <Globe className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                </button>
              )}
              {onDelete && (
                <button
                  type="button"
                  onClick={() => onDelete(post)}
                  aria-label={`Hapus mix ${post.title}`}
                  className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full text-[#64708a] transition-colors hover:bg-red-50 hover:text-red-600 dark:text-blue-200/55 dark:hover:bg-red-500/15 dark:hover:text-red-300"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Title & Caption */}
      <div className="mt-3.5">
        <h3 className="text-[15.5px] font-bold tracking-[-0.01em] text-[#111626] dark:text-white">
          {post.title}
        </h3>
        {post.caption && (
          <p className="mt-1 text-[13px] leading-relaxed text-[#333c52] dark:text-blue-100/80">
            {post.caption}
          </p>
        )}
      </div>

      {/* Inline Sample-Locked A/B Audio Strip */}
      <div className="soft-row mt-3.5 rounded-2xl p-3.5">
        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={isLoadingAudio}
            onClick={() => void handleTogglePlay()}
            aria-label={isPlaying ? `Jeda ${post.title}` : `Putar ${post.title}`}
            className="flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-full bg-[#1348d8] text-white shadow-[0_6px_16px_rgba(19,72,216,0.3)] transition-transform duration-150 hover:scale-105 hover:bg-[#0f3ab3] active:scale-95 disabled:opacity-60 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
          >
            {isLoadingAudio ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : isPlaying ? (
              <Pause className="h-4 w-4 fill-current" aria-hidden="true" />
            ) : (
              <Play className="ml-0.5 h-4 w-4 fill-current" aria-hidden="true" />
            )}
          </button>

          {/* Clickable 48-bar real waveform */}
          <div className="min-w-0 flex-1">
            <div
              role="slider"
              tabIndex={0}
              aria-label="Posisi pemutaran preview mix"
              aria-valuemin={0}
              aria-valuemax={Math.round(duration)}
              aria-valuenow={Math.round(currentTime)}
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = (e.clientX - rect.left) / Math.max(1, rect.width);
                void handleSeekRatio(ratio);
              }}
              onKeyDown={(e) => {
                if (e.key === "ArrowRight") void handleSeekRatio(Math.min(1, progressRatio + 0.08));
                if (e.key === "ArrowLeft") void handleSeekRatio(Math.max(0, progressRatio - 0.08));
              }}
              className="flex h-9 cursor-pointer items-center gap-[2px]"
            >
              {peaks.map((pk, idx) => {
                const barRatio = (idx + 0.5) / peaks.length;
                const played = barRatio <= progressRatio;
                const heightPct = Math.max(14, Math.min(100, Math.round(pk * 100)));
                return (
                  <span
                    key={idx}
                    className={`flex-1 rounded-full transition-colors duration-150 ${
                      played
                        ? variant === "mixed"
                          ? "bg-[#1348d8] dark:bg-[#60a5fa]"
                          : "bg-slate-600 dark:bg-blue-200"
                        : "bg-[#0f172a]/14 dark:bg-white/18"
                    }`}
                    style={{ height: `${heightPct}%` }}
                  />
                );
              })}
            </div>
            <div className="mt-1 flex items-center justify-between gap-2">
              <span className="font-mono-num text-[10.5px] text-[#59647d] dark:text-blue-200/60">
                {formatSec(currentTime)} / {formatSec(duration)}
              </span>

              {/* Sliding A/B Variant Switch */}
              <div
                role="group"
                aria-label="Pilih varian audio A atau B"
                className="relative inline-grid grid-cols-2 rounded-full bg-[#0f172a]/8 p-0.5 text-[10px] font-semibold dark:bg-white/10"
              >
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-full bg-white shadow-xs transition-transform duration-250 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-[#2563eb]"
                  style={{
                    transform: variant === "mixed" ? "translateX(100%)" : "translateX(0%)",
                  }}
                />
                <button
                  type="button"
                  onClick={() => handleSwitchVariant("original")}
                  className={`relative z-10 cursor-pointer rounded-full px-2.5 py-0.5 transition-colors ${
                    variant === "original"
                      ? "text-[#111626] dark:text-white"
                      : "text-[#59647d] dark:text-blue-100/70"
                  }`}
                >
                  A · Asli
                </button>
                <button
                  type="button"
                  onClick={() => handleSwitchVariant("mixed")}
                  className={`relative z-10 cursor-pointer rounded-full px-2.5 py-0.5 transition-colors ${
                    variant === "mixed"
                      ? "text-[#1348d8] dark:text-white"
                      : "text-[#59647d] dark:text-blue-100/70"
                  }`}
                >
                  B · Mix
                </button>
              </div>
            </div>
          </div>
        </div>
        {audioError && (
          <p className="mt-2 text-[11px] text-red-600 dark:text-red-300">{audioError}</p>
        )}
      </div>

      {/* Prompt & Collapsible Recipe */}
      <div className="mt-3 rounded-2xl border border-[#0f172a]/7 bg-[#0f172a]/[0.025] px-3.5 py-2.5 dark:border-white/10 dark:bg-white/[0.04]">
        <div className="flex items-start justify-between gap-2">
          <p className="text-xs leading-relaxed text-[#252d42] dark:text-blue-100/85">
            &ldquo;{post.prompt}&rdquo;
          </p>
          <button
            type="button"
            onClick={() => setRecipeOpen((prev) => !prev)}
            className="inline-flex shrink-0 cursor-pointer items-center gap-1 text-[10.5px] font-semibold text-[#59647d] transition-colors hover:text-[#1348d8] dark:text-blue-200/65 dark:hover:text-[#93c5fd]"
          >
            <span>Resep</span>
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform duration-200 ${
                recipeOpen ? "rotate-180" : ""
              }`}
              aria-hidden="true"
            />
          </button>
        </div>

        <div
          className="grid transition-[grid-template-rows,opacity] duration-250 ease-[cubic-bezier(0.22,1,0.36,1)]"
          style={{
            gridTemplateRows: recipeOpen ? "1fr" : "0fr",
            opacity: recipeOpen ? 1 : 0,
          }}
        >
          <div className="overflow-hidden">
            <div className="mt-2.5 space-y-2 border-t border-[#0f172a]/8 pt-2.5 dark:border-white/10">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]">
                <span className="meta-tracked">Gain (dB)</span>
                {STEM_ORDER.map((stem) => {
                  const val = post.gains_db[stem] ?? 0;
                  return (
                    <span
                      key={stem}
                      className="font-mono-num text-[#252d42] dark:text-blue-100/85"
                    >
                      {STEM_META[stem].shortLabel}{" "}
                      <strong className="font-semibold">
                        {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
                      </strong>
                    </span>
                  );
                })}
              </div>

              {post.enable_eq && post.eq_db && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]">
                  <span className="meta-tracked">3-Band EQ</span>
                  {STEM_ORDER.map((stem) => (
                    <span
                      key={stem}
                      className="font-mono-num text-[#434d63] dark:text-blue-200/75"
                    >
                      {STEM_META[stem].shortLabel}:{" "}
                      {EQ_BAND_ORDER.map((b) => {
                        const v = post.eq_db?.[stem]?.[b] ?? 0;
                        return `${b[0].toUpperCase()}${v >= 0 ? "+" : ""}${v.toFixed(0)}`;
                      }).join("/")}
                    </span>
                  ))}
                </div>
              )}

              {post.enable_pan && post.pans && post.widths && (
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]">
                  <span className="meta-tracked">Pan & Width</span>
                  {STEM_ORDER.map((stem) => (
                    <span
                      key={stem}
                      className="font-mono-num text-[#434d63] dark:text-blue-200/75"
                    >
                      {STEM_META[stem].shortLabel}: {formatPanShort(post.pans?.[stem] ?? 0)} /{" "}
                      {Math.round((post.widths?.[stem] ?? 1) * 100)}%
                    </span>
                  ))}
                </div>
              )}

              <p className="meta-tracked text-[10px]">
                Model: {formatSharedModelLabel(post.model_used)}
                {post.enable_eq ? " · 3-Band EQ" : ""}
                {post.enable_pan ? " · Panning" : ""}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Action Bar: Blue Like, Pink Favorite/Save, & Try in Studio */}
      <div className="mt-3.5 flex items-center justify-between gap-2 pt-0.5">
        <div className="flex items-center gap-4">
          <button
            type="button"
            onClick={() => {
              if (!isAuthenticated) {
                onRequireAuth();
                return;
              }
              setLikePop(true);
              window.setTimeout(() => setLikePop(false), 320);
              onToggleLike(post);
            }}
            aria-pressed={post.is_liked}
            aria-label={post.is_liked ? "Batal sukai mix" : "Sukai mix"}
            className={`group inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold transition-colors duration-200 ${
              post.is_liked
                ? "text-[#2563eb] dark:text-[#60a5fa]"
                : "text-[#59647d] hover:text-[#2563eb] dark:text-blue-200/65 dark:hover:text-[#60a5fa]"
            }`}
          >
            <ThumbsUp
              className={`h-4 w-4 transition-transform duration-200 group-hover:scale-110 ${
                post.is_liked ? "fill-current" : ""
              } ${likePop ? "scale-125" : ""}`}
              aria-hidden="true"
            />
            <span className="font-mono-num">{post.likes_count}</span>
          </button>

          <button
            type="button"
            onClick={() => {
              if (!isAuthenticated) {
                onRequireAuth();
                return;
              }
              setSavePop(true);
              window.setTimeout(() => setSavePop(false), 320);
              onToggleSave(post);
            }}
            aria-pressed={post.is_saved}
            aria-label={post.is_saved ? "Hapus dari tersimpan" : "Simpan ke favorit"}
            className={`group inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold transition-colors duration-200 ${
              post.is_saved
                ? "text-pink-500 dark:text-pink-400"
                : "text-[#59647d] hover:text-pink-500 dark:text-blue-200/65 dark:hover:text-pink-400"
            }`}
          >
            <Heart
              className={`h-4 w-4 transition-transform duration-200 group-hover:scale-110 ${
                post.is_saved ? "fill-current" : ""
              } ${savePop ? "scale-125" : ""}`}
              aria-hidden="true"
            />
            <span className="font-mono-num">{post.saves_count}</span>
          </button>
        </div>

        <button
          type="button"
          onClick={() => onTryInStudio(post)}
          className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[#0f172a]/10 bg-white/65 px-3 py-1.5 text-[11px] font-semibold text-[#111626] transition-all hover:border-[#1348d8]/40 hover:text-[#1348d8] dark:border-white/15 dark:bg-white/8 dark:text-blue-100 dark:hover:border-[#93c5fd]/45 dark:hover:text-white"
        >
          <span>Coba di Studio</span>
          <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>
    </article>
  );
}
