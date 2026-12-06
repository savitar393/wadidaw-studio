import { useEffect, useMemo, useState } from "react";
import {
  ArrowUpRight,
  ChevronDown,
  Disc3,
  Heart,
  Loader2,
  Lock,
  MoveHorizontal,
  Search,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import { deleteLibraryItem, fetchLibrary } from "../lib/api";
import { FavoriteButton } from "./FavoriteButton";
import { FeedbackButtons } from "./FeedbackButtons";
import {
  EQ_BAND_ORDER,
  STEM_META,
  STEM_ORDER,
  type FeedbackRating,
  type MixHistoryItem,
  type UserPublic,
} from "../types/api";

interface LibraryPageProps {
  currentUser: UserPublic | null;
  onGoToProfile: () => void;
  onLoadHistoryToStudio: (item: MixHistoryItem) => void;
  onFavoriteChange: (id: number, favorite: boolean) => Promise<MixHistoryItem>;
  onFeedbackChange: (item: MixHistoryItem, rating: FeedbackRating) => Promise<void>;
}

type LibraryFilter = "mine" | "favorites" | "all";
type SortKey = "newest" | "title" | "peak";

function formatDate(ts: number): string {
  try {
    return new Intl.DateTimeFormat("id-ID", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
    }).format(new Date(ts * 1000));
  } catch {
    return "";
  }
}

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0:00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function formatLatency(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "--";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

function formatAnalysisMode(mode: string): string {
  if (mode === "auto_active") return "Auto";
  if (mode === "full_sliding") return "Full";
  if (mode === "manual") return "Manual";
  return mode;
}

function formatModelShort(modelUsed: string): string {
  const lower = modelUsed.toLowerCase();
  if (lower.includes("cnn_scratch") || lower.includes("scratch")) return "CNN Scratch";
  if (lower.includes("beats")) return "BEATs";
  if (lower.includes("mert")) return "MERT";
  if (lower.includes("ast")) return "AST";
  if (lower.includes("panns")) return "PANNs";
  if (lower.includes("yamnet")) return "YAMNet";
  if (lower.includes("cnn")) return "CNN";
  if (lower.includes("dsp") || lower.includes("fallback")) return "DSP";
  return modelUsed.slice(0, 12);
}

function formatPanCompact(value: number): string {
  if (Math.abs(value) < 0.01) return "C";
  return `${Math.round(Math.abs(value) * 100)}${value < 0 ? "L" : "R"}`;
}

export function LibraryPage({
  currentUser,
  onGoToProfile,
  onLoadHistoryToStudio,
  onFavoriteChange,
  onFeedbackChange,
}: LibraryPageProps) {
  const [filter, setFilter] = useState<LibraryFilter>("mine");
  const [searchQuery, setSearchQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortKey>("newest");
  const [items, setItems] = useState<MixHistoryItem[]>([]);
  const [myCounts, setMyCounts] = useState<{ total: number; favorites: number }>({
    total: 0,
    favorites: 0,
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [savingFavoriteId, setSavingFavoriteId] = useState<number | null>(null);
  const [savingFeedbackId, setSavingFeedbackId] = useState<number | null>(null);
  const [expandedId, setExpandedId] = useState<number | null>(null);

  const isAdmin = currentUser?.role === "admin";
  const filterTabs: Array<{ id: LibraryFilter; label: string }> = isAdmin
    ? [
        { id: "mine", label: "Semua" },
        { id: "favorites", label: "Favorites" },
        { id: "all", label: "Semua User" },
      ]
    : [
        { id: "mine", label: "Semua" },
        { id: "favorites", label: "Favorites" },
      ];
  const activeTabIndex = Math.max(
    0,
    filterTabs.findIndex((tab) => tab.id === filter)
  );

  useEffect(() => {
    if (!currentUser) {
      setItems([]);
      return;
    }
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const effectiveScope = currentUser?.role === "admin" && filter === "all" ? "all" : "mine";
        const data = await fetchLibrary(effectiveScope, false);
        if (!cancelled) {
          setItems(data);
          if (effectiveScope === "mine") {
            setMyCounts({
              total: data.length,
              favorites: data.filter((entry) => entry.is_favorite).length,
            });
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : "Gagal memuat riwayat library."
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [currentUser, filter === "all" ? "all" : "mine"]);

  const favoriteCount = useMemo(
    () =>
      filter === "all"
        ? myCounts.favorites
        : items.filter((item) => item.is_favorite).length,
    [items, filter, myCounts.favorites]
  );
  const myTotalCount = filter === "all" ? myCounts.total : items.length;

  const visibleItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = items.filter((item) => {
      if (filter === "favorites" && !item.is_favorite) return false;
      if (!q) return true;
      return (
        item.track_title.toLowerCase().includes(q) ||
        item.prompt.toLowerCase().includes(q) ||
        item.model_used.toLowerCase().includes(q) ||
        item.owner_name.toLowerCase().includes(q)
      );
    });
    const sorted = [...filtered];
    if (sortBy === "title") {
      sorted.sort((a, b) => a.track_title.localeCompare(b.track_title, "id"));
    } else if (sortBy === "peak") {
      sorted.sort((a, b) => b.metrics.peak_dbfs - a.metrics.peak_dbfs);
    } else {
      sorted.sort((a, b) => b.created_at - a.created_at);
    }
    return sorted;
  }, [items, filter, searchQuery, sortBy]);

  async function handleFavorite(item: MixHistoryItem) {
    setSavingFavoriteId(item.id);
    setError(null);
    try {
      const updated = await onFavoriteChange(item.id, !item.is_favorite);
      setItems((prev) => prev.map((entry) => (entry.id === updated.id ? updated : entry)));
      if (filter === "all" && item.user_id === currentUser?.id) {
        setMyCounts((prev) => ({
          ...prev,
          favorites: Math.max(0, prev.favorites + (updated.is_favorite ? 1 : -1)),
        }));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memperbarui Favorites.");
    } finally {
      setSavingFavoriteId(null);
    }
  }

  async function handleFeedback(item: MixHistoryItem, nextRating: FeedbackRating) {
    setSavingFeedbackId(item.id);
    setError(null);
    try {
      await onFeedbackChange(item, nextRating);
      setItems((prev) =>
        prev.map((entry) =>
          entry.id === item.id
            ? { ...entry, feedback_rating: nextRating === 0 ? null : nextRating }
            : entry
        )
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menyimpan penilaian.");
    } finally {
      setSavingFeedbackId(null);
    }
  }

  async function handleDelete(itemId: number) {
    setDeletingId(itemId);
    setError(null);
    try {
      await deleteLibraryItem(itemId);
      const deleted = items.find((item) => item.id === itemId);
      setItems((prev) => prev.filter((item) => item.id !== itemId));
      if (filter === "all" && deleted && deleted.user_id === currentUser?.id) {
        setMyCounts((prev) => ({
          total: Math.max(0, prev.total - 1),
          favorites: Math.max(0, prev.favorites - (deleted.is_favorite ? 1 : 0)),
        }));
      }
      if (expandedId === itemId) setExpandedId(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Gagal menghapus riwayat mix."
      );
    } finally {
      setDeletingId(null);
    }
  }

  if (!currentUser) {
    return (
      <section className="soft-card mx-auto max-w-xl rounded-[28px] p-8 text-center">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-[#1348d8]/10 text-[#1348d8] dark:border dark:border-white/20 dark:bg-white/10 dark:text-[#93c5fd]">
          <Lock className="h-5 w-5" aria-hidden="true" />
        </div>
        <h2 className="mt-4 text-lg font-bold text-[#111626] dark:text-white">
          LOCKED
        </h2>
        <p className="mt-2 text-xs leading-relaxed text-[#4b556b] dark:text-blue-100/75">
          <span className="block">Sign in untuk membuka fitur LIBRARY.</span>
          <span className="block">Kamu akan dapat menyimpan riwayat mix dan favorites-mu!</span>
        </p>
        <button
          type="button"
          onClick={onGoToProfile}
          className="mt-5 inline-flex cursor-pointer items-center gap-2 rounded-full bg-[#1348d8] px-5 py-2.5 text-xs font-semibold tracking-[0.08em] text-white uppercase shadow-sm transition-colors hover:bg-[#0f3ab3] dark:bg-gradient-to-r dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_8px_24px_rgba(59,130,246,0.45)]"
        >
          <span>SIGN IN / UP</span>
        </button>
      </section>
    );
  }

  return (
    <section className="soft-card rounded-[28px] p-5 sm:p-6">
      {/* Standardized Library Header + Sliding Segmented Filter with Inline Counts */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="eyebrow-label">Mix Library</h2>

        <div
          role="tablist"
          aria-label="Filter Mix Library"
          className="relative inline-grid rounded-full bg-[#0f172a]/7 p-0.5 text-[10.5px] font-semibold tracking-[0.1em] uppercase dark:border dark:border-white/15 dark:bg-white/8"
          style={{ gridTemplateColumns: `repeat(${filterTabs.length}, minmax(0, 1fr))` }}
        >
          <span
            aria-hidden="true"
            className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
            style={{
              width: `calc((100% - 4px) / ${filterTabs.length})`,
              transform: `translateX(${activeTabIndex * 100}%)`,
            }}
          />
          {filterTabs.map((tab) => {
            const active = filter === tab.id;
            const isFavTab = tab.id === "favorites";
            const countValue =
              tab.id === "mine"
                ? myTotalCount
                : tab.id === "favorites"
                  ? favoriteCount
                  : filter === "all"
                    ? items.length
                    : null;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setFilter(tab.id)}
                className={`relative z-10 inline-flex min-w-[104px] cursor-pointer items-center justify-center gap-1.5 rounded-full px-3.5 py-1.5 whitespace-nowrap transition-colors duration-200 ${
                  active
                    ? isFavTab
                      ? "text-pink-600 dark:text-pink-300"
                      : "text-[#111626] dark:text-white"
                    : isFavTab
                      ? "text-[#4b556b] hover:text-pink-600 dark:text-blue-100/70 dark:hover:text-pink-300"
                      : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                }`}
              >
                {isFavTab && (
                  <Heart
                    className={`h-3 w-3 shrink-0 ${active ? "fill-current" : ""}`}
                    aria-hidden="true"
                  />
                )}
                <span className="leading-none">{tab.label}</span>
                {countValue !== null && (
                  <span className="leading-none font-semibold tabular-nums opacity-65">
                    {countValue}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Search & Sort Toolbar */}
      {(items.length > 0 || searchQuery.trim().length > 0) && (
        <div className="mt-4 flex flex-wrap items-center gap-2.5">
          <div className="soft-row relative flex min-w-[200px] flex-1 items-center rounded-xl px-3 py-2 focus-within:border-[#1348d8]/45 dark:focus-within:border-[#93c5fd]/50">
            <Search
              className="mr-2 h-3.5 w-3.5 shrink-0 text-[#64708a] dark:text-blue-200/55"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Cari riwayat mix"
              placeholder="Cari judul lagu, prompt, atau model..."
              className="w-full bg-transparent text-xs font-medium text-[#111626] placeholder:text-[#6b758c] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Bersihkan pencarian"
                className="ml-1 flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded-full text-[#64708a] hover:text-[#111626] dark:text-blue-200/60 dark:hover:text-white"
              >
                <X className="h-3 w-3" aria-hidden="true" />
              </button>
            )}
          </div>

          <label className="soft-row inline-flex items-center gap-2 rounded-xl px-3 py-2 text-[11px] font-semibold text-[#434d63] dark:text-blue-100/80">
            <span className="meta-tracked text-[9.5px]">Urutkan</span>
            <select
              aria-label="Urutkan riwayat mix"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as SortKey)}
              className="cursor-pointer bg-transparent text-[11.5px] font-semibold text-[#111626] focus:outline-none dark:text-white"
            >
              <option value="newest">Terbaru</option>
              <option value="title">Judul A–Z</option>
              <option value="peak">Peak Tertinggi</option>
            </select>
          </label>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-4 rounded-2xl border border-red-200 bg-red-50/90 px-4 py-2.5 text-xs text-red-700 dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
        >
          {error}
        </div>
      )}

      <div className="mt-4">
        {loading ? (
          <div className="flex items-center justify-center py-14 text-xs text-[#4b556b] dark:text-blue-100/75">
            <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
            Memuat riwayat mix...
          </div>
        ) : visibleItems.length === 0 ? (
          <div className="soft-row rounded-2xl px-6 py-12 text-center">
            <p className="text-sm font-semibold text-[#111626] dark:text-white">
              {searchQuery.trim()
                ? "Tidak Ada Hasil yang Cocok"
                : filter === "favorites"
                  ? "Belum Ada Favorites"
                  : "Belum Ada Riwayat Mix"}
            </p>
            <p className="meta-tracked mt-1.5">
              {searchQuery.trim()
                ? "Coba kata kunci lain untuk judul atau instruksi prompt"
                : filter === "favorites"
                  ? "Klik ikon hati pada hasil mix untuk menyimpannya ke Favorites"
                  : "Jalankan mixing di halaman Home untuk menyimpan riwayat secara otomatis"}
            </p>
          </div>
        ) : (
          <div className="soft-row overflow-hidden rounded-2xl">
            {/* Standardized Desktop Column Header */}
            <div className="hidden border-b border-[#0f172a]/8 bg-white/35 px-4 py-2.5 lg:grid lg:grid-cols-[minmax(0,1.12fr)_minmax(240px,0.92fr)_184px] lg:items-center lg:gap-x-8 dark:border-white/10 dark:bg-white/[0.03]">
              <span className="meta-tracked text-[9.5px]">Track &amp; Instruksi</span>
              <span className="meta-tracked text-[9.5px] lg:pr-4">Stem Gains (dB)</span>
              <span aria-hidden="true" />
            </div>

            <div className="divide-y divide-[#0f172a]/7 dark:divide-white/10">
              {visibleItems.map((item) => {
                const isOwner = item.user_id === currentUser.id;
                const hasEq = Boolean(item.enable_eq && item.eq_db);
                const hasPan = Boolean(item.pan_model_id || item.pans || item.widths);
                const hasDetails = hasEq || hasPan;
                const isExpanded = expandedId === item.id;

                return (
                  <article
                    key={item.id}
                    className="group transition-colors duration-150 hover:bg-white/55 dark:hover:bg-white/[0.04]"
                  >
                    <div className="grid grid-cols-1 gap-3 px-4 py-3.5 lg:grid-cols-[minmax(0,1.12fr)_minmax(240px,0.92fr)_184px] lg:items-center lg:gap-x-8">
                      {/* Column 1: Artwork Anchor + Track Identity + Metadata */}
                      <div className="flex min-w-0 items-start gap-3">
                        <button
                          type="button"
                          onClick={() => onLoadHistoryToStudio(item)}
                          aria-label={`Buka ${item.track_title} di Studio`}
                          className="art-grain relative mt-0.5 flex h-11 w-11 shrink-0 cursor-pointer items-center justify-center rounded-xl text-white shadow-sm transition-transform duration-200 group-hover:scale-[1.03] active:scale-95"
                          style={{
                            background:
                              hasEq || hasPan
                                ? "radial-gradient(circle at 28% 28%, #93d5ff 0%, #2563eb 52%, #102a7a 100%)"
                                : "radial-gradient(circle at 30% 30%, #60a5fa 0%, #1d4ed8 55%, #0c1f59 100%)",
                          }}
                        >
                          <Disc3 className="h-5 w-5 opacity-95" aria-hidden="true" />
                        </button>

                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                            <button
                              type="button"
                              onClick={() => onLoadHistoryToStudio(item)}
                              className="max-w-full cursor-pointer truncate text-left text-[14px] leading-snug font-bold text-[#111626] transition-colors hover:text-[#1348d8] dark:text-white dark:hover:text-[#93c5fd]"
                            >
                              {item.track_title}
                            </button>

                            <span className="font-mono-num text-[10px] font-semibold tracking-[0.06em] text-[#1348d8] uppercase dark:text-[#93c5fd]">
                              {formatModelShort(item.model_used)}
                            </span>
                            <span className="text-[#94a3b8] dark:text-white/25" aria-hidden="true">·</span>
                            <span className="text-[10.5px] font-medium text-[#53607a] dark:text-blue-200/70">
                              {formatAnalysisMode(item.analysis_mode)}
                            </span>

                            {hasEq && (
                              <span className="inline-flex items-center gap-0.5 text-[10px] font-semibold text-[#3d4861] dark:text-blue-100/80">
                                <SlidersHorizontal className="h-2.5 w-2.5 text-[#1348d8] dark:text-[#60a5fa]" aria-hidden="true" />
                                EQ
                              </span>
                            )}
                            {hasPan && (
                              <span className="inline-flex items-center gap-0.5 text-[10px] font-semibold text-[#3d4861] dark:text-blue-100/80">
                                <MoveHorizontal className="h-2.5 w-2.5 text-[#1348d8] dark:text-[#60a5fa]" aria-hidden="true" />
                                Pan
                              </span>
                            )}
                            {filter === "all" && (
                              <span className="rounded-md bg-[#0f172a]/6 px-1.5 py-0.5 text-[10px] font-medium text-[#434d63] dark:bg-white/10 dark:text-blue-100/80">
                                {item.owner_name}
                              </span>
                            )}
                          </div>

                          <p className="mt-0.5 truncate text-[12px] text-[#3d4861] dark:text-blue-100/80">
                            {item.prompt}
                          </p>

                          <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono-num text-[10.5px] text-[#64708a] dark:text-blue-200/55">
                            <span>{formatDate(item.created_at)}</span>
                            <span aria-hidden="true">·</span>
                            <span>{formatDuration(item.duration_sec)}</span>
                            <span aria-hidden="true">·</span>
                            <span>Peak {item.metrics.peak_dbfs.toFixed(1)} dBFS</span>
                            <span aria-hidden="true">·</span>
                            <span>Clip {(item.metrics.clipping_rate * 100).toFixed(2)}%</span>
                            <span aria-hidden="true">·</span>
                            <span>{formatLatency(item.latency_ms)}</span>
                          </div>
                        </div>
                      </div>

                      {/* Column 2: Compact 4-Stem Gain Matrix with Centered Bipolar Level Bars */}
                      <div className="grid grid-cols-4 gap-2.5 pl-14 lg:pr-4 lg:pl-0">
                        {STEM_ORDER.map((stem) => {
                          const val = item.gains_db[stem] ?? 0;
                          const clamped = Math.max(-12, Math.min(12, val));
                          const widthPct = (Math.abs(clamped) / 12) * 50;
                          const isPositive = clamped >= 0;

                          return (
                            <div key={stem} className="min-w-0">
                              <div className="flex items-baseline justify-between gap-1">
                                <span className="text-[9.5px] font-semibold tracking-[0.1em] text-[#64708a] uppercase dark:text-blue-200/55">
                                  {STEM_META[stem].shortLabel}
                                </span>
                                <span
                                  className={`font-mono-num text-[11px] font-semibold tabular-nums ${
                                    val > 0.25
                                      ? "text-[#1348d8] dark:text-[#93c5fd]"
                                      : val < -0.25
                                        ? "text-[#475569] dark:text-blue-100/75"
                                        : "text-[#64708a] dark:text-blue-200/55"
                                  }`}
                                >
                                  {val > 0 ? "+" : ""}
                                  {val.toFixed(1)}
                                </span>
                              </div>
                              {/* Centered bipolar gain bar */}
                              <div className="relative mt-1 h-1 w-full overflow-hidden rounded-full bg-[#0f172a]/10 dark:bg-white/12">
                                <div
                                  className="absolute top-0 bottom-0 left-1/2 w-px -translate-x-1/2 bg-[#0f172a]/20 dark:bg-white/25"
                                  aria-hidden="true"
                                />
                                <div
                                  className={`absolute top-0 bottom-0 rounded-full ${
                                    isPositive
                                      ? "bg-[#1348d8] dark:bg-[#60a5fa]"
                                      : "bg-[#64748b] dark:bg-blue-200/55"
                                  }`}
                                  style={{
                                    left: isPositive ? "50%" : `${50 - widthPct}%`,
                                    width: `${Math.max(widthPct, 2)}%`,
                                  }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>

                      {/* Column 3: Standardized Action Cluster */}
                      <div className="flex items-center justify-between gap-1 pl-14 lg:justify-end lg:pl-0">
                        <div className="flex items-center gap-0.5">
                          {isOwner && (
                            <>
                              <FeedbackButtons
                                rating={item.feedback_rating ?? null}
                                disabled={savingFeedbackId === item.id || deletingId === item.id}
                                onRate={(next) => void handleFeedback(item, next)}
                                contextLabel={`hasil mix ${item.track_title}`}
                                size="sm"
                              />
                              <FavoriteButton
                                favorite={item.is_favorite}
                                disabled={savingFavoriteId === item.id || deletingId === item.id}
                                onToggle={() => void handleFavorite(item)}
                                size="sm"
                              />
                            </>
                          )}
                        </div>

                        <div className="flex items-center gap-1">
                          {hasDetails && (
                            <button
                              type="button"
                              onClick={() => setExpandedId(isExpanded ? null : item.id)}
                              aria-expanded={isExpanded}
                              aria-label={`Detail EQ & Panning untuk ${item.track_title}`}
                              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg text-[#59647d] transition-colors hover:bg-[#0f172a]/7 hover:text-[#111626] dark:text-blue-200/65 dark:hover:bg-white/10 dark:hover:text-white"
                            >
                              <ChevronDown
                                className={`h-3.5 w-3.5 transition-transform duration-200 ${
                                  isExpanded ? "rotate-180" : ""
                                }`}
                                aria-hidden="true"
                              />
                            </button>
                          )}

                          <button
                            type="button"
                            onClick={() => onLoadHistoryToStudio(item)}
                            aria-label={`Buka ${item.track_title} di Studio`}
                            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg text-[#1348d8] transition-all duration-150 hover:bg-[#1348d8]/10 hover:text-[#0f3ab3] dark:text-[#93c5fd] dark:hover:bg-white/12 dark:hover:text-white"
                          >
                            <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
                          </button>

                          <button
                            type="button"
                            disabled={deletingId === item.id}
                            onClick={() => void handleDelete(item.id)}
                            aria-label={`Hapus riwayat ${item.track_title}`}
                            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg text-[#64708a] transition-colors hover:bg-red-50 hover:text-red-600 disabled:opacity-40 dark:text-blue-200/60 dark:hover:bg-red-500/20 dark:hover:text-red-300"
                          >
                            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    </div>

                    {/* Optional Expanded Technical Strip (EQ & Panning) */}
                    {hasDetails && isExpanded && (
                      <div className="border-t border-[#0f172a]/6 bg-white/30 px-4 py-2.5 pl-[68px] text-[11px] dark:border-white/8 dark:bg-white/[0.02]">
                        <div className="flex flex-wrap gap-x-6 gap-y-2">
                          {hasEq && item.eq_db && (
                            <div className="min-w-[200px]">
                              <p className="meta-tracked text-[9px]">3-Band EQ (L / M / H dB)</p>
                              <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 font-mono-num text-[10.5px] text-[#333c52] dark:text-blue-100/80">
                                {STEM_ORDER.map((stem) => {
                                  const bands = item.eq_db?.[stem];
                                  if (!bands) return null;
                                  const summary = EQ_BAND_ORDER.map((b) => {
                                    const v = bands[b] ?? 0;
                                    return `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
                                  }).join("/");
                                  return (
                                    <span key={stem}>
                                      <strong className="text-[#53607a] dark:text-blue-200/65">
                                        {STEM_META[stem].shortLabel}
                                      </strong>{" "}
                                      {summary}
                                    </span>
                                  );
                                })}
                              </div>
                            </div>
                          )}

                          {hasPan && (
                            <div className="min-w-[200px]">
                              <p className="meta-tracked text-[9px]">
                                Panning &amp; Width {item.pan_model_id ? `· ${item.pan_model_id}` : ""}
                              </p>
                              <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 font-mono-num text-[10.5px] text-[#333c52] dark:text-blue-100/80">
                                {STEM_ORDER.map((stem) => {
                                  const p = item.pans?.[stem] ?? 0;
                                  const w = item.widths?.[stem] ?? 1;
                                  return (
                                    <span key={stem}>
                                      <strong className="text-[#53607a] dark:text-blue-200/65">
                                        {STEM_META[stem].shortLabel}
                                      </strong>{" "}
                                      {formatPanCompact(p)} · {Math.round(w * 100)}%
                                    </span>
                                  );
                                })}
                              </div>
                            </div>
                          )}
                        </div>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
