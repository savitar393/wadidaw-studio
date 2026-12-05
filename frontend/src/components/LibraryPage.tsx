import { useEffect, useState } from "react";
import {
  ArrowUpRight,
  Clock,
  Loader2,
  Lock,
  Trash2,
} from "lucide-react";
import { deleteLibraryItem, fetchLibrary } from "../lib/api";
import { FavoriteButton } from "./FavoriteButton";
import {
  STEM_META,
  STEM_ORDER,
  type MixHistoryItem,
  type UserPublic,
} from "../types/api";

interface LibraryPageProps {
  currentUser: UserPublic | null;
  onGoToProfile: () => void;
  onLoadHistoryToStudio: (item: MixHistoryItem) => void;
  onFavoriteChange: (id: number, favorite: boolean) => Promise<MixHistoryItem>;
}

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

export function LibraryPage({
  currentUser,
  onGoToProfile,
  onLoadHistoryToStudio,
  onFavoriteChange,
}: LibraryPageProps) {
  const [scope, setScope] = useState<"mine" | "all">("mine");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [items, setItems] = useState<MixHistoryItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [savingFavorite, setSavingFavorite] = useState(false);
  const visibleItems = favoritesOnly ? items.filter((item) => item.is_favorite) : items;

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
        const effectiveScope = currentUser?.role === "admin" ? scope : "mine";
        const data = await fetchLibrary(effectiveScope, favoritesOnly);
        if (!cancelled) setItems(data);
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
  }, [currentUser, scope, favoritesOnly]);

  async function handleFavorite(item: MixHistoryItem) {
    setSavingFavorite(true);
    setError(null);
    try {
      const updated = await onFavoriteChange(item.id, !item.is_favorite);
      setItems((prev) => prev.map((entry) => entry.id === updated.id ? updated : entry));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memperbarui Favorites.");
    } finally {
      setSavingFavorite(false);
    }
  }

  async function handleDelete(itemId: number) {
    setDeletingId(itemId);
    setError(null);
    try {
      await deleteLibraryItem(itemId);
      setItems((prev) => prev.filter((item) => item.id !== itemId));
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
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="eyebrow-label">Mix Library</h2>
          <p className="meta-tracked mt-1">
            {visibleItems.length} {favoritesOnly ? "Favorites" : "Riwayat Tersimpan"} · {currentUser.display_name}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            aria-pressed={favoritesOnly}
            disabled={savingFavorite}
            onClick={() => {
              setScope("mine");
              setFavoritesOnly(!favoritesOnly);
            }}
            className={`cursor-pointer rounded-full border px-3 py-1 text-[10px] font-semibold tracking-[0.1em] uppercase transition-colors focus-visible:ring-2 focus-visible:ring-pink-400/70 disabled:opacity-60 ${
              favoritesOnly
                ? "border-pink-300 bg-pink-100 text-pink-700 dark:border-pink-400/40 dark:bg-pink-400/15 dark:text-pink-300"
                : "border-[#0f172a]/10 text-[#4b556b] hover:text-pink-600 dark:border-white/15 dark:text-blue-100/75 dark:hover:text-pink-300"
            }`}
          >
            Favorites
          </button>
          {currentUser.role === "admin" && (
            <div className="inline-flex rounded-full bg-[#0f172a]/7 p-0.5 text-[10px] font-semibold tracking-[0.12em] uppercase dark:border dark:border-white/15 dark:bg-white/8">
              <button
                type="button"
                onClick={() => {
                  setFavoritesOnly(false);
                  setScope("mine");
                }}
                className={`cursor-pointer rounded-full px-3 py-1 transition-colors ${
                  scope === "mine" && !favoritesOnly
                    ? "bg-white text-[#111626] shadow-xs dark:bg-white/20 dark:text-white"
                    : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                }`}
              >
                Mix Saya
              </button>
              <button
                type="button"
                onClick={() => {
                  setFavoritesOnly(false);
                  setScope("all");
                }}
                className={`cursor-pointer rounded-full px-3 py-1 transition-colors ${
                  scope === "all"
                    ? "bg-[#1348d8] text-white shadow-xs dark:bg-[#3b82f6] dark:shadow-[0_0_14px_rgba(59,130,246,0.45)]"
                    : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                }`}
              >
                Semua Pengguna (Admin)
              </button>
            </div>
          )}
        </div>
      </div>

      {error && (
        <div className="mb-4 rounded-2xl border border-red-200 bg-red-50/90 px-4 py-2.5 text-xs text-red-700 dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center py-12 text-xs text-[#4b556b] dark:text-blue-100/75">
          <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
          Memuat riwayat mix...
        </div>
      ) : visibleItems.length === 0 ? (
        <div className="soft-row rounded-2xl p-8 text-center">
          <p className="text-sm font-semibold text-[#111626] dark:text-white">
            {favoritesOnly ? "Belum Ada Favorites" : "Belum Ada Riwayat Mix"}
          </p>
          <p className="meta-tracked mt-1">
            {favoritesOnly
              ? "Klik ikon hati pada mix untuk menyimpannya ke Favorites"
              : "Jalankan gain staging di halaman Home untuk menyimpan otomatis ke sini"}
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {visibleItems.map((item) => (
            <article
              key={item.id}
              className="soft-row rounded-2xl p-4 transition-colors hover:border-[#1348d8]/35 dark:hover:border-[#93c5fd]/40"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="truncate text-[14.5px] font-bold text-[#111626] dark:text-white">
                      {item.track_title}
                    </h3>
                    <span className="rounded-full bg-[#1348d8]/10 px-2.5 py-0.5 font-mono-num text-[10px] font-semibold text-[#1348d8] dark:border dark:border-[#93c5fd]/30 dark:bg-[#3b82f6]/20 dark:text-[#bfdbfe]">
                      {item.analysis_mode}
                    </span>
                    {scope === "all" && (
                      <span className="rounded-full bg-[#0f172a]/7 px-2.5 py-0.5 text-[10px] font-medium text-[#434d63] dark:border dark:border-white/15 dark:bg-white/10 dark:text-blue-100/80">
                        {item.owner_name}
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-xs text-[#333c52] dark:text-blue-100/80">
                    &ldquo;{item.prompt}&rdquo;
                  </p>
                  <p className="meta-tracked mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
                    <span className="inline-flex items-center gap-1">
                      <Clock className="h-3 w-3" aria-hidden="true" />
                      {formatDate(item.created_at)}
                    </span>
                    <span>Peak {item.metrics.peak_dbfs.toFixed(2)} dBFS</span>
                    <span>Clip {(item.metrics.clipping_rate * 100).toFixed(2)}%</span>
                    <span>{item.latency_ms.toFixed(0)} ms</span>
                  </p>
                </div>

                <div className="flex items-center gap-1.5">
                  {item.user_id === currentUser.id && (
                    <FavoriteButton
                      favorite={item.is_favorite}
                      disabled={savingFavorite || deletingId === item.id}
                      onToggle={() => void handleFavorite(item)}
                    />
                  )}
                  <button
                    type="button"
                    onClick={() => onLoadHistoryToStudio(item)}
                    aria-label={`Buka ${item.track_title} di Studio`}
                    title="Buka di Studio"
                    className="flex h-8 w-8 cursor-pointer items-center justify-center text-[#1348d8] transition-all duration-150 hover:translate-x-0.5 hover:-translate-y-0.5 hover:text-[#0f3ab3] dark:text-[#93c5fd] dark:hover:text-white"
                  >
                    <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    disabled={deletingId === item.id}
                    onClick={() => void handleDelete(item.id)}
                    aria-label={`Hapus riwayat ${item.track_title}`}
                    title="Hapus"
                    className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full text-[#59647d] transition-colors hover:bg-red-50 hover:text-red-600 disabled:opacity-40 dark:text-blue-200/60 dark:hover:bg-red-500/20 dark:hover:text-red-300"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2 border-t border-[#0f172a]/8 pt-3 dark:border-white/12 sm:grid-cols-4">
                {STEM_ORDER.map((stem) => {
                  const val = item.gains_db[stem] ?? 0;
                  return (
                    <div
                      key={stem}
                      className="flex items-center justify-between rounded-xl bg-[#0f172a]/5 px-3 py-1.5 text-[11px] dark:border dark:border-white/10 dark:bg-white/6"
                    >
                      <span className="font-semibold text-[#434d63] dark:text-blue-100/75">
                        {STEM_META[stem].shortLabel}
                      </span>
                      <span className="font-mono-num font-semibold text-[#111626] dark:text-white">
                        {val > 0 ? "+" : ""}
                        {val.toFixed(2)} dB
                      </span>
                    </div>
                  );
                })}
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
