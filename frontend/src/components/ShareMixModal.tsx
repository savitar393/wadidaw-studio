import { useEffect, useState } from "react";
import { CheckCircle2, Globe, Loader2, Lock, Share2, X } from "lucide-react";
import { publishSharedMix } from "../lib/api";
import type { MixResponse, PostVisibility, SharedMixPost } from "../types/api";

interface ShareMixModalProps {
  open: boolean;
  mix: MixResponse | null;
  defaultTitle: string;
  onClose: () => void;
  onPublished: (post: SharedMixPost) => void;
  onGoToExplore: () => void;
}

export function ShareMixModal({
  open,
  mix,
  defaultTitle,
  onClose,
  onPublished,
  onGoToExplore,
}: ShareMixModalProps) {
  const [title, setTitle] = useState(defaultTitle);
  const [caption, setCaption] = useState("");
  const [visibility, setVisibility] = useState<PostVisibility>("public");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [publishedPost, setPublishedPost] = useState<SharedMixPost | null>(null);

  useEffect(() => {
    if (open) {
      setTitle(defaultTitle.replace(/\.wav$/i, "").trim() || "Studio Mix");
      setCaption("");
      setVisibility("public");
      setError(null);
      setPublishedPost(null);
    }
  }, [open, defaultTitle, mix?.mix_id]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !submitting) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, submitting, onClose]);

  if (!open || !mix) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!mix) return;
    setError(null);
    setSubmitting(true);
    try {
      const created = await publishSharedMix({
        mix_id: mix.mix_id,
        title: title.trim(),
        caption: caption.trim(),
        visibility,
        history_id: mix.saved_history_id,
        guest_save_token: mix.guest_save_token,
      });
      setPublishedPost(created);
      onPublished(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal membagikan mix.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="share-mix-title"
      onClick={() => {
        if (!submitting) onClose();
      }}
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#06102c]/55 p-4 backdrop-blur-sm"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="soft-card w-full max-w-md rounded-[28px] p-6 shadow-2xl"
      >
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Share2 className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
            <h2
              id="share-mix-title"
              className="text-base font-bold text-[#111626] dark:text-white"
            >
              Bagikan Hasil Mix
            </h2>
          </div>
          <button
            type="button"
            disabled={submitting}
            onClick={onClose}
            aria-label="Tutup dialog bagikan"
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full text-[#59647d] transition-colors hover:bg-[#0f172a]/7 hover:text-[#111626] dark:text-blue-200/65 dark:hover:bg-white/10 dark:hover:text-white"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {publishedPost ? (
          <div className="mt-5 space-y-4">
            <div className="soft-row flex items-start gap-3 rounded-2xl p-4">
              <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-500" aria-hidden="true" />
              <div>
                <p className="text-sm font-semibold text-[#111626] dark:text-white">
                  Mix berhasil dipublikasikan
                </p>
                <p className="mt-1 text-xs text-[#4b556b] dark:text-blue-100/75">
                  &ldquo;{publishedPost.title}&rdquo; kini tersedia di{" "}
                  {publishedPost.visibility === "public"
                    ? "Feed Explore publik"
                    : "lingkaran Mutual kamu"}
                  .
                </p>
              </div>
            </div>
            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={onClose}
                className="cursor-pointer rounded-full px-4 py-2 text-xs font-semibold text-[#59647d] hover:text-[#111626] dark:text-blue-200/70 dark:hover:text-white"
              >
                Tutup
              </button>
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onGoToExplore();
                }}
                className="cursor-pointer rounded-full bg-[#1348d8] px-5 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#0f3ab3] dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
              >
                Lihat di Explore
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-4">
            {error && (
              <div
                role="alert"
                className="rounded-2xl border border-red-200 bg-red-50/90 px-3.5 py-2.5 text-xs text-red-700 dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
              >
                {error}
              </div>
            )}

            <div>
              <label htmlFor="share-title" className="meta-tracked mb-1.5 block">
                Judul Mix
              </label>
              <input
                id="share-title"
                type="text"
                required
                maxLength={100}
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Contoh: Vokal Depan Pop Malam"
                className="soft-row w-full rounded-2xl px-4 py-2.5 text-sm text-[#111626] focus:border-[#1348d8] focus:outline-none dark:text-white dark:focus:border-[#93c5fd]"
              />
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label htmlFor="share-caption" className="meta-tracked">
                  Catatan Singkat (Opsional)
                </label>
                <span className="font-mono-num text-[10px] text-[#64708a] dark:text-blue-200/55">
                  {caption.length}/280
                </span>
              </div>
              <textarea
                id="share-caption"
                rows={2}
                maxLength={280}
                value={caption}
                onChange={(e) => setCaption(e.target.value)}
                placeholder="Ceritakan pendekatan EQ, panning, atau vibe yang dicari..."
                className="soft-row w-full resize-none rounded-2xl px-4 py-2.5 text-sm text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45"
              />
            </div>

            <div>
              <span className="meta-tracked mb-1.5 block">Siapa yang Bisa Melihat</span>
              <div
                role="group"
                aria-label="Visibilitas postingan mix"
                className="relative grid grid-cols-2 rounded-full bg-[#0f172a]/7 p-1 text-xs font-semibold dark:border dark:border-white/15 dark:bg-white/8"
              >
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(50%-4px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-[#2563eb]"
                  style={{
                    transform: visibility === "mutuals" ? "translateX(100%)" : "translateX(0%)",
                  }}
                />
                <button
                  type="button"
                  onClick={() => setVisibility("public")}
                  className={`relative z-10 inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-full py-1.5 transition-colors ${
                    visibility === "public"
                      ? "text-[#111626] dark:text-white"
                      : "text-[#59647d] dark:text-blue-100/70"
                  }`}
                >
                  <Globe className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Publik</span>
                </button>
                <button
                  type="button"
                  onClick={() => setVisibility("mutuals")}
                  className={`relative z-10 inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-full py-1.5 transition-colors ${
                    visibility === "mutuals"
                      ? "text-[#111626] dark:text-white"
                      : "text-[#59647d] dark:text-blue-100/70"
                  }`}
                >
                  <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Hanya Mutual</span>
                </button>
              </div>
            </div>

            <p className="rounded-2xl bg-[#0f172a]/[0.04] px-3.5 py-2 text-[11.5px] text-[#4b556b] dark:bg-white/[0.06] dark:text-blue-100/70">
              Preview audio stereo A/B terkompresi (maks. 45 detik) bersama prompt &ldquo;{mix.prompt.slice(0, 72)}
              {mix.prompt.length > 72 ? "…" : ""}&rdquo; akan disimpan agar bisa diputar kreator lain.
            </p>

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                disabled={submitting}
                onClick={onClose}
                className="cursor-pointer rounded-full px-4 py-2 text-xs font-semibold text-[#59647d] hover:text-[#111626] dark:text-blue-200/70 dark:hover:text-white"
              >
                Batal
              </button>
              <button
                type="submit"
                disabled={submitting || !title.trim()}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#1348d8] px-5 py-2 text-xs font-semibold text-white shadow-[0_6px_16px_rgba(19,72,216,0.28)] transition-colors hover:bg-[#0f3ab3] disabled:opacity-50 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
              >
                {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Publikasikan</span>
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
