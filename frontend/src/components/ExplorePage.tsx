import { useMemo, useState } from "react";
import { ArrowUpRight, Disc3, Search, Sparkles } from "lucide-react";
import type { DemoTrackInfo, PromptRecipe } from "../types/api";

interface ExplorePageProps {
  demoTracks: DemoTrackInfo[];
  promptRecipes: PromptRecipe[];
  onOpenTrackInStudio: (songName: string) => void;
  onApplyPromptInStudio: (prompt: string) => void;
}

const TILE_GRADIENTS = [
  "radial-gradient(circle at 28% 30%, #dbeafe 0%, #2563eb 52%, #1348d8 95%)",
  "radial-gradient(circle at 74% 25%, #e0e7ff 0%, #1d4ed8 55%, #0c2675 95%)",
  "radial-gradient(circle at 32% 72%, #bfdbfe 0%, #3b82f6 48%, #1348d8 92%)",
  "radial-gradient(circle at 68% 68%, #eff6ff 0%, #2563eb 45%, #103299 95%)",
];

function formatDuration(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, "0")}`;
}

export function ExplorePage({
  demoTracks,
  promptRecipes,
  onOpenTrackInStudio,
  onApplyPromptInStudio,
}: ExplorePageProps) {
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();

  const filteredRecipes = useMemo(
    () =>
      promptRecipes.filter(
        (r) =>
          !q ||
          r.title.toLowerCase().includes(q) ||
          r.category.toLowerCase().includes(q) ||
          r.prompt.toLowerCase().includes(q)
      ),
    [promptRecipes, q]
  );

  const filteredTracks = useMemo(
    () =>
      demoTracks.filter(
        (t) =>
          !q ||
          t.name.toLowerCase().includes(q) ||
          t.artist.toLowerCase().includes(q) ||
          t.title.toLowerCase().includes(q)
      ),
    [demoTracks, q]
  );

  return (
    <div className="space-y-6">
      {/* Search bar */}
      <div className="soft-card rounded-[24px] p-4">
        <div className="soft-row flex items-center gap-3 rounded-full px-4 py-2.5">
          <Search className="h-4 w-4 shrink-0 text-[#59647d] dark:text-blue-200/65" aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Cari lagu demo MUSDB18-HQ, artis, atau resep prompt mixing..."
            aria-label="Cari katalog demo dan resep prompt"
            className="w-full bg-transparent text-sm text-[#111626] placeholder:text-[#6b758c] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="cursor-pointer text-[11px] font-semibold tracking-[0.12em] text-[#1348d8] uppercase hover:text-[#0f3ab3] dark:text-[#93c5fd] dark:hover:text-white"
            >
              Bersihkan
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Curated Indonesian Prompt Recipes */}
        <section className="soft-card rounded-[28px] p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="eyebrow-label">Resep Prompt Mixing</h2>
            <span className="meta-tracked">{filteredRecipes.length} Gaya</span>
          </div>

          <div className="space-y-2.5">
            {filteredRecipes.map((recipe, idx) => (
              <button
                key={recipe.id}
                type="button"
                onClick={() => onApplyPromptInStudio(recipe.prompt)}
                className="soft-row group flex w-full cursor-pointer items-center justify-between gap-3 rounded-2xl p-3 text-left transition-all hover:border-[#1348d8]/40 hover:bg-white/75 dark:hover:border-[#93c5fd]/45 dark:hover:bg-white/10"
              >
                <div className="flex min-w-0 items-center gap-3.5">
                  <div
                    className="art-grain flex h-11 w-11 shrink-0 items-center justify-center rounded-xl text-white shadow-inner dark:border dark:border-white/20"
                    style={{
                      background: TILE_GRADIENTS[idx % TILE_GRADIENTS.length],
                    }}
                  >
                    <Sparkles className="h-4 w-4" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <p className="text-[13.5px] font-semibold text-[#111626] dark:text-white">
                        {recipe.title}
                      </p>
                      <span className="rounded-full bg-[#0f172a]/7 px-2 py-0.5 text-[9px] font-semibold tracking-[0.12em] text-[#434d63] uppercase dark:border dark:border-white/15 dark:bg-white/10 dark:text-blue-100/80">
                        {recipe.category}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-[11.5px] leading-snug text-[#4b556b] dark:text-blue-100/70">
                      {recipe.prompt}
                    </p>
                  </div>
                </div>
                <ArrowUpRight
                  className="h-4 w-4 shrink-0 text-[#6b758c] transition-colors group-hover:text-[#1348d8] dark:text-blue-200/55 dark:group-hover:text-white"
                  aria-hidden="true"
                />
              </button>
            ))}
          </div>
        </section>

        {/* Right: 50 MUSDB18-HQ Demo Tracks */}
        <section className="soft-card rounded-[28px] p-5 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="eyebrow-label">Katalog Demo MUSDB18-HQ</h2>
            <span className="meta-tracked">{filteredTracks.length} Lagu Test</span>
          </div>

          {filteredTracks.length === 0 ? (
            <div className="soft-row rounded-2xl p-8 text-center">
              <p className="text-sm font-semibold text-[#111626] dark:text-white">
                {demoTracks.length === 0
                  ? "Dataset Demo Lokal Tidak Terdeteksi"
                  : "Tidak Ada Lagu yang Cocok"}
              </p>
              <p className="meta-tracked mt-1">
                {demoTracks.length === 0
                  ? "Anda tetap dapat mengunggah 4 stem audio langsung di halaman Home"
                  : "Coba kata kunci artis atau judul lain"}
              </p>
            </div>
          ) : (
            <div className="studio-scroll max-h-[540px] space-y-2 overflow-y-auto pr-1.5">
              {filteredTracks.map((track, idx) => (
                <button
                  key={track.name}
                  type="button"
                  onClick={() => onOpenTrackInStudio(track.name)}
                  className="soft-row group flex w-full cursor-pointer items-center justify-between gap-3 rounded-2xl p-2.5 pr-4 text-left transition-all hover:border-[#1348d8]/40 hover:bg-white/75 dark:hover:border-[#93c5fd]/45 dark:hover:bg-white/10"
                >
                  <div className="flex min-w-0 items-center gap-3.5">
                    <div
                      className="art-grain flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-white shadow-inner dark:border dark:border-white/20"
                      style={{
                        background:
                          TILE_GRADIENTS[(idx + 1) % TILE_GRADIENTS.length],
                      }}
                    >
                      <Disc3 className="h-4 w-4" aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-[13.5px] font-semibold text-[#111626] dark:text-white">
                        {track.title}
                      </p>
                      <p className="meta-tracked mt-0.5 truncate">
                        {track.artist} · 4 Stem 44.1 kHz
                      </p>
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-3">
                    <span className="font-mono-num text-[11px] font-medium text-[#59647d] dark:text-blue-100/70">
                      {formatDuration(track.duration_sec)}
                    </span>
                    <span className="rounded-full bg-[#1348d8]/10 px-2.5 py-1 text-[10px] font-semibold tracking-[0.12em] text-[#1348d8] uppercase transition-colors group-hover:bg-[#1348d8] group-hover:text-white dark:border dark:border-white/20 dark:bg-white/10 dark:text-[#93c5fd] dark:group-hover:border-[#60a5fa] dark:group-hover:bg-[#3b82f6] dark:group-hover:text-white">
                      Buka
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
