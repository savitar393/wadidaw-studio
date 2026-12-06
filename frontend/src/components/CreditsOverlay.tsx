import { useEffect, useState } from "react";
import { Info, X } from "lucide-react";
import logoImg from "../assets/logo.png";

interface CreatorCredit {
  username: string;
  name: string;
  avatarUrl: string;
  profileUrl: string;
  side: "left" | "right";
}

const DEFAULT_CREATORS: readonly CreatorCredit[] = [
  {
    username: "ilydien",
    name: "Dien Akmalin",
    avatarUrl: "https://avatars.githubusercontent.com/u/242756203?v=4",
    profileUrl: "https://github.com/ilydien",
    side: "left",
  },
  {
    username: "fatihdzaki01",
    name: "fatihnabani",
    avatarUrl: "https://avatars.githubusercontent.com/u/186249004?v=4",
    profileUrl: "https://github.com/fatihdzaki01",
    side: "right",
  },
  {
    username: "stringptr",
    name: "Satria Manggala",
    avatarUrl: "https://avatars.githubusercontent.com/u/87899659?v=4",
    profileUrl: "https://github.com/stringptr",
    side: "left",
  },
  {
    username: "savitar393",
    name: "rafah",
    avatarUrl: "https://avatars.githubusercontent.com/u/247904062?v=4",
    profileUrl: "https://github.com/savitar393",
    side: "right",
  },
];

function InlineWadidawMark({ size = "md" }: { size?: "md" | "sm" }) {
  const imgClass =
    size === "sm"
      ? "mr-[1px] inline-block h-[16px] w-auto align-[-2px] brightness-125 select-none drop-shadow-[0_0_8px_rgba(147,197,253,0.55)]"
      : "mr-[1px] inline-block h-[22px] w-auto align-[-3px] brightness-125 select-none drop-shadow-[0_0_10px_rgba(147,197,253,0.6)]";
  return (
    <span className="inline-flex items-baseline whitespace-nowrap">
      <img src={logoImg} alt="W" className={imgClass} />
      <span>ADIDAW</span>
    </span>
  );
}

export function CreditsButtonAndOverlay() {
  const [open, setOpen] = useState(false);
  const [creators, setCreators] = useState<CreatorCredit[]>([...DEFAULT_CREATORS]);
  const [fetchedGithub, setFetchedGithub] = useState(false);

  // Close with Escape
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  // Refresh real GitHub display names & profile avatars once when opened
  useEffect(() => {
    if (!open || fetchedGithub) return;
    let cancelled = false;
    setFetchedGithub(true);
    Promise.all(
      DEFAULT_CREATORS.map(async (item) => {
        try {
          const res = await fetch(`https://api.github.com/users/${item.username}`);
          if (!res.ok) return item;
          const data = (await res.json()) as {
            name?: string | null;
            avatar_url?: string;
            html_url?: string;
          };
          return {
            ...item,
            name: data.name?.trim() || item.name,
            avatarUrl: data.avatar_url || item.avatarUrl,
            profileUrl: data.html_url || item.profileUrl,
          };
        } catch {
          return item;
        }
      })
    ).then((resolved) => {
      if (!cancelled) setCreators(resolved);
    });
    return () => {
      cancelled = true;
    };
  }, [open, fetchedGithub]);

  return (
    <>
      {/* Frameless circled-i button at bottom-left (rendered only on Home) */}
      <button
        type="button"
        onClick={() => setOpen(true)}
        aria-label="Credits WadiDAW Studio"
        className="fixed bottom-20 left-3.5 z-30 inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-transparent text-[#1e3a8a]/70 transition-all duration-200 hover:scale-110 hover:text-[#1348d8] active:scale-95 focus-visible:ring-2 focus-visible:ring-[#1348d8]/50 focus-visible:outline-none dark:text-blue-200/75 dark:hover:text-white md:bottom-4 md:left-4"
      >
        <Info className="h-[22px] w-[22px] stroke-[2]" aria-hidden="true" />
      </button>

      {/* Fullscreen Credits Overlay */}
      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Credits WadiDAW Studio"
          onClick={() => setOpen(false)}
          className="font-credits animate-credits-backdrop fixed inset-0 z-50 flex items-center justify-center overflow-y-auto px-6 py-10 text-white backdrop-blur-[4px]"
          style={{ backgroundColor: "rgba(0, 0, 0, 0.7)" }}
        >
          {/* Subtle top-right close button */}
          <button
            type="button"
            onClick={() => setOpen(false)}
            aria-label="Tutup Credits"
            className="fixed top-5 right-5 inline-flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-transparent text-white/70 transition-all duration-200 hover:scale-110 hover:text-white active:scale-95 focus-visible:ring-2 focus-visible:ring-white/50 focus-visible:outline-none"
          >
            <X className="h-6 w-6" aria-hidden="true" />
          </button>

          <div
            onClick={(e) => e.stopPropagation()}
            className="mx-auto flex w-full max-w-[560px] flex-col items-center text-center"
          >
            {/* Row 1: Centered [logo W] Title */}
            <div className="animate-credits-fade-up mb-5">
              <img
                src={logoImg}
                alt="WadiDAW"
                className="mx-auto h-16 w-auto brightness-125 select-none drop-shadow-[0_0_20px_rgba(96,165,250,0.65)] sm:h-[72px]"
              />
            </div>

            {/* Row 2: Welcome bold + 1 concise ML-focused overview paragraph */}
            <p
              className="animate-credits-fade-up text-[15.5px] leading-[1.7] font-semibold text-white/90 sm:text-[16.5px]"
              style={{ animationDelay: "60ms" }}
            >
              <strong className="font-bold text-white">
                Welcome to our Machine Learning project{" "}
                <InlineWadidawMark size="md" /> Studio!
              </strong>{" "}
              Ini adalah platform studio mixing musik berbasis pembelajaran mesin
              multimodal yang memadukan arsitektur deep learning audio dan teks
              (AST, IndoBERT, Spectral &amp; Stereo CNN, serta HTDemucs) untuk
              memisahkan stem lagu dan menerjemahkan instruksi bahasa alami
              menjadi pengaturan gain staging, 3-band EQ, dan stereo panning
              secara otomatis.
            </p>

            {/* Row 3: Created by: */}
            <h2
              className="animate-credits-fade-up mt-7 mb-4 text-[17px] font-bold tracking-[0.02em] text-white"
              style={{ animationDelay: "120ms" }}
            >
              Created by:
            </h2>

            {/* Rows 4, 5, 6, 7: Alternating GitHub profiles with directional slide-in */}
            <div className="w-full max-w-[420px] space-y-3.5">
              {creators.map((creator, idx) => {
                const isLeft = creator.side === "left";
                return (
                  <a
                    key={creator.username}
                    href={creator.profileUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className={`group flex w-full items-center gap-3.5 transition-transform duration-200 hover:scale-[1.02] ${
                      isLeft
                        ? "animate-credits-from-left justify-start text-left"
                        : "animate-credits-from-right flex-row-reverse justify-start text-right"
                    }`}
                    style={{ animationDelay: `${180 + idx * 95}ms` }}
                  >
                    <img
                      src={creator.avatarUrl}
                      alt={creator.name}
                      className="h-11 w-11 shrink-0 rounded-full border-2 border-white/25 object-cover shadow-[0_4px_16px_rgba(0,0,0,0.45)] transition-colors duration-200 group-hover:border-[#93c5fd]"
                    />
                    <span className="text-[15.5px] font-semibold text-white/95 transition-colors duration-200 group-hover:text-[#93c5fd] sm:text-[16.5px]">
                      @{creator.username}{" "}
                      <span className="text-white/75 group-hover:text-[#bfdbfe]">
                        ({creator.name})
                      </span>
                    </span>
                  </a>
                );
              })}
            </div>

            {/* Last Row: Small italic development stage disclaimer */}
            <p
              className="animate-credits-fade-up mt-8 text-[12.5px] font-semibold italic text-white/70"
              style={{ animationDelay: "560ms" }}
            >
              <InlineWadidawMark size="sm" /> Studio is still in development stage.
            </p>
          </div>
        </div>
      )}
    </>
  );
}
