import { Home, Library, Search, User } from "lucide-react";
import type { PageTab, UserPublic } from "../types/api";

interface StudioDockProps {
  activeTab: PageTab;
  onTabChange: (tab: PageTab) => void;
  currentUser: UserPublic | null;
}

const NAV_ITEMS: Array<{
  id: PageTab;
  label: string;
  Icon: typeof Home;
}> = [
  { id: "home", label: "Home", Icon: Home },
  { id: "explore", label: "Explore", Icon: Search },
  { id: "library", label: "Library", Icon: Library },
  { id: "profile", label: "Profile", Icon: User },
];

export function StudioDock({
  activeTab,
  onTabChange,
  currentUser,
}: StudioDockProps) {
  const activeIndex = Math.max(
    0,
    NAV_ITEMS.findIndex((item) => item.id === activeTab)
  );

  return (
    <nav
      aria-label="Navigasi utama WadiDAW Studio"
      className="fixed bottom-4 left-1/2 z-40 w-full max-w-[480px] -translate-x-1/2 px-4 md:static md:my-4 md:mr-4 md:ml-2 md:h-[calc(100vh-2rem)] md:w-[84px] md:max-w-none md:shrink-0 md:translate-x-0 md:px-0"
    >
      <div className="soft-dock h-full rounded-2xl p-1.5">
        <div className="relative grid h-full grid-cols-4 items-center md:grid-cols-1 md:grid-rows-4">
          {/* Smooth sliding cobalt indicator (horizontal on mobile) */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute top-0 bottom-0 left-0 w-1/4 rounded-xl border border-[#1348d8]/15 bg-[#1348d8]/12 transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:border-white/25 dark:bg-white/16 dark:shadow-[0_0_20px_rgba(96,165,250,0.22)] md:hidden"
            style={{ transform: `translateX(${activeIndex * 100}%)` }}
          />

          {/* Smooth sliding cobalt indicator (vertical full-height on desktop) */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute top-0 right-0 left-0 hidden h-1/4 rounded-xl border border-[#1348d8]/15 bg-[#1348d8]/12 transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:border-white/25 dark:bg-white/16 dark:shadow-[0_0_24px_rgba(96,165,250,0.25)] md:block"
            style={{ transform: `translateY(${activeIndex * 100}%)` }}
          />

          {NAV_ITEMS.map(({ id, label, Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                aria-current={active ? "page" : undefined}
                className={`group relative z-10 flex h-full w-full cursor-pointer flex-col items-center justify-center gap-1.5 rounded-xl py-2 transition-colors duration-200 active:scale-[0.97] md:py-0 ${
                  active
                    ? "text-[#1348d8] dark:text-white"
                    : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/60 dark:hover:text-white"
                }`}
              >
                <div className="relative">
                  <Icon
                    className={`h-[19px] w-[19px] transition-transform duration-200 md:h-[20px] md:w-[20px] ${
                      active
                        ? "scale-105 stroke-[2.2] dark:drop-shadow-[0_0_8px_rgba(147,197,253,0.65)]"
                        : "stroke-[1.7] group-hover:scale-105"
                    }`}
                    aria-hidden="true"
                  />
                  {id === "profile" && currentUser && (
                    <span
                      className={`absolute -top-0.5 -right-1 h-2 w-2 rounded-full ring-2 ring-white dark:ring-[#0c2058] ${
                        currentUser.role === "admin"
                          ? "bg-[#1348d8] dark:bg-[#60a5fa]"
                          : "bg-emerald-500 dark:bg-emerald-400"
                      }`}
                      aria-hidden="true"
                    />
                  )}
                </div>
                <span className="text-[9.5px] font-semibold tracking-[0.14em] uppercase">
                  {label}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </nav>
  );
}
