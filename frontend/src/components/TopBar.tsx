import { Moon, Sun } from "lucide-react";
import logoImg from "../assets/logo.png";

interface TopBarProps {
  isScrolled: boolean;
  theme: "light" | "dark";
  onToggleTheme: () => void;
}

export function TopBar({ isScrolled, theme, onToggleTheme }: TopBarProps) {
  const isDark = theme === "dark";

  return (
    <header
      className={`sticky top-0 z-30 w-full shrink-0 transition-all duration-300 md:static ${
        isScrolled
          ? "bg-gradient-to-b from-[#e4f2ff]/85 via-[#e4f2ff]/52 to-transparent backdrop-blur-md dark:from-[#061238]/80 dark:via-[#061238]/48 dark:to-transparent"
          : "bg-transparent"
      }`}
    >
      <div className="mx-auto flex w-full max-w-[1440px] flex-wrap items-end justify-between gap-4 px-5 pt-3.5 pb-2.5 sm:px-8 sm:pt-4 sm:pb-3.5 lg:px-10">
        {/* Editorial wordmark with royal-blue headphones W logo replacing the first W */}
        <div>
          <h1 className="flex items-baseline text-[32px] leading-none font-extrabold tracking-[-0.03em] text-[#111626] dark:text-white sm:text-[40px]">
            <img
              src={logoImg}
              alt="W"
              className="mr-[1px] inline-block h-[43px] w-auto shrink-0 select-none drop-shadow-[0_4px_10px_rgba(19,72,216,0.18)] dark:brightness-125 dark:drop-shadow-[0_0_14px_rgba(147,197,253,0.6)] sm:h-[53px]"
            />
            <span>ADIDAW</span>
          </h1>
          <p className="mt-1.5 text-[11px] font-medium tracking-[0.28em] text-[#3b4b69] uppercase dark:text-blue-100/75">
            Text-Guided Gain Staging Studio
          </p>
        </div>

        {/* Right editorial caption + icon-only Light/Dark mode toggle */}
        <div className="flex items-center gap-4">
          <div className="text-left sm:text-right">
            <p className="text-[10px] leading-[1.65] font-medium tracking-[0.2em] text-[#3b4b69] uppercase dark:text-blue-100/70">
              A Quieter Way
              <br className="hidden sm:inline" />{" "}
              To Balance Stems
            </p>
            <div className="mt-1.5 flex sm:justify-end">
              <span
                className="inline-block h-[2px] w-7 rounded-full bg-[#1348d8]/85 dark:bg-[#60a5fa]/90 dark:shadow-[0_0_10px_rgba(96,165,250,0.75)]"
                aria-hidden="true"
              />
            </div>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            aria-pressed={isDark}
            className="flex h-9 w-9 shrink-0 cursor-pointer items-center justify-center rounded-full border border-white/85 bg-white/65 text-[#111626] shadow-[0_6px_18px_rgba(32,74,150,0.12)] backdrop-blur-xl transition-all duration-200 hover:scale-105 hover:bg-white/85 active:scale-95 dark:border-white/20 dark:bg-white/10 dark:text-[#93c5fd] dark:shadow-[0_6px_20px_rgba(2,6,23,0.45)] dark:hover:bg-white/18 dark:hover:text-white"
          >
            {isDark ? (
              <Sun className="h-[17px] w-[17px]" aria-hidden="true" />
            ) : (
              <Moon className="h-[17px] w-[17px]" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
