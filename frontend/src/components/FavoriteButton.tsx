import { Heart } from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties } from "react";

interface FavoriteButtonProps {
  favorite: boolean;
  disabled?: boolean;
  onToggle: () => void;
  size?: "sm" | "md";
}

const SPARK_ANGLES = [0, 60, 120, 180, 240, 300];

export function FavoriteButton({
  favorite,
  disabled,
  onToggle,
  size = "md",
}: FavoriteButtonProps) {
  const wasFavorite = useRef(favorite);
  const [burstKey, setBurstKey] = useState(0);
  const label = favorite ? "Hapus dari Favorites" : "Tambahkan ke Favorites";

  useEffect(() => {
    if (favorite && !wasFavorite.current) {
      setBurstKey((prev) => prev + 1);
    }
    wasFavorite.current = favorite;
  }, [favorite]);

  const iconClass = size === "sm" ? "h-4 w-4" : "h-[18px] w-[18px]";
  const hitClass = size === "sm" ? "h-7 w-7" : "h-8 w-8";

  return (
    <button
      type="button"
      onClick={onToggle}
      disabled={disabled}
      aria-label={label}
      aria-pressed={favorite}
      className={`group relative inline-flex ${hitClass} shrink-0 cursor-pointer items-center justify-center rounded-lg bg-transparent transition-all duration-200 hover:scale-115 active:scale-90 focus-visible:ring-2 focus-visible:ring-pink-400/70 focus-visible:outline-none disabled:cursor-wait disabled:opacity-50 ${
        favorite
          ? "text-pink-500 drop-shadow-[0_2px_8px_rgba(236,72,153,0.32)] hover:text-pink-600 dark:text-pink-400 dark:drop-shadow-[0_0_10px_rgba(244,114,182,0.5)] dark:hover:text-pink-300"
          : "text-[#64708a] hover:text-pink-500 hover:drop-shadow-[0_2px_8px_rgba(236,72,153,0.24)] dark:text-blue-200/60 dark:hover:text-pink-400"
      }`}
    >
      {burstKey > 0 && favorite && (
        <span key={burstKey} aria-hidden="true" className="pointer-events-none absolute inset-0">
          {SPARK_ANGLES.map((deg) => (
            <span
              key={deg}
              className="reaction-spark bg-pink-500 dark:bg-pink-400"
              style={{ "--spark-angle": `${deg}deg` } as CSSProperties}
            />
          ))}
        </span>
      )}
      <Heart
        key={favorite ? `fav-on-${burstKey}` : "fav-off"}
        className={`${iconClass} origin-center transition-transform duration-200 ${
          favorite
            ? `fill-current ${burstKey > 0 ? "animate-heart-pop" : ""}`
            : "group-hover:scale-105"
        }`}
        aria-hidden="true"
      />
    </button>
  );
}
