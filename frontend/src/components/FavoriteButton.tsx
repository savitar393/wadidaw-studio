import { Heart } from "lucide-react";
import { useEffect, useRef } from "react";

interface FavoriteButtonProps {
  favorite: boolean;
  disabled?: boolean;
  onToggle: () => void;
}

export function FavoriteButton({ favorite, disabled, onToggle }: FavoriteButtonProps) {
  const iconRef = useRef<SVGSVGElement | null>(null);
  const wasFavorite = useRef(favorite);
  const label = favorite ? "Hapus dari Favorites" : "Tambahkan ke Favorites";

  useEffect(() => {
    if (favorite && !wasFavorite.current && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      iconRef.current?.animate(
        [{ transform: "scale(1)" }, { transform: "scale(1.4)", offset: .42 }, { transform: "scale(1)" }],
        { duration: 360, easing: "ease-out" }
      );
    }
    wasFavorite.current = favorite;
  }, [favorite]);

  return (
    <button
      type="button"
      onClick={onToggle}
      disabled={disabled}
      aria-label={label}
      aria-pressed={favorite}
      title={label}
      className={`flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-full transition-colors duration-200 focus-visible:ring-2 focus-visible:ring-pink-400/70 focus-visible:outline-none disabled:cursor-wait disabled:opacity-60 ${
        favorite
          ? "bg-pink-100 text-pink-600 hover:bg-pink-200 dark:bg-pink-400/15 dark:text-pink-400 dark:hover:bg-pink-400/25"
          : "text-[#59647d] hover:bg-pink-50 hover:text-pink-600 dark:text-blue-200/70 dark:hover:bg-pink-400/15 dark:hover:text-pink-300"
      }`}
    >
      <Heart ref={iconRef} className={`h-[17px] w-[17px] origin-center ${favorite ? "fill-current" : ""}`} aria-hidden="true" />
    </button>
  );
}
