import { ThumbsDown, ThumbsUp } from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import type { FeedbackRating } from "../types/api";

interface FeedbackButtonsProps {
  rating: -1 | 1 | null;
  disabled?: boolean;
  onRate: (next: FeedbackRating) => void;
  contextLabel?: string;
  size?: "sm" | "md";
}

const LIKE_SPARK_ANGLES = [-42, -14, 14, 42, 70];

export function FeedbackButtons({
  rating,
  disabled = false,
  onRate,
  contextLabel = "hasil audio",
  size = "md",
}: FeedbackButtonsProps) {
  const prevRatingRef = useRef<-1 | 1 | null>(rating);
  const [likeBurstKey, setLikeBurstKey] = useState(0);
  const [dislikeBurstKey, setDislikeBurstKey] = useState(0);

  useEffect(() => {
    if (rating === 1 && prevRatingRef.current !== 1) {
      setLikeBurstKey((k) => k + 1);
    } else if (rating === -1 && prevRatingRef.current !== -1) {
      setDislikeBurstKey((k) => k + 1);
    }
    prevRatingRef.current = rating;
  }, [rating]);

  const liked = rating === 1;
  const disliked = rating === -1;
  const hitClass = size === "sm" ? "h-7 w-7" : "h-8 w-8";
  const iconClass = size === "sm" ? "h-3.5 w-3.5" : "h-[17px] w-[17px]";

  return (
    <div
      role="group"
      aria-label={`Penilaian ${contextLabel}`}
      className="inline-flex items-center gap-0.5"
    >
      <button
        type="button"
        disabled={disabled}
        aria-pressed={liked}
        aria-label={liked ? `Batalkan suka ${contextLabel}` : `Suka ${contextLabel}`}
        onClick={() => onRate(liked ? 0 : 1)}
        className={`group relative inline-flex ${hitClass} shrink-0 cursor-pointer items-center justify-center rounded-lg bg-transparent transition-all duration-200 hover:scale-115 active:scale-90 focus-visible:ring-2 focus-visible:ring-blue-500/60 focus-visible:outline-none disabled:cursor-wait disabled:opacity-50 ${
          liked
            ? "text-blue-600 drop-shadow-[0_2px_8px_rgba(37,99,235,0.34)] hover:text-blue-700 dark:text-blue-400 dark:drop-shadow-[0_0_10px_rgba(96,165,250,0.52)] dark:hover:text-blue-300"
            : "text-[#64708a] hover:text-blue-600 hover:drop-shadow-[0_2px_8px_rgba(37,99,235,0.22)] dark:text-blue-200/60 dark:hover:text-blue-400"
        }`}
      >
        {likeBurstKey > 0 && liked && (
          <span key={likeBurstKey} aria-hidden="true" className="pointer-events-none absolute inset-0">
            {LIKE_SPARK_ANGLES.map((deg) => (
              <span
                key={deg}
                className="reaction-spark bg-blue-500 dark:bg-blue-400"
                style={{ "--spark-angle": `${deg}deg` } as CSSProperties}
              />
            ))}
          </span>
        )}
        <ThumbsUp
          key={liked ? `like-on-${likeBurstKey}` : "like-off"}
          className={`${iconClass} origin-center transition-transform duration-200 ${
            liked
              ? `fill-current ${likeBurstKey > 0 ? "animate-like-pop" : ""}`
              : "group-hover:-rotate-8"
          }`}
          aria-hidden="true"
        />
      </button>

      <button
        type="button"
        disabled={disabled}
        aria-pressed={disliked}
        aria-label={disliked ? `Batalkan kurang sesuai ${contextLabel}` : `Kurang sesuai ${contextLabel}`}
        onClick={() => onRate(disliked ? 0 : -1)}
        className={`group relative inline-flex ${hitClass} shrink-0 cursor-pointer items-center justify-center rounded-lg bg-transparent transition-all duration-200 hover:scale-115 active:scale-90 focus-visible:ring-2 focus-visible:ring-slate-400/60 focus-visible:outline-none disabled:cursor-wait disabled:opacity-50 ${
          disliked
            ? "text-orange-600 drop-shadow-[0_2px_6px_rgba(234,88,12,0.28)] hover:text-orange-700 dark:text-orange-400 dark:drop-shadow-[0_0_8px_rgba(251,146,60,0.45)] dark:hover:text-orange-300"
            : "text-[#64708a] hover:text-orange-600 dark:text-blue-200/60 dark:hover:text-orange-400"
        }`}
      >
        <ThumbsDown
          key={disliked ? `dislike-on-${dislikeBurstKey}` : "dislike-off"}
          className={`${iconClass} origin-center transition-transform duration-200 ${
            disliked
              ? `fill-current ${dislikeBurstKey > 0 ? "animate-dislike-pop" : ""}`
              : "group-hover:rotate-8"
          }`}
          aria-hidden="true"
        />
      </button>
    </div>
  );
}
