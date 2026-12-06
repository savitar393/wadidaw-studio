import { useEffect, useState } from "react";
import { ArrowLeftRight, Check, Loader2, Shield, UserMinus, UserPlus } from "lucide-react";
import {
  AVATAR_GRADIENTS,
  type AvatarColor,
  type CreatorProfile,
} from "../types/api";

export function getInitials(displayName: string): string {
  const parts = displayName.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "WD";
  return parts
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
}

interface CreatorAvatarProps {
  displayName: string;
  avatarUrl: string | null;
  avatarColor?: AvatarColor;
  size?: "sm" | "md" | "lg" | "xl";
  className?: string;
}

const AVATAR_SIZE_CLASSES: Record<NonNullable<CreatorAvatarProps["size"]>, string> = {
  sm: "h-9 w-9 rounded-xl text-xs",
  md: "h-11 w-11 rounded-2xl text-sm",
  lg: "h-16 w-16 rounded-[20px] text-lg",
  xl: "h-20 w-20 rounded-[24px] text-xl",
};

export function CreatorAvatar({
  displayName,
  avatarUrl,
  avatarColor = "cobalt",
  size = "md",
  className = "",
}: CreatorAvatarProps) {
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [avatarUrl]);

  const sizeClass = AVATAR_SIZE_CLASSES[size];
  const gradient = AVATAR_GRADIENTS[avatarColor] ?? AVATAR_GRADIENTS.cobalt;

  if (avatarUrl && !imgFailed) {
    return (
      <img
        src={avatarUrl}
        alt={displayName}
        onError={() => setImgFailed(true)}
        className={`shrink-0 object-cover shadow-md dark:border dark:border-white/20 ${sizeClass} ${className}`}
      />
    );
  }

  return (
    <div
      aria-hidden="true"
      className={`art-grain flex shrink-0 items-center justify-center font-bold text-white shadow-md dark:border dark:border-white/20 ${sizeClass} ${className}`}
      style={{ background: gradient }}
    >
      {getInitials(displayName)}
    </div>
  );
}

interface FollowActionButtonProps {
  creator: CreatorProfile;
  isAuthenticated: boolean;
  busy?: boolean;
  compact?: boolean;
  onToggleFollow: (creator: CreatorProfile) => void;
  onRequireAuth: () => void;
}

export function FollowActionButton({
  creator,
  isAuthenticated,
  busy = false,
  compact = false,
  onToggleFollow,
  onRequireAuth,
}: FollowActionButtonProps) {
  const [hovered, setHovered] = useState(false);

  if (creator.is_self) {
    return null;
  }

  const sizePad = compact ? "px-3 py-1.5 text-[10.5px]" : "px-4 py-2 text-[11px]";

  function handleClick(e: React.MouseEvent) {
    e.stopPropagation();
    if (!isAuthenticated) {
      onRequireAuth();
      return;
    }
    onToggleFollow(creator);
  }

  if (creator.is_mutual) {
    return (
      <button
        type="button"
        disabled={busy}
        onClick={handleClick}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        className={`inline-flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-full font-semibold tracking-[0.06em] transition-all duration-200 active:scale-[0.97] disabled:opacity-60 ${sizePad} ${
          hovered
            ? "border border-red-300/70 bg-red-50/90 text-red-600 dark:border-red-400/40 dark:bg-red-500/15 dark:text-red-300"
            : "border border-[#1348d8]/25 bg-[#1348d8]/10 text-[#1348d8] dark:border-[#93c5fd]/35 dark:bg-[#3b82f6]/20 dark:text-[#bfdbfe]"
        }`}
      >
        {busy ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
        ) : (
          <ArrowLeftRight className="h-3.5 w-3.5" aria-hidden="true" />
        )}
        <span>{hovered ? "Batal Ikuti" : "Mutual"}</span>
      </button>
    );
  }

  if (creator.is_following) {
    return (
      <button
        type="button"
        disabled={busy}
        onClick={handleClick}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        className={`inline-flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-full font-semibold tracking-[0.06em] transition-all duration-200 active:scale-[0.97] disabled:opacity-60 ${sizePad} ${
          hovered
            ? "border border-red-300/70 bg-red-50/90 text-red-600 dark:border-red-400/40 dark:bg-red-500/15 dark:text-red-300"
            : "border border-[#0f172a]/12 bg-[#0f172a]/5 text-[#333c52] dark:border-white/18 dark:bg-white/10 dark:text-blue-100"
        }`}
      >
        {busy ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
        ) : (
          <Check className="h-3.5 w-3.5" aria-hidden="true" />
        )}
        <span>{hovered ? "Batal Ikuti" : "Mengikuti"}</span>
      </button>
    );
  }

  return (
    <button
      type="button"
      disabled={busy}
      onClick={handleClick}
      className={`inline-flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-full bg-[#1348d8] font-semibold tracking-[0.06em] text-white shadow-[0_6px_16px_rgba(19,72,216,0.24)] transition-all duration-200 hover:bg-[#0f3ab3] active:scale-[0.97] disabled:opacity-60 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6] ${sizePad}`}
    >
      {busy ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
      ) : (
        <UserPlus className="h-3.5 w-3.5" aria-hidden="true" />
      )}
      <span>{creator.is_followed_by ? "Ikuti Balik" : "Ikuti"}</span>
    </button>
  );
}

interface CreatorListItemProps {
  creator: CreatorProfile;
  isAuthenticated: boolean;
  busy?: boolean;
  onOpenCreator: (username: string) => void;
  onToggleFollow: (creator: CreatorProfile) => void;
  onRequireAuth: () => void;
  onRemoveFollower?: (creator: CreatorProfile) => void;
}

export function CreatorListItem({
  creator,
  isAuthenticated,
  busy = false,
  onOpenCreator,
  onToggleFollow,
  onRequireAuth,
  onRemoveFollower,
}: CreatorListItemProps) {
  return (
    <div
      onClick={() => onOpenCreator(creator.username)}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onOpenCreator(creator.username);
        }
      }}
      className="soft-row group flex cursor-pointer items-center justify-between gap-3 rounded-2xl px-4 py-3 transition-all duration-200 hover:border-[#1348d8]/35 hover:bg-white/75 dark:hover:border-[#93c5fd]/40 dark:hover:bg-white/10"
    >
      <div className="flex min-w-0 items-center gap-3.5">
        <CreatorAvatar
          displayName={creator.display_name}
          avatarUrl={creator.avatar_url}
          avatarColor={creator.avatar_color}
          size="md"
        />
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <p className="truncate text-[13.5px] font-semibold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
              {creator.display_name}
            </p>
            {creator.is_admin && (
              <span className="inline-flex shrink-0 items-center gap-0.5 rounded-full bg-[#1348d8]/12 px-2 py-0.5 text-[9px] font-semibold tracking-[0.12em] text-[#1348d8] uppercase dark:bg-[#3b82f6]/25 dark:text-[#93c5fd]">
                <Shield className="h-2.5 w-2.5" aria-hidden="true" />
                Admin
              </span>
            )}
          </div>
          <p className="truncate text-[11.5px] text-[#59647d] dark:text-blue-200/65">
            @{creator.username}
            {creator.bio ? ` · ${creator.bio}` : ""}
          </p>
          {creator.style_tags.length > 0 && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {creator.style_tags.map((tag) => (
                <span
                  key={tag}
                  className="rounded-full bg-[#0f172a]/6 px-2 py-0.5 text-[10px] font-medium text-[#434d63] dark:bg-white/10 dark:text-blue-100/80"
                >
                  {tag}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        <FollowActionButton
          creator={creator}
          isAuthenticated={isAuthenticated}
          busy={busy}
          compact
          onToggleFollow={onToggleFollow}
          onRequireAuth={onRequireAuth}
        />
        {onRemoveFollower && !creator.is_self && (
          <button
            type="button"
            disabled={busy}
            onClick={(e) => {
              e.stopPropagation();
              onRemoveFollower(creator);
            }}
            aria-label={`Hapus @${creator.username} dari pengikut`}
            className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-full text-[#6b758c] transition-colors hover:bg-red-50 hover:text-red-600 disabled:opacity-50 dark:text-blue-200/55 dark:hover:bg-red-500/15 dark:hover:text-red-300"
          >
            <UserMinus className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  );
}
