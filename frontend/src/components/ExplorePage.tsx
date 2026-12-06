import { useCallback, useEffect, useState } from "react";
import {
  ArrowLeft,
  Bookmark,
  Calendar,
  Check,
  Compass,
  Disc3,
  Heart,
  Link2,
  Loader2,
  Search,
  Shield,
  Users,
} from "lucide-react";
import {
  fetchCreatorConnections,
  fetchCreatorPosts,
  fetchCreatorProfile,
  fetchCreators,
  fetchExploreFeed,
  followCreator,
  setSharedMixLike,
  setSharedMixSave,
  unfollowCreator,
} from "../lib/api";
import type {
  ConnectionKind,
  CreatorProfile,
  CreatorScope,
  FeedTab,
  SharedMixPost,
  UserPublic,
} from "../types/api";
import { SharedMixCard } from "./SharedMixCard";
import { CreatorAvatar, CreatorListItem, FollowActionButton } from "./SocialAtoms";

interface ExplorePageProps {
  currentUser: UserPublic | null;
  selectedUsername: string | null;
  onOpenCreator: (username: string) => void;
  onCloseCreator: () => void;
  onTryPostInStudio: (post: SharedMixPost) => void;
  onRequireAuth: () => void;
  onSocialChange: () => void;
}

type ExploreMainTab = "feed" | "following" | "saved" | "creators";
type PublicProfileTab = "posts" | "connections" | "liked";

const CREATOR_SCOPES: readonly { id: CreatorScope; label: string }[] = [
  { id: "all", label: "Semua" },
  { id: "mutuals", label: "Mutual" },
  { id: "following", label: "Mengikuti" },
  { id: "followers", label: "Pengikut" },
] as const;

const CONNECTION_TABS: readonly { id: ConnectionKind; label: string }[] = [
  { id: "mutuals", label: "Mutual" },
  { id: "followers", label: "Pengikut" },
  { id: "following", label: "Mengikuti" },
] as const;

const PUBLIC_PROFILE_TABS: readonly {
  id: PublicProfileTab;
  label: string;
  Icon: typeof Disc3;
}[] = [
  { id: "posts", label: "Mix Dibagikan", Icon: Disc3 },
  { id: "connections", label: "Koneksi", Icon: Users },
  { id: "liked", label: "Disukai", Icon: Heart },
] as const;

function formatJoinedMonth(tsSec: number): string {
  try {
    return new Intl.DateTimeFormat("id-ID", {
      month: "long",
      year: "numeric",
    }).format(new Date(tsSec * 1000));
  } catch {
    return "";
  }
}

export function ExplorePage({
  currentUser,
  selectedUsername,
  onOpenCreator,
  onCloseCreator,
  onTryPostInStudio,
  onRequireAuth,
  onSocialChange,
}: ExplorePageProps) {
  const [mainTab, setMainTab] = useState<ExploreMainTab>("feed");
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");

  // Social feed state
  const [feedPosts, setFeedPosts] = useState<SharedMixPost[]>([]);
  const [feedLoading, setFeedLoading] = useState(false);

  // Creators directory state
  const [creatorScope, setCreatorScope] = useState<CreatorScope>("all");
  const [creators, setCreators] = useState<CreatorProfile[]>([]);
  const [creatorsLoading, setCreatorsLoading] = useState(false);

  const [listError, setListError] = useState<string | null>(null);
  const [busyUsername, setBusyUsername] = useState<string | null>(null);

  // Public profile state
  const [profile, setProfile] = useState<CreatorProfile | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [publicTab, setPublicTab] = useState<PublicProfileTab>("posts");
  const [profilePosts, setProfilePosts] = useState<SharedMixPost[]>([]);
  const [profilePostsLoading, setProfilePostsLoading] = useState(false);
  const [connTab, setConnTab] = useState<ConnectionKind>("mutuals");
  const [connections, setConnections] = useState<CreatorProfile[]>([]);
  const [connLoading, setConnLoading] = useState(false);
  const [copiedLink, setCopiedLink] = useState(false);

  const isAuthenticated = Boolean(currentUser);

  // Reset auth-only tabs if logged out
  useEffect(() => {
    if (!currentUser) {
      if (mainTab === "following" || mainTab === "saved") setMainTab("feed");
      if (creatorScope !== "all") setCreatorScope("all");
    }
  }, [currentUser, mainTab, creatorScope]);

  // Debounce search query
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQuery(query.trim());
    }, 180);
    return () => window.clearTimeout(timer);
  }, [query]);

  // Load social feed when on feed/following/saved tab
  useEffect(() => {
    if (selectedUsername || mainTab === "creators") return;
    let cancelled = false;
    const feedKey: FeedTab =
      mainTab === "following"
        ? "following"
        : mainTab === "saved"
          ? "saved"
          : "for_you";
    async function loadFeed() {
      setFeedLoading(true);
      setListError(null);
      try {
        const rows = await fetchExploreFeed({
          tab: feedKey,
          q: debouncedQuery,
        });
        if (!cancelled) setFeedPosts(rows);
      } catch (err) {
        if (!cancelled) {
          setListError(
            err instanceof Error ? err.message : "Gagal memuat feed Explore."
          );
        }
      } finally {
        if (!cancelled) setFeedLoading(false);
      }
    }
    void loadFeed();
    return () => {
      cancelled = true;
    };
  }, [selectedUsername, mainTab, debouncedQuery, currentUser?.id]);

  // Load creator directory when on creators tab
  useEffect(() => {
    if (selectedUsername || mainTab !== "creators") return;
    let cancelled = false;
    async function loadCreators() {
      setCreatorsLoading(true);
      setListError(null);
      try {
        const rows = await fetchCreators({
          q: debouncedQuery,
          scope: currentUser ? creatorScope : "all",
        });
        if (!cancelled) setCreators(rows);
      } catch (err) {
        if (!cancelled) {
          setListError(
            err instanceof Error ? err.message : "Gagal memuat daftar kreator."
          );
        }
      } finally {
        if (!cancelled) setCreatorsLoading(false);
      }
    }
    void loadCreators();
    return () => {
      cancelled = true;
    };
  }, [selectedUsername, mainTab, debouncedQuery, creatorScope, currentUser?.id]);

  // Load public creator profile
  useEffect(() => {
    if (!selectedUsername) {
      setProfile(null);
      setProfileError(null);
      setConnections([]);
      setProfilePosts([]);
      return;
    }
    let cancelled = false;
    setPublicTab("posts");
    setConnTab("mutuals");
    async function loadProfile() {
      setProfileLoading(true);
      setProfileError(null);
      try {
        const data = await fetchCreatorProfile(selectedUsername!);
        if (!cancelled) setProfile(data);
      } catch (err) {
        if (!cancelled) {
          setProfile(null);
          setProfileError(
            err instanceof Error ? err.message : "Profil kreator tidak ditemukan."
          );
        }
      } finally {
        if (!cancelled) setProfileLoading(false);
      }
    }
    void loadProfile();
    return () => {
      cancelled = true;
    };
  }, [selectedUsername, currentUser?.id]);

  // Load public creator's published or liked mixes
  useEffect(() => {
    if (!selectedUsername || !profile || publicTab === "connections") return;
    let cancelled = false;
    const kind = publicTab === "liked" ? "liked" : "published";
    async function loadPosts() {
      setProfilePostsLoading(true);
      try {
        const rows = await fetchCreatorPosts(selectedUsername!, kind);
        if (!cancelled) setProfilePosts(rows);
      } catch {
        if (!cancelled) setProfilePosts([]);
      } finally {
        if (!cancelled) setProfilePostsLoading(false);
      }
    }
    void loadPosts();
    return () => {
      cancelled = true;
    };
  }, [selectedUsername, profile?.username, publicTab, currentUser?.id]);

  // Load public creator's connections
  useEffect(() => {
    if (!selectedUsername || !profile || publicTab !== "connections") return;
    let cancelled = false;
    async function loadConns() {
      setConnLoading(true);
      try {
        const rows = await fetchCreatorConnections(selectedUsername!, connTab);
        if (!cancelled) setConnections(rows);
      } catch {
        if (!cancelled) setConnections([]);
      } finally {
        if (!cancelled) setConnLoading(false);
      }
    }
    void loadConns();
    return () => {
      cancelled = true;
    };
  }, [selectedUsername, profile?.username, publicTab, connTab, currentUser?.id]);

  const syncPostInLists = useCallback((updated: SharedMixPost) => {
    setFeedPosts((prev) => {
      const next = prev.map((p) => (p.id === updated.id ? updated : p));
      if (mainTab === "saved" && !updated.is_saved) {
        return next.filter((p) => p.id !== updated.id);
      }
      return next;
    });
    setProfilePosts((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
  }, [mainTab]);

  const handleToggleLike = useCallback(
    async (post: SharedMixPost) => {
      if (!currentUser) {
        onRequireAuth();
        return;
      }
      try {
        const updated = await setSharedMixLike(post.id, !post.is_liked);
        syncPostInLists(updated);
      } catch (err) {
        setListError(err instanceof Error ? err.message : "Gagal memperbarui suka.");
      }
    },
    [currentUser, onRequireAuth, syncPostInLists]
  );

  const handleToggleSave = useCallback(
    async (post: SharedMixPost) => {
      if (!currentUser) {
        onRequireAuth();
        return;
      }
      try {
        const updated = await setSharedMixSave(post.id, !post.is_saved);
        syncPostInLists(updated);
      } catch (err) {
        setListError(err instanceof Error ? err.message : "Gagal menyimpan mix.");
      }
    },
    [currentUser, onRequireAuth, syncPostInLists]
  );

  const handleToggleFollow = useCallback(
    async (target: CreatorProfile) => {
      if (!currentUser) {
        onRequireAuth();
        return;
      }
      setBusyUsername(target.username);
      try {
        const updated = target.is_following
          ? await unfollowCreator(target.username)
          : await followCreator(target.username);

        setCreators((prev) => {
          const next = prev.map((c) =>
            c.username === updated.username ? updated : c
          );
          if (creatorScope === "following" && !updated.is_following) {
            return next.filter((c) => c.username !== updated.username);
          }
          if (creatorScope === "mutuals" && !updated.is_mutual) {
            return next.filter((c) => c.username !== updated.username);
          }
          return next;
        });

        setFeedPosts((prev) =>
          prev.map((p) =>
            p.author.username === updated.username
              ? {
                  ...p,
                  author: {
                    ...p.author,
                    is_following: updated.is_following,
                    is_followed_by: updated.is_followed_by,
                    is_mutual: updated.is_mutual,
                  },
                }
              : p
          )
        );

        if (profile && profile.username === updated.username) {
          setProfile(updated);
          if (publicTab === "connections") {
            try {
              const refreshed = await fetchCreatorConnections(updated.username, connTab);
              setConnections(refreshed);
            } catch {
              // ignore
            }
          } else {
            // Re-fetch creator's posts because mutual status may unlock/lock mutuals-only mixes!
            try {
              const refreshedPosts = await fetchCreatorPosts(
                updated.username,
                publicTab === "liked" ? "liked" : "published"
              );
              setProfilePosts(refreshedPosts);
            } catch {
              // ignore
            }
          }
        } else {
          setConnections((prev) =>
            prev.map((c) => (c.username === updated.username ? updated : c))
          );
        }
        onSocialChange();
      } catch (err) {
        setListError(
          err instanceof Error ? err.message : "Gagal memperbarui status ikuti."
        );
      } finally {
        setBusyUsername(null);
      }
    },
    [currentUser, onRequireAuth, onSocialChange, profile, publicTab, connTab, creatorScope]
  );

  function handleCopyProfileLink(username: string) {
    const url = `${window.location.origin}${window.location.pathname}#/@${username}`;
    if (navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(url).catch(() => {});
    }
    setCopiedLink(true);
    window.setTimeout(() => setCopiedLink(false), 1800);
  }

  // --- PUBLIC CREATOR PROFILE VIEW (#/@username) ---
  if (selectedUsername) {
    const activePubIdx = Math.max(
      0,
      PUBLIC_PROFILE_TABS.findIndex((t) => t.id === publicTab)
    );
    const activeConnIdx = Math.max(
      0,
      CONNECTION_TABS.findIndex((t) => t.id === connTab)
    );

    return (
      <div className="space-y-6">
        <div className="flex items-center justify-between gap-3">
          <button
            type="button"
            onClick={onCloseCreator}
            className="soft-card inline-flex cursor-pointer items-center gap-2 rounded-full px-4 py-2 text-xs font-semibold text-[#111626] transition-all hover:border-[#1348d8]/35 hover:text-[#1348d8] dark:text-white dark:hover:border-[#93c5fd]/40 dark:hover:text-[#93c5fd]"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            <span>Kembali ke Explore</span>
          </button>

          {profile && (
            <button
              type="button"
              onClick={() => handleCopyProfileLink(profile.username)}
              className="soft-card inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-2 text-[11px] font-semibold text-[#4b556b] transition-colors hover:text-[#1348d8] dark:text-blue-100/80 dark:hover:text-white"
            >
              {copiedLink ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                  <span>Tautan Tersalin</span>
                </>
              ) : (
                <>
                  <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Salin Tautan</span>
                </>
              )}
            </button>
          )}
        </div>

        {profileLoading ? (
          <div className="soft-card flex items-center justify-center rounded-[28px] py-16 text-xs text-[#4b556b] dark:text-blue-100/75">
            <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
            Memuat profil kreator...
          </div>
        ) : profileError || !profile ? (
          <div className="soft-card rounded-[28px] p-10 text-center">
            <p className="text-sm font-semibold text-[#111626] dark:text-white">
              {profileError || "Profil tidak ditemukan."}
            </p>
            <p className="meta-tracked mt-1">
              Pastikan @username benar atau kembali ke halaman Explore.
            </p>
          </div>
        ) : (
          <>
            <section className="soft-card rounded-[28px] p-6">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div className="flex min-w-0 items-start gap-4">
                  <CreatorAvatar
                    displayName={profile.display_name}
                    avatarUrl={profile.avatar_url}
                    avatarColor={profile.avatar_color}
                    size="xl"
                  />
                  <div className="min-w-0 pt-0.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-xl font-bold text-[#111626] dark:text-white">
                        {profile.display_name}
                      </h2>
                      {profile.is_admin && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-[#1348d8] px-2.5 py-0.5 text-[10px] font-semibold tracking-[0.14em] text-white uppercase dark:bg-[#3b82f6]">
                          <Shield className="h-3 w-3" aria-hidden="true" />
                          Admin
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-sm font-medium text-[#4b556b] dark:text-blue-200/75">
                      @{profile.username}
                    </p>
                    {profile.bio && (
                      <p className="mt-2.5 max-w-xl text-[13px] leading-relaxed text-[#252d42] dark:text-blue-50/90">
                        {profile.bio}
                      </p>
                    )}
                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      {profile.style_tags.map((tag) => (
                        <span
                          key={tag}
                          className="rounded-full bg-[#1348d8]/9 px-2.5 py-0.5 text-[11px] font-medium text-[#1348d8] dark:bg-white/12 dark:text-[#bfdbfe]"
                        >
                          {tag}
                        </span>
                      ))}
                      <span className="inline-flex items-center gap-1 text-[11px] text-[#64708a] dark:text-blue-200/55">
                        <Calendar className="h-3 w-3" aria-hidden="true" />
                        Bergabung {formatJoinedMonth(profile.created_at)}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  {profile.is_self ? (
                    <span className="rounded-full bg-[#0f172a]/7 px-3.5 py-1.5 text-[11px] font-semibold text-[#4b556b] dark:bg-white/10 dark:text-blue-100/80">
                      Profil Anda
                    </span>
                  ) : (
                    <FollowActionButton
                      creator={profile}
                      isAuthenticated={isAuthenticated}
                      busy={busyUsername === profile.username}
                      onToggleFollow={(c) => void handleToggleFollow(c)}
                      onRequireAuth={onRequireAuth}
                    />
                  )}
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-6 border-t border-[#0f172a]/8 pt-4 dark:border-white/10">
                <button
                  type="button"
                  onClick={() => setPublicTab("posts")}
                  className="group flex cursor-pointer items-baseline gap-1.5 text-left"
                >
                  <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
                    {profile.shared_mix_count}
                  </span>
                  <span className="text-xs text-[#59647d] dark:text-blue-200/65">
                    Mix Dibagikan
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPublicTab("connections");
                    setConnTab("mutuals");
                  }}
                  className="group flex cursor-pointer items-baseline gap-1.5 text-left"
                >
                  <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
                    {profile.mutuals_count}
                  </span>
                  <span className="text-xs text-[#59647d] dark:text-blue-200/65">
                    Mutual
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPublicTab("connections");
                    setConnTab("followers");
                  }}
                  className="group flex cursor-pointer items-baseline gap-1.5 text-left"
                >
                  <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
                    {profile.followers_count}
                  </span>
                  <span className="text-xs text-[#59647d] dark:text-blue-200/65">
                    Pengikut
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPublicTab("connections");
                    setConnTab("following");
                  }}
                  className="group flex cursor-pointer items-baseline gap-1.5 text-left"
                >
                  <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
                    {profile.following_count}
                  </span>
                  <span className="text-xs text-[#59647d] dark:text-blue-200/65">
                    Mengikuti
                  </span>
                </button>
              </div>
            </section>

            {/* Public Profile Sliding Tabs */}
            <div className="flex items-center">
              <div
                role="tablist"
                aria-label="Tab profil publik"
                className="soft-card relative inline-grid grid-cols-3 rounded-full p-1 text-xs font-semibold"
              >
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(33.333%-2.66px)] rounded-full bg-[#1348d8] shadow-[0_4px_14px_rgba(19,72,216,0.28)] transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-[#2563eb]"
                  style={{ transform: `translateX(${activePubIdx * 100}%)` }}
                />
                {PUBLIC_PROFILE_TABS.map(({ id, label, Icon }) => {
                  const active = publicTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setPublicTab(id)}
                      className={`relative z-10 inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-full px-4 py-2 transition-colors duration-200 ${
                        active
                          ? "text-white"
                          : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/75 dark:hover:text-white"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {publicTab === "connections" ? (
              <section className="soft-card rounded-[28px] p-6">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <Users className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                    <h3 className="eyebrow-label">Koneksi</h3>
                  </div>

                  <div
                    role="tablist"
                    aria-label="Filter koneksi kreator"
                    className="relative inline-grid grid-cols-3 rounded-full bg-[#0f172a]/7 p-0.5 text-[11px] font-semibold dark:border dark:border-white/15 dark:bg-white/8"
                  >
                    <span
                      aria-hidden="true"
                      className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(33.333%-1.33px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
                      style={{ transform: `translateX(${activeConnIdx * 100}%)` }}
                    />
                    {CONNECTION_TABS.map((t) => {
                      const count =
                        t.id === "mutuals"
                          ? profile.mutuals_count
                          : t.id === "followers"
                            ? profile.followers_count
                            : profile.following_count;
                      const active = connTab === t.id;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          role="tab"
                          aria-selected={active}
                          onClick={() => setConnTab(t.id)}
                          className={`relative z-10 inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-full px-3.5 py-1.5 transition-colors duration-200 ${
                            active
                              ? "text-[#111626] dark:text-white"
                              : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                          }`}
                        >
                          <span>{t.label}</span>
                          <span className="font-mono-num text-[10px] opacity-70">{count}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {connLoading ? (
                  <div className="flex items-center justify-center py-10 text-xs text-[#4b556b] dark:text-blue-100/75">
                    <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
                    Memuat daftar...
                  </div>
                ) : connections.length === 0 ? (
                  <div className="soft-row rounded-2xl p-8 text-center">
                    <p className="text-sm font-semibold text-[#111626] dark:text-white">
                      {connTab === "mutuals"
                        ? "Belum ada mutual"
                        : connTab === "followers"
                          ? "Belum ada pengikut"
                          : "Belum mengikuti siapa pun"}
                    </p>
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {connections.map((item) => (
                      <CreatorListItem
                        key={item.id}
                        creator={item}
                        isAuthenticated={isAuthenticated}
                        busy={busyUsername === item.username}
                        onOpenCreator={onOpenCreator}
                        onToggleFollow={(c) => void handleToggleFollow(c)}
                        onRequireAuth={onRequireAuth}
                      />
                    ))}
                  </div>
                )}
              </section>
            ) : profilePostsLoading ? (
              <div className="soft-card flex items-center justify-center rounded-[28px] py-14 text-xs text-[#4b556b] dark:text-blue-100/75">
                <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
                Memuat mix...
              </div>
            ) : profilePosts.length === 0 ? (
              <div className="soft-card rounded-[28px] p-10 text-center">
                <p className="text-sm font-semibold text-[#111626] dark:text-white">
                  {publicTab === "liked"
                    ? "Belum ada mix yang disukai"
                    : "Belum ada mix yang dibagikan"}
                </p>
                <p className="meta-tracked mt-1.5">
                  {publicTab === "posts" && !profile.is_mutual && !profile.is_self
                    ? "Mix dengan visibilitas Hanya Mutual baru muncul setelah kalian saling mengikuti."
                    : "Hasil mix yang dipublikasikan akan tampil di sini."}
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                {profilePosts.map((post) => (
                  <SharedMixCard
                    key={post.id}
                    post={post}
                    isAuthenticated={isAuthenticated}
                    onOpenAuthor={onOpenCreator}
                    onToggleLike={(p) => void handleToggleLike(p)}
                    onToggleSave={(p) => void handleToggleSave(p)}
                    onTryInStudio={onTryPostInStudio}
                    onRequireAuth={onRequireAuth}
                  />
                ))}
              </div>
            )}
          </>
        )}
      </div>
    );
  }

  // --- MAIN SOCIAL EXPLORE HUB ---
  const mainTabs: Array<{ id: ExploreMainTab; label: string; Icon: typeof Compass }> = currentUser
    ? [
        { id: "feed", label: "Feed", Icon: Compass },
        { id: "following", label: "Mengikuti", Icon: Users },
        { id: "saved", label: "Tersimpan", Icon: Bookmark },
        { id: "creators", label: "Kreator", Icon: Search },
      ]
    : [
        { id: "feed", label: "Feed", Icon: Compass },
        { id: "creators", label: "Kreator", Icon: Users },
      ];
  const activeMainIdx = Math.max(
    0,
    mainTabs.findIndex((t) => t.id === mainTab)
  );
  const activeScopeIdx = Math.max(
    0,
    CREATOR_SCOPES.findIndex((s) => s.id === creatorScope)
  );

  return (
    <div className="space-y-6">
      {/* Top Social Bar: Search + Sliding Explore Tabs */}
      <section className="soft-card rounded-[28px] p-5">
        <div className="flex flex-col gap-3.5 lg:flex-row lg:items-center lg:justify-between">
          <div className="soft-row flex flex-1 items-center gap-3 rounded-full px-4 py-2.5">
            <Search
              className="h-4 w-4 shrink-0 text-[#59647d] dark:text-blue-200/65"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                mainTab === "creators"
                  ? "Cari @username, nama kreator, bio, atau gaya mixing..."
                  : "Cari judul mix, prompt, gaya, atau @username..."
              }
              aria-label="Cari di Explore"
              className="w-full bg-transparent text-sm text-[#111626] placeholder:text-[#6b758c] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                className="cursor-pointer text-[11px] font-semibold tracking-[0.1em] text-[#1348d8] uppercase hover:text-[#0f3ab3] dark:text-[#93c5fd] dark:hover:text-white"
              >
                Hapus
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div
              role="tablist"
              aria-label="Navigasi Explore"
              className={`relative inline-grid shrink-0 rounded-full bg-[#0f172a]/7 p-0.5 text-[11px] font-semibold dark:border dark:border-white/15 dark:bg-white/8 ${
                mainTabs.length === 4 ? "grid-cols-4" : "grid-cols-2"
              }`}
            >
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
                style={{
                  width: `calc(${100 / mainTabs.length}% - ${4 / mainTabs.length}px)`,
                  transform: `translateX(${activeMainIdx * 100}%)`,
                }}
              />
              {mainTabs.map(({ id, label }) => {
                const active = mainTab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setMainTab(id)}
                    className={`relative z-10 cursor-pointer rounded-full px-3.5 py-1.5 text-center transition-colors duration-200 ${
                      active
                        ? "text-[#111626] dark:text-white"
                        : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            {!currentUser && (
              <button
                type="button"
                onClick={onRequireAuth}
                className="shrink-0 cursor-pointer rounded-full bg-[#1348d8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#0f3ab3] dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
              >
                Masuk
              </button>
            )}
          </div>
        </div>
      </section>

      {listError && (
        <div
          role="alert"
          className="rounded-2xl border border-red-200 bg-white/85 px-4 py-3 text-xs text-red-700 backdrop-blur-md dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
        >
          {listError}
        </div>
      )}

      {/* FEED / FOLLOWING / SAVED CONTENT */}
      {mainTab !== "creators" ? (
        feedLoading ? (
          <div className="soft-card flex items-center justify-center rounded-[28px] py-16 text-xs text-[#4b556b] dark:text-blue-100/75">
            <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
            Memuat feed mix...
          </div>
        ) : feedPosts.length === 0 ? (
          <div className="soft-card rounded-[28px] p-12 text-center">
            <p className="text-sm font-semibold text-[#111626] dark:text-white">
              {debouncedQuery
                ? "Tidak ada mix yang cocok dengan pencarian"
                : mainTab === "following"
                  ? "Belum ada mix dari kreator yang kamu ikuti"
                  : mainTab === "saved"
                    ? "Belum ada mix yang tersimpan"
                    : "Belum ada mix yang dibagikan ke Explore"}
            </p>
            <p className="meta-tracked mt-1.5">
              {mainTab === "following"
                ? "Buka tab Kreator untuk mulai mengikuti dan bermutualan."
                : mainTab === "saved"
                  ? "Tekan ikon hati pada kartu mix di Feed untuk menyimpannya di sini."
                  : "Buat mix di halaman Home lalu klik tombol Bagikan pada pemutar audio."}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {feedPosts.map((post) => (
              <SharedMixCard
                key={post.id}
                post={post}
                isAuthenticated={isAuthenticated}
                showFollowButton
                busyFollow={busyUsername === post.author.username}
                onOpenAuthor={onOpenCreator}
                onToggleFollow={(author) => void handleToggleFollow(author)}
                onToggleLike={(p) => void handleToggleLike(p)}
                onToggleSave={(p) => void handleToggleSave(p)}
                onTryInStudio={onTryPostInStudio}
                onRequireAuth={onRequireAuth}
              />
            ))}
          </div>
        )
      ) : (
        /* CREATORS DIRECTORY CONTENT */
        <section className="soft-card rounded-[28px] p-5 sm:p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Users className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
              <h2 className="eyebrow-label">Kreator Studio</h2>
              <span className="font-mono-num meta-tracked">· {creators.length}</span>
            </div>

            {currentUser && (
              <div
                role="tablist"
                aria-label="Filter daftar kreator"
                className="relative inline-grid shrink-0 grid-cols-4 rounded-full bg-[#0f172a]/7 p-0.5 text-[11px] font-semibold dark:border dark:border-white/15 dark:bg-white/8"
              >
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(25%-1px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
                  style={{ transform: `translateX(${activeScopeIdx * 100}%)` }}
                />
                {CREATOR_SCOPES.map((opt) => {
                  const active = creatorScope === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setCreatorScope(opt.id)}
                      className={`relative z-10 cursor-pointer rounded-full px-3 py-1.5 text-center transition-colors duration-200 ${
                        active
                          ? "text-[#111626] dark:text-white"
                          : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {creatorsLoading ? (
            <div className="flex items-center justify-center py-14 text-xs text-[#4b556b] dark:text-blue-100/75">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
              Memuat kreator...
            </div>
          ) : creators.length === 0 ? (
            <div className="soft-row rounded-2xl p-10 text-center">
              <p className="text-sm font-semibold text-[#111626] dark:text-white">
                {debouncedQuery
                  ? "Tidak ada kreator yang cocok"
                  : creatorScope === "mutuals"
                    ? "Belum ada kreator Mutual"
                    : creatorScope === "following"
                      ? "Kamu belum mengikuti siapa pun"
                      : creatorScope === "followers"
                        ? "Belum ada pengikut"
                        : "Belum ada kreator lain yang terdaftar"}
              </p>
              <p className="meta-tracked mt-1.5">
                {debouncedQuery
                  ? "Coba kata kunci @username, nama, atau gaya mixing lain."
                  : "Jelajahi tab Semua untuk menemukan kreator lain."}
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
              {creators.map((creator) => (
                <div
                  key={creator.id}
                  onClick={() => onOpenCreator(creator.username)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onOpenCreator(creator.username);
                    }
                  }}
                  className="soft-row group flex cursor-pointer flex-col justify-between gap-3.5 rounded-2xl p-4 transition-all duration-200 hover:border-[#1348d8]/35 hover:bg-white/75 dark:hover:border-[#93c5fd]/40 dark:hover:bg-white/10"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <CreatorAvatar
                        displayName={creator.display_name}
                        avatarUrl={creator.avatar_url}
                        avatarColor={creator.avatar_color}
                        size="md"
                      />
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <p className="truncate text-[14px] font-semibold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
                            {creator.display_name}
                          </p>
                          {creator.is_admin && (
                            <Shield
                              className="h-3.5 w-3.5 shrink-0 text-[#1348d8] dark:text-[#93c5fd]"
                              aria-hidden="true"
                            />
                          )}
                        </div>
                        <p className="truncate text-xs text-[#59647d] dark:text-blue-200/65">
                          @{creator.username}
                        </p>
                      </div>
                    </div>

                    <FollowActionButton
                      creator={creator}
                      isAuthenticated={isAuthenticated}
                      busy={busyUsername === creator.username}
                      compact
                      onToggleFollow={(c) => void handleToggleFollow(c)}
                      onRequireAuth={onRequireAuth}
                    />
                  </div>

                  {creator.bio && (
                    <p className="line-clamp-2 text-xs leading-relaxed text-[#333c52] dark:text-blue-100/80">
                      {creator.bio}
                    </p>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                    <div className="flex flex-wrap gap-1.5">
                      {creator.style_tags.map((tag) => (
                        <span
                          key={tag}
                          className="rounded-full bg-[#1348d8]/9 px-2 py-0.5 text-[10px] font-medium text-[#1348d8] dark:bg-white/10 dark:text-[#bfdbfe]"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                    <p className="font-mono-num text-[10.5px] text-[#64708a] dark:text-blue-200/55">
                      {creator.shared_mix_count} Mix · {creator.mutuals_count} Mutual ·{" "}
                      {creator.followers_count} Pengikut
                    </p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
