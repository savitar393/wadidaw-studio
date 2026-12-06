import { useCallback, useEffect, useRef, useState } from "react";
import {
  Bell,
  Camera,
  Check,
  CheckCircle2,
  Disc3,
  KeyRound,
  Link2,
  Loader2,
  LogOut,
  Pencil,
  Plus,
  Settings,
  Shield,
  Trash2,
  UserCheck,
  Users,
  X,
} from "lucide-react";
import {
  changeMyPassword,
  deleteAdminUser,
  deleteMyAvatar,
  deleteSharedMix,
  fetchAdminOverview,
  fetchAdminUsers,
  fetchCreatorConnections,
  fetchCreatorPosts,
  fetchExploreFeed,
  followCreator,
  loginUser,
  registerUser,
  removeFollower,
  setSharedMixLike,
  setSharedMixSave,
  setStoredToken,
  unfollowCreator,
  updateAdminUser,
  updateMyProfile,
  updateSharedMix,
  uploadMyAvatar,
} from "../lib/api";
import {
  AVATAR_COLOR_OPTIONS,
  AVATAR_GRADIENTS,
  MIX_STYLE_PRESETS,
  type AdminOverviewResponse,
  type AvatarColor,
  type ConnectionKind,
  type CreatorProfile,
  type SharedMixPost,
  type StudioNotification,
  type UserPublic,
  type UserRole,
} from "../types/api";
import { SharedMixCard } from "./SharedMixCard";
import { CreatorAvatar, CreatorListItem } from "./SocialAtoms";

interface ProfilePageProps {
  currentUser: UserPublic | null;
  onAuthSuccess: (user: UserPublic, mode: "login" | "register") => void;
  onProfileUpdated: (user: UserPublic) => void;
  onLogout: () => void;
  notifications: StudioNotification[];
  onMarkAllNotificationsRead: () => void;
  onOpenNotification: (notif: StudioNotification) => void;
  onDismissNotification: (id: string) => void;
  onOpenCreatorProfile: (username: string) => void;
  onTryPostInStudio: (post: SharedMixPost) => void;
  onSocialChange: () => void;
  onAdminUsersLoaded?: (users: UserPublic[]) => void;
}

type ProfileSectionTab = "posts" | "connections" | "notifications" | "settings";
type ProfilePostsFilter = "published" | "saved";

const AUTH_VALIDATION_MESSAGES: Record<string, { missing: string; invalid: string }> = {
  "auth-name": {
    missing: "Isi nama tampilan terlebih dahulu.",
    invalid: "Nama tampilan minimal 2 karakter.",
  },
  "auth-email": {
    missing: "Isi email atau @username terlebih dahulu.",
    invalid: "Masukkan alamat email yang valid.",
  },
  "auth-password": {
    missing: "Isi password terlebih dahulu.",
    invalid: "Password minimal 8 karakter.",
  },
};

const PROFILE_TABS: readonly { id: ProfileSectionTab; label: string; Icon: typeof Users }[] = [
  { id: "posts", label: "Mix", Icon: Disc3 },
  { id: "connections", label: "Koneksi", Icon: Users },
  { id: "notifications", label: "Notifikasi", Icon: Bell },
  { id: "settings", label: "Pengaturan", Icon: Settings },
] as const;

const POSTS_FILTER_TABS: readonly { id: ProfilePostsFilter; label: string }[] = [
  { id: "published", label: "Publikasi Saya" },
  { id: "saved", label: "Tersimpan" },
] as const;

const CONNECTION_SUBTABS: readonly { id: ConnectionKind; label: string }[] = [
  { id: "mutuals", label: "Mutual" },
  { id: "followers", label: "Pengikut" },
  { id: "following", label: "Mengikuti" },
] as const;

function formatNotifTime(tsMs: number): string {
  try {
    const diffSec = Math.max(0, Math.floor((Date.now() - tsMs) / 1000));
    if (diffSec < 60) return "Baru saja";
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)} mnt`;
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} jam`;
    return new Intl.DateTimeFormat("id-ID", {
      day: "numeric",
      month: "short",
    }).format(new Date(tsMs));
  } catch {
    return "";
  }
}

function formatJoinedDate(tsSec: number): string {
  try {
    return new Intl.DateTimeFormat("id-ID", {
      day: "numeric",
      month: "long",
      year: "numeric",
    }).format(new Date(tsSec * 1000));
  } catch {
    return "";
  }
}

export function ProfilePage({
  currentUser,
  onAuthSuccess,
  onProfileUpdated,
  onLogout,
  notifications,
  onMarkAllNotificationsRead,
  onOpenNotification,
  onDismissNotification,
  onOpenCreatorProfile,
  onTryPostInStudio,
  onSocialChange,
  onAdminUsersLoaded,
}: ProfilePageProps) {
  // Auth card state
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [displayedAuthMode, setDisplayedAuthMode] = useState<"login" | "register">("login");
  const [formPhase, setFormPhase] = useState<"open" | "closing">("open");
  const switchTimerRef = useRef<number | null>(null);
  const switchRafRef = useRef<number | null>(null);

  const [email, setEmail] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  // Social profile tabs, posts & connections state
  const [activeTab, setActiveTab] = useState<ProfileSectionTab>("posts");
  const [postsFilter, setPostsFilter] = useState<ProfilePostsFilter>("published");
  const [myPosts, setMyPosts] = useState<SharedMixPost[]>([]);
  const [myPostsLoading, setMyPostsLoading] = useState(false);
  const [connTab, setConnTab] = useState<ConnectionKind>("mutuals");
  const [connections, setConnections] = useState<CreatorProfile[]>([]);
  const [connLoading, setConnLoading] = useState(false);
  const [busyConnUser, setBusyConnUser] = useState<string | null>(null);
  const [copiedLink, setCopiedLink] = useState(false);

  // Edit profile form state
  const [editingProfile, setEditingProfile] = useState(false);
  const [editName, setEditName] = useState("");
  const [editUsername, setEditUsername] = useState("");
  const [editBio, setEditBio] = useState("");
  const [editTags, setEditTags] = useState<string[]>([]);
  const [customTagInput, setCustomTagInput] = useState("");
  const [editAvatarColor, setEditAvatarColor] = useState<AvatarColor>("cobalt");
  const [savingProfile, setSavingProfile] = useState(false);
  const [uploadingAvatar, setUploadingAvatar] = useState(false);
  const avatarInputRef = useRef<HTMLInputElement | null>(null);

  // Change password state
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [savingPassword, setSavingPassword] = useState(false);

  // Admin RBAC panel state
  const [overview, setOverview] = useState<AdminOverviewResponse | null>(null);
  const [users, setUsers] = useState<UserPublic[]>([]);
  const [adminLoading, setAdminLoading] = useState(false);

  useEffect(() => {
    return () => {
      if (switchTimerRef.current !== null) window.clearTimeout(switchTimerRef.current);
      if (switchRafRef.current !== null) window.cancelAnimationFrame(switchRafRef.current);
    };
  }, []);

  // Sync edit form values when opening editor or switching user
  useEffect(() => {
    if (!currentUser) {
      setEditingProfile(false);
      return;
    }
    setEditName(currentUser.display_name);
    setEditUsername(currentUser.username);
    setEditBio(currentUser.bio);
    setEditTags(currentUser.style_tags);
    setEditAvatarColor(currentUser.avatar_color);
  }, [
    currentUser?.id,
    currentUser?.display_name,
    currentUser?.username,
    currentUser?.bio,
    currentUser?.avatar_color,
    currentUser?.style_tags,
  ]);

  // Fetch own published or saved mixes
  const loadMyPosts = useCallback(async () => {
    if (!currentUser) {
      setMyPosts([]);
      return;
    }
    setMyPostsLoading(true);
    try {
      const rows =
        postsFilter === "saved"
          ? await fetchExploreFeed({ tab: "saved" })
          : await fetchCreatorPosts(currentUser.username, "published");
      setMyPosts(rows);
    } catch {
      setMyPosts([]);
    } finally {
      setMyPostsLoading(false);
    }
  }, [currentUser?.username, postsFilter]);

  useEffect(() => {
    if (!currentUser || activeTab !== "posts") return;
    void loadMyPosts();
  }, [currentUser?.username, currentUser?.shared_mix_count, activeTab, postsFilter, loadMyPosts]);

  // Fetch own connections when logged in & viewing Connections tab
  const loadMyConnections = useCallback(async () => {
    if (!currentUser) {
      setConnections([]);
      return;
    }
    setConnLoading(true);
    try {
      const rows = await fetchCreatorConnections(currentUser.username, connTab);
      setConnections(rows);
    } catch {
      setConnections([]);
    } finally {
      setConnLoading(false);
    }
  }, [currentUser?.username, connTab]);

  useEffect(() => {
    if (!currentUser || activeTab !== "connections") return;
    void loadMyConnections();
  }, [currentUser?.username, activeTab, connTab, loadMyConnections]);

  // Load admin RBAC data when admin visits settings tab (or on login for notification count)
  useEffect(() => {
    if (!currentUser || currentUser.role !== "admin") {
      setOverview(null);
      setUsers([]);
      return;
    }
    let cancelled = false;
    async function loadAdmin() {
      setAdminLoading(true);
      try {
        const [ov, us] = await Promise.all([
          fetchAdminOverview(),
          fetchAdminUsers(),
        ]);
        if (!cancelled) {
          setOverview(ov);
          setUsers(us);
          onAdminUsersLoaded?.(us);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : "Gagal memuat panel admin."
          );
        }
      } finally {
        if (!cancelled) setAdminLoading(false);
      }
    }
    void loadAdmin();
    return () => {
      cancelled = true;
    };
  }, [currentUser?.id, currentUser?.role, onAdminUsersLoaded]);

  function handleSwitchAuthMode(nextMode: "login" | "register") {
    if (nextMode === authMode) return;
    setAuthMode(nextMode);
    setError(null);

    if (switchTimerRef.current !== null) {
      window.clearTimeout(switchTimerRef.current);
      switchTimerRef.current = null;
    }
    if (switchRafRef.current !== null) {
      window.cancelAnimationFrame(switchRafRef.current);
      switchRafRef.current = null;
    }

    setFormPhase("closing");
    switchTimerRef.current = window.setTimeout(() => {
      switchTimerRef.current = null;
      setDisplayedAuthMode(nextMode);
      switchRafRef.current = window.requestAnimationFrame(() => {
        switchRafRef.current = window.requestAnimationFrame(() => {
          switchRafRef.current = null;
          setFormPhase("open");
        });
      });
    }, 265);
  }

  async function handleAuthSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const resp =
        authMode === "register"
          ? await registerUser(email, displayName, password)
          : await loginUser(email, password);
      setStoredToken(resp.access_token);
      setPassword("");
      onAuthSuccess(resp.user, authMode);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Autentikasi gagal.");
    } finally {
      setSubmitting(false);
    }
  }

  function handleCopyMyLink() {
    if (!currentUser) return;
    const url = `${window.location.origin}${window.location.pathname}#/@${currentUser.username}`;
    if (navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(url).catch(() => {});
    }
    setCopiedLink(true);
    window.setTimeout(() => setCopiedLink(false), 1800);
  }

  function toggleStyleTag(tag: string) {
    setEditTags((prev) => {
      const exists = prev.some((t) => t.toLowerCase() === tag.toLowerCase());
      if (exists) {
        return prev.filter((t) => t.toLowerCase() !== tag.toLowerCase());
      }
      if (prev.length >= 3) return prev;
      return [...prev, tag];
    });
  }

  function handleAddCustomTag() {
    const clean = customTagInput.trim().replace(/\s+/g, " ").slice(0, 24);
    if (!clean) return;
    if (editTags.length >= 3) return;
    if (!editTags.some((t) => t.toLowerCase() === clean.toLowerCase())) {
      setEditTags((prev) => [...prev, clean]);
    }
    setCustomTagInput("");
  }

  async function handleSaveProfile(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setStatusMessage(null);
    setSavingProfile(true);
    try {
      const updated = await updateMyProfile({
        display_name: editName.trim(),
        username: editUsername.trim().replace(/^@+/, ""),
        bio: editBio.trim(),
        style_tags: editTags,
        avatar_color: editAvatarColor,
      });
      onProfileUpdated(updated);
      setEditingProfile(false);
      setStatusMessage("Profil berhasil diperbarui.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menyimpan profil.");
    } finally {
      setSavingProfile(false);
    }
  }

  async function handleAvatarFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      setError("Ukuran foto avatar maksimal 2 MB.");
      return;
    }
    setError(null);
    setStatusMessage(null);
    setUploadingAvatar(true);
    try {
      const updated = await uploadMyAvatar(file);
      onProfileUpdated(updated);
      setStatusMessage("Foto profil berhasil diperbarui.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal mengunggah foto avatar.");
    } finally {
      setUploadingAvatar(false);
    }
  }

  async function handleRemoveAvatar() {
    setError(null);
    setStatusMessage(null);
    setUploadingAvatar(true);
    try {
      const updated = await deleteMyAvatar();
      onProfileUpdated(updated);
      setStatusMessage("Foto profil dihapus. Kembali ke inisial.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menghapus foto profil.");
    } finally {
      setUploadingAvatar(false);
    }
  }

  async function handleToggleConnectionFollow(target: CreatorProfile) {
    setBusyConnUser(target.username);
    setError(null);
    try {
      if (target.is_following) {
        await unfollowCreator(target.username);
      } else {
        await followCreator(target.username);
      }
      onSocialChange();
      await loadMyConnections();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memperbarui koneksi.");
    } finally {
      setBusyConnUser(null);
    }
  }

  async function handleRemoveFollower(target: CreatorProfile) {
    setBusyConnUser(target.username);
    setError(null);
    try {
      await removeFollower(target.username);
      onSocialChange();
      await loadMyConnections();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menghapus pengikut.");
    } finally {
      setBusyConnUser(null);
    }
  }

  async function handleTogglePostLike(post: SharedMixPost) {
    try {
      const updated = await setSharedMixLike(post.id, !post.is_liked);
      setMyPosts((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memperbarui suka.");
    }
  }

  async function handleTogglePostSave(post: SharedMixPost) {
    try {
      const updated = await setSharedMixSave(post.id, !post.is_saved);
      setMyPosts((prev) => {
        const next = prev.map((p) => (p.id === updated.id ? updated : p));
        if (postsFilter === "saved" && !updated.is_saved) {
          return next.filter((p) => p.id !== updated.id);
        }
        return next;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menyimpan mix.");
    }
  }

  async function handleTogglePostPin(post: SharedMixPost) {
    setError(null);
    try {
      await updateSharedMix(post.id, { is_pinned: !post.is_pinned });
      setStatusMessage(post.is_pinned ? "Pin mix dilepas." : `"${post.title}" dipin di profil.`);
      await loadMyPosts();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal mengubah status pin.");
    }
  }

  async function handleTogglePostVisibility(post: SharedMixPost) {
    setError(null);
    const nextVis = post.visibility === "public" ? "mutuals" : "public";
    try {
      const updated = await updateSharedMix(post.id, { visibility: nextVis });
      setMyPosts((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
      setStatusMessage(
        nextVis === "public"
          ? `"${post.title}" kini bersifat Publik.`
          : `"${post.title}" kini hanya terlihat oleh Mutual.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal mengubah visibilitas mix.");
    }
  }

  async function handleDeletePost(post: SharedMixPost) {
    setError(null);
    try {
      await deleteSharedMix(post.id);
      setMyPosts((prev) => prev.filter((p) => p.id !== post.id));
      onSocialChange();
      setStatusMessage(`Publikasi "${post.title}" dihapus.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menghapus publikasi mix.");
    }
  }

  async function handleChangePassword(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setStatusMessage(null);
    if (newPassword !== confirmPassword) {
      setError("Konfirmasi password baru tidak cocok.");
      return;
    }
    setSavingPassword(true);
    try {
      await changeMyPassword(currentPassword, newPassword);
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      setStatusMessage("Password berhasil diperbarui.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal mengubah password.");
    } finally {
      setSavingPassword(false);
    }
  }

  async function handleRoleChange(userId: number, role: UserRole) {
    setError(null);
    setStatusMessage(null);
    try {
      const updated = await updateAdminUser(userId, { role });
      setUsers((prev) => prev.map((u) => (u.id === userId ? updated : u)));
      const ov = await fetchAdminOverview();
      setOverview(ov);
      setStatusMessage(`Role ${updated.display_name} diubah menjadi ${role.toUpperCase()}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memperbarui role.");
    }
  }

  async function handleToggleActive(user: UserPublic) {
    setError(null);
    setStatusMessage(null);
    try {
      const updated = await updateAdminUser(user.id, {
        is_active: !user.is_active,
      });
      setUsers((prev) => prev.map((u) => (u.id === user.id ? updated : u)));
      const ov = await fetchAdminOverview();
      setOverview(ov);
      setStatusMessage(
        `Status ${updated.display_name} kini ${updated.is_active ? "AKTIF" : "NONAKTIF"}.`
      );
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Gagal memperbarui status akun."
      );
    }
  }

  async function handleDeleteUser(user: UserPublic) {
    setError(null);
    setStatusMessage(null);
    try {
      await deleteAdminUser(user.id);
      setUsers((prev) => prev.filter((u) => u.id !== user.id));
      const ov = await fetchAdminOverview();
      setOverview(ov);
      setStatusMessage(`Akun ${user.display_name} dihapus.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menghapus pengguna.");
    }
  }

  const unreadCount = notifications.filter((n) => !n.read).length;

  // --- Guest Auth View ---
  if (!currentUser) {
    return (
      <section className="soft-card mx-auto max-w-md rounded-[28px] p-6 sm:p-7">
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-lg font-bold text-[#111626] transition-opacity duration-200 dark:text-white">
            {authMode === "login" ? "Sign in" : "Buat Akun Baru"}
          </h2>

          <div
            role="group"
            aria-label="Mode autentikasi"
            className="relative inline-grid grid-cols-2 rounded-full bg-[#0f172a]/7 p-0.5 text-[10px] font-semibold tracking-[0.12em] uppercase dark:border dark:border-white/15 dark:bg-white/8"
          >
            <span
              aria-hidden="true"
              className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
              style={{
                transform: authMode === "register" ? "translateX(100%)" : "translateX(0%)",
              }}
            />
            <button
              type="button"
              aria-pressed={authMode === "login"}
              onClick={() => handleSwitchAuthMode("login")}
              className={`relative z-10 min-w-[66px] cursor-pointer rounded-full px-3 py-1 text-center transition-colors duration-200 ${
                authMode === "login"
                  ? "text-[#111626] dark:text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
              }`}
            >
              Masuk
            </button>
            <button
              type="button"
              aria-pressed={authMode === "register"}
              onClick={() => handleSwitchAuthMode("register")}
              className={`relative z-10 min-w-[66px] cursor-pointer rounded-full px-3 py-1 text-center transition-colors duration-200 ${
                authMode === "register"
                  ? "text-[#111626] dark:text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
              }`}
            >
              Daftar
            </button>
          </div>
        </div>

        <div className="auth-curtain" data-phase={formPhase}>
          <div className="auth-curtain-inner">
            <div className="-mx-1 px-1 pt-5 pb-2">
              {error && (
                <div
                  role="alert"
                  className="mb-4 rounded-2xl border border-red-200 bg-red-50/90 px-3.5 py-2.5 text-xs text-red-700 dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
                >
                  {error}
                </div>
              )}

              <form
                onSubmit={handleAuthSubmit}
                onInvalid={(event) => {
                  const input = event.target;
                  if (!(input instanceof HTMLInputElement)) return;
                  const messages = AUTH_VALIDATION_MESSAGES[input.id];
                  if (messages) {
                    input.setCustomValidity(
                      input.validity.valueMissing ? messages.missing : messages.invalid
                    );
                  }
                }}
                onInput={(event) => {
                  if (event.target instanceof HTMLInputElement) {
                    event.target.setCustomValidity("");
                  }
                }}
                className="space-y-3.5"
              >
                {displayedAuthMode === "register" && (
                  <div>
                    <label htmlFor="auth-name" className="meta-tracked mb-1.5 block">
                      Nama Tampilan
                    </label>
                    <input
                      id="auth-name"
                      type="text"
                      required
                      minLength={2}
                      value={displayName}
                      onChange={(e) => setDisplayName(e.target.value)}
                      placeholder="Nama produser / pengguna"
                      className="soft-row w-full rounded-2xl px-4 py-2.5 text-sm text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none focus:ring-2 focus:ring-[#1348d8]/20 dark:text-white dark:placeholder:text-blue-200/45 dark:focus:border-[#93c5fd] dark:focus:ring-[#60a5fa]/30"
                    />
                  </div>
                )}

                <div>
                  <label htmlFor="auth-email" className="meta-tracked mb-1.5 block">
                    {displayedAuthMode === "login" ? "Email atau @username" : "Email"}
                  </label>
                  <input
                    id="auth-email"
                    type={displayedAuthMode === "register" ? "email" : "text"}
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder={
                      displayedAuthMode === "login"
                        ? "nama@studio.id atau @username"
                        : "nama@studio.id"
                    }
                    className="soft-row w-full rounded-2xl px-4 py-2.5 text-sm text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none focus:ring-2 focus:ring-[#1348d8]/20 dark:text-white dark:placeholder:text-blue-200/45 dark:focus:border-[#93c5fd] dark:focus:ring-[#60a5fa]/30"
                  />
                </div>

                <div>
                  <label htmlFor="auth-password" className="meta-tracked mb-1.5 block">
                    Password {displayedAuthMode === "register" ? "(Minimal 8 Karakter)" : ""}
                  </label>
                  <input
                    id="auth-password"
                    type="password"
                    required
                    minLength={8}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="••••••••"
                    className="soft-row w-full rounded-2xl px-4 py-2.5 text-sm text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none focus:ring-2 focus:ring-[#1348d8]/20 dark:text-white dark:placeholder:text-blue-200/45 dark:focus:border-[#93c5fd] dark:focus:ring-[#60a5fa]/30"
                  />
                </div>

                <button
                  type="submit"
                  disabled={submitting || formPhase === "closing"}
                  className="mt-2 flex w-full cursor-pointer items-center justify-center gap-2 rounded-full bg-[#1348d8] px-5 py-3 text-xs font-semibold tracking-[0.1em] text-white uppercase shadow-[0_8px_20px_rgba(19,72,216,0.3)] transition-colors hover:bg-[#0f3ab3] disabled:opacity-50 dark:bg-gradient-to-r dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_8px_24px_rgba(59,130,246,0.45)]"
                >
                  {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  <span>
                    {displayedAuthMode === "login" ? "Masuk ke Studio" : "Buat Akun"}
                  </span>
                </button>
              </form>
            </div>
          </div>
        </div>
      </section>
    );
  }

  // --- Authenticated Social Profile View ---
  const activeTabIdx = Math.max(
    0,
    PROFILE_TABS.findIndex((t) => t.id === activeTab)
  );
  const activeConnIdx = Math.max(
    0,
    CONNECTION_SUBTABS.findIndex((t) => t.id === connTab)
  );

  function jumpToConnections(kind: ConnectionKind) {
    setActiveTab("connections");
    setConnTab(kind);
  }

  return (
    <div className="space-y-6">
      {error && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 rounded-2xl border border-red-200 bg-white/85 px-4 py-3 text-xs text-red-700 backdrop-blur-md dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
        >
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError(null)}
            aria-label="Tutup pesan galat"
            className="cursor-pointer opacity-70 hover:opacity-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
      {statusMessage && (
        <div className="flex items-center justify-between gap-2 rounded-2xl border border-[#1348d8]/25 bg-white/85 px-4 py-2.5 text-xs text-[#1348d8] backdrop-blur-md dark:border-[#93c5fd]/35 dark:bg-[#3b82f6]/20 dark:text-blue-100">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0 dark:text-[#93c5fd]" aria-hidden="true" />
            <span>{statusMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => setStatusMessage(null)}
            aria-label="Tutup pesan status"
            className="cursor-pointer opacity-70 hover:opacity-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Creator Profile Header Card */}
      <section className="soft-card rounded-[28px] p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex min-w-0 items-start gap-4">
            <CreatorAvatar
              displayName={currentUser.display_name}
              avatarUrl={currentUser.avatar_url}
              avatarColor={currentUser.avatar_color}
              size="xl"
            />
            <div className="min-w-0 pt-0.5">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-xl font-bold text-[#111626] dark:text-white">
                  {currentUser.display_name}
                </h2>
                {currentUser.role === "admin" && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[#1348d8] px-2.5 py-0.5 text-[10px] font-semibold tracking-[0.14em] text-white uppercase dark:bg-[#3b82f6]">
                    <Shield className="h-3 w-3" aria-hidden="true" />
                    Admin
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-sm font-medium text-[#4b556b] dark:text-blue-200/75">
                @{currentUser.username}
              </p>

              {currentUser.bio ? (
                <p className="mt-2.5 max-w-xl text-[13px] leading-relaxed text-[#252d42] dark:text-blue-50/90">
                  {currentUser.bio}
                </p>
              ) : (
                <button
                  type="button"
                  onClick={() => setEditingProfile(true)}
                  className="mt-2 cursor-pointer text-xs text-[#64708a] transition-colors hover:text-[#1348d8] dark:text-blue-200/50 dark:hover:text-[#93c5fd]"
                >
                  + Tambahkan bio singkat tentang gaya mixing-mu
                </button>
              )}

              {currentUser.style_tags.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {currentUser.style_tags.map((tag) => (
                    <span
                      key={tag}
                      className="rounded-full bg-[#1348d8]/9 px-2.5 py-0.5 text-[11px] font-medium text-[#1348d8] dark:bg-white/12 dark:text-[#bfdbfe]"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setEditingProfile((prev) => !prev);
                setError(null);
              }}
              className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-2 text-[11px] font-semibold transition-all duration-200 ${
                editingProfile
                  ? "bg-[#1348d8] text-white dark:bg-[#3b82f6]"
                  : "border border-[#0f172a]/12 bg-white/70 text-[#111626] hover:border-[#1348d8]/40 hover:text-[#1348d8] dark:border-white/18 dark:bg-white/10 dark:text-white dark:hover:border-[#93c5fd]/45"
              }`}
            >
              <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{editingProfile ? "Tutup Edit" : "Edit Profil"}</span>
            </button>

            <button
              type="button"
              onClick={handleCopyMyLink}
              aria-label="Salin tautan profil publik"
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#0f172a]/12 bg-white/70 px-3 py-2 text-[11px] font-semibold text-[#4b556b] transition-colors hover:border-[#1348d8]/35 hover:text-[#1348d8] dark:border-white/18 dark:bg-white/10 dark:text-blue-100/80 dark:hover:text-white"
            >
              {copiedLink ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
                  <span>Tersalin</span>
                </>
              ) : (
                <>
                  <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span className="hidden sm:inline">Tautan</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={onLogout}
              aria-label="Keluar dari akun"
              className="inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg bg-transparent text-[#59647d] transition-all duration-200 hover:scale-110 hover:text-red-600 active:scale-95 focus-visible:ring-2 focus-visible:ring-red-400/60 focus-visible:outline-none dark:text-blue-200/65 dark:hover:text-red-400"
            >
              <LogOut className="h-[19px] w-[19px]" aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Interactive Stats Strip */}
        <div className="mt-5 flex flex-wrap items-center gap-6 border-t border-[#0f172a]/8 pt-4 dark:border-white/10">
          <button
            type="button"
            onClick={() => {
              setActiveTab("posts");
              setPostsFilter("published");
            }}
            className="group flex cursor-pointer items-baseline gap-1.5 text-left"
          >
            <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
              {currentUser.shared_mix_count}
            </span>
            <span className="text-xs text-[#59647d] dark:text-blue-200/65">
              Mix Dibagikan
            </span>
          </button>
          <button
            type="button"
            onClick={() => jumpToConnections("mutuals")}
            className="group flex cursor-pointer items-baseline gap-1.5 text-left"
          >
            <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
              {currentUser.mutuals_count}
            </span>
            <span className="text-xs text-[#59647d] dark:text-blue-200/65">
              Mutual
            </span>
          </button>
          <button
            type="button"
            onClick={() => jumpToConnections("followers")}
            className="group flex cursor-pointer items-baseline gap-1.5 text-left"
          >
            <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
              {currentUser.followers_count}
            </span>
            <span className="text-xs text-[#59647d] dark:text-blue-200/65">
              Pengikut
            </span>
          </button>
          <button
            type="button"
            onClick={() => jumpToConnections("following")}
            className="group flex cursor-pointer items-baseline gap-1.5 text-left"
          >
            <span className="font-mono-num text-base font-bold text-[#111626] transition-colors group-hover:text-[#1348d8] dark:text-white dark:group-hover:text-[#93c5fd]">
              {currentUser.following_count}
            </span>
            <span className="text-xs text-[#59647d] dark:text-blue-200/65">
              Mengikuti
            </span>
          </button>
          <div className="flex items-baseline gap-1.5">
            <span className="font-mono-num text-base font-bold text-[#111626] dark:text-white">
              {currentUser.mix_count}
            </span>
            <span className="text-xs text-[#59647d] dark:text-blue-200/65">
              Riwayat
            </span>
          </div>
        </div>

        {/* Smooth Collapsible Inline Edit Profile Panel */}
        <div
          className="grid transition-[grid-template-rows,opacity] duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]"
          style={{
            gridTemplateRows: editingProfile ? "1fr" : "0fr",
            opacity: editingProfile ? 1 : 0,
          }}
        >
          <div className="overflow-hidden">
            <form
              onSubmit={(e) => void handleSaveProfile(e)}
              className="mt-5 space-y-4 border-t border-[#0f172a]/10 pt-5 dark:border-white/12"
            >
              {/* Avatar Upload & Color Picker */}
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-3.5">
                  <CreatorAvatar
                    displayName={editName || currentUser.display_name}
                    avatarUrl={currentUser.avatar_url}
                    avatarColor={editAvatarColor}
                    size="lg"
                  />
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        ref={avatarInputRef}
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        onChange={(e) => void handleAvatarFileChange(e)}
                        className="hidden"
                      />
                      <button
                        type="button"
                        disabled={uploadingAvatar}
                        onClick={() => avatarInputRef.current?.click()}
                        className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#0f172a]/12 bg-white/80 px-3 py-1.5 text-[11px] font-semibold text-[#111626] transition-colors hover:border-[#1348d8]/40 hover:text-[#1348d8] disabled:opacity-50 dark:border-white/20 dark:bg-white/10 dark:text-white"
                      >
                        {uploadingAvatar ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                        )}
                        <span>Unggah Foto</span>
                      </button>
                      {currentUser.avatar_url && (
                        <button
                          type="button"
                          disabled={uploadingAvatar}
                          onClick={() => void handleRemoveAvatar()}
                          className="cursor-pointer text-[11px] font-semibold text-[#64708a] transition-colors hover:text-red-600 disabled:opacity-50 dark:text-blue-200/60 dark:hover:text-red-400"
                        >
                          Hapus Foto
                        </button>
                      )}
                    </div>
                    <p className="text-[11px] text-[#64708a] dark:text-blue-200/55">
                      JPG, PNG, atau WebP (maks. 2 MB)
                    </p>
                  </div>
                </div>

                {/* Initials Accent Swatches */}
                <div className="flex items-center gap-2">
                  <span className="meta-tracked mr-1">Warna Inisial</span>
                  {AVATAR_COLOR_OPTIONS.map((opt) => {
                    const selected = editAvatarColor === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setEditAvatarColor(opt.id)}
                        aria-label={`Warna inisial ${opt.label}`}
                        aria-pressed={selected}
                        className={`h-6 w-6 cursor-pointer rounded-full transition-transform ${
                          selected
                            ? "scale-110 ring-2 ring-[#1348d8] ring-offset-2 ring-offset-white dark:ring-[#93c5fd] dark:ring-offset-[#0a1a4a]"
                            : "opacity-80 hover:scale-105 hover:opacity-100"
                        }`}
                        style={{ background: AVATAR_GRADIENTS[opt.id] }}
                      />
                    );
                  })}
                </div>
              </div>

              {/* Display Name & Username */}
              <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
                <div>
                  <label htmlFor="edit-display-name" className="meta-tracked mb-1.5 block">
                    Nama Tampilan
                  </label>
                  <input
                    id="edit-display-name"
                    type="text"
                    required
                    minLength={2}
                    maxLength={60}
                    value={editName}
                    onChange={(e) => setEditName(e.target.value)}
                    className="soft-row w-full rounded-2xl px-4 py-2.5 text-sm text-[#111626] focus:border-[#1348d8] focus:outline-none dark:text-white dark:focus:border-[#93c5fd]"
                  />
                </div>
                <div>
                  <label htmlFor="edit-username" className="meta-tracked mb-1.5 block">
                    Username
                  </label>
                  <div className="soft-row flex items-center rounded-2xl px-4 py-2.5 focus-within:border-[#1348d8] dark:focus-within:border-[#93c5fd]">
                    <span className="mr-1 text-sm font-semibold text-[#64708a] dark:text-blue-200/60">
                      @
                    </span>
                    <input
                      id="edit-username"
                      type="text"
                      required
                      minLength={3}
                      maxLength={24}
                      value={editUsername}
                      onChange={(e) =>
                        setEditUsername(
                          e.target.value.toLowerCase().replace(/[^a-z0-9_.]/g, "")
                        )
                      }
                      className="w-full bg-transparent text-sm text-[#111626] focus:outline-none dark:text-white"
                    />
                  </div>
                </div>
              </div>

              {/* Bio */}
              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <label htmlFor="edit-bio" className="meta-tracked">
                    Bio Singkat
                  </label>
                  <span className="font-mono-num text-[10.5px] text-[#64708a] dark:text-blue-200/55">
                    {editBio.length}/160
                  </span>
                </div>
                <textarea
                  id="edit-bio"
                  rows={2}
                  maxLength={160}
                  value={editBio}
                  onChange={(e) => setEditBio(e.target.value)}
                  placeholder="Ceritakan singkat karakter atau fokus mixing-mu..."
                  className="soft-row w-full resize-none rounded-2xl px-4 py-2.5 text-sm text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45 dark:focus:border-[#93c5fd]"
                />
              </div>

              {/* Style Tags (max 3) */}
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <span className="meta-tracked">Tag Gaya Mixing (Maks. 3)</span>
                  <span className="font-mono-num text-[10.5px] text-[#64708a] dark:text-blue-200/55">
                    {editTags.length}/3
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {MIX_STYLE_PRESETS.map((preset) => {
                    const active = editTags.some(
                      (t) => t.toLowerCase() === preset.toLowerCase()
                    );
                    const disabled = !active && editTags.length >= 3;
                    return (
                      <button
                        key={preset}
                        type="button"
                        disabled={disabled}
                        onClick={() => toggleStyleTag(preset)}
                        className={`cursor-pointer rounded-full px-3 py-1 text-[11px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                          active
                            ? "bg-[#1348d8] text-white dark:bg-[#3b82f6]"
                            : "bg-[#0f172a]/6 text-[#434d63] hover:bg-[#1348d8]/12 hover:text-[#1348d8] dark:bg-white/10 dark:text-blue-100/80 dark:hover:bg-white/18"
                        }`}
                      >
                        {preset}
                      </button>
                    );
                  })}
                  {editTags
                    .filter(
                      (t) =>
                        !MIX_STYLE_PRESETS.some(
                          (p) => p.toLowerCase() === t.toLowerCase()
                        )
                    )
                    .map((custom) => (
                      <button
                        key={custom}
                        type="button"
                        onClick={() => toggleStyleTag(custom)}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-[#1348d8] px-3 py-1 text-[11px] font-medium text-white dark:bg-[#3b82f6]"
                      >
                        <span>{custom}</span>
                        <X className="h-3 w-3" aria-hidden="true" />
                      </button>
                    ))}
                </div>

                {editTags.length < 3 && (
                  <div className="mt-2.5 flex max-w-xs items-center gap-2">
                    <input
                      type="text"
                      maxLength={24}
                      value={customTagInput}
                      onChange={(e) => setCustomTagInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          handleAddCustomTag();
                        }
                      }}
                      placeholder="Tag kustom lainnya..."
                      className="soft-row flex-1 rounded-full px-3.5 py-1.5 text-xs text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none dark:text-white dark:placeholder:text-blue-200/45"
                    />
                    <button
                      type="button"
                      onClick={handleAddCustomTag}
                      disabled={!customTagInput.trim()}
                      className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-[#0f172a]/8 px-3 py-1.5 text-[11px] font-semibold text-[#111626] transition-colors hover:bg-[#1348d8] hover:text-white disabled:opacity-40 dark:bg-white/12 dark:text-white dark:hover:bg-[#3b82f6]"
                    >
                      <Plus className="h-3 w-3" aria-hidden="true" />
                      <span>Tambah</span>
                    </button>
                  </div>
                )}
              </div>

              {/* Save / Cancel */}
              <div className="flex items-center justify-end gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    setEditingProfile(false);
                    setEditName(currentUser.display_name);
                    setEditUsername(currentUser.username);
                    setEditBio(currentUser.bio);
                    setEditTags(currentUser.style_tags);
                    setEditAvatarColor(currentUser.avatar_color);
                  }}
                  className="cursor-pointer rounded-full px-4 py-2 text-xs font-semibold text-[#59647d] transition-colors hover:text-[#111626] dark:text-blue-200/70 dark:hover:text-white"
                >
                  Batal
                </button>
                <button
                  type="submit"
                  disabled={savingProfile}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#1348d8] px-5 py-2 text-xs font-semibold text-white shadow-[0_6px_16px_rgba(19,72,216,0.28)] transition-colors hover:bg-[#0f3ab3] disabled:opacity-50 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
                >
                  {savingProfile && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  <span>Simpan Profil</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      </section>

      {/* Main Profile Sub-tab Navigation */}
      <div className="flex items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="Bagian halaman profil"
          className="soft-card relative inline-grid grid-cols-4 rounded-full p-1 text-xs font-semibold"
        >
          <span
            aria-hidden="true"
            className="pointer-events-none absolute top-1 bottom-1 left-1 w-[calc(25%-2px)] rounded-full bg-[#1348d8] shadow-[0_4px_14px_rgba(19,72,216,0.28)] transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-[#2563eb]"
            style={{ transform: `translateX(${activeTabIdx * 100}%)` }}
          />
          {PROFILE_TABS.map(({ id, label, Icon }) => {
            const active = activeTab === id;
            const showBadge = id === "notifications" && unreadCount > 0;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveTab(id)}
                className={`relative z-10 inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-full px-3.5 py-2 transition-colors duration-200 sm:px-4 ${
                  active
                    ? "text-white"
                    : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/75 dark:hover:text-white"
                }`}
              >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{label}</span>
                {showBadge && (
                  <span
                    className={`font-mono-num inline-flex h-4 min-w-[16px] items-center justify-center rounded-full px-1 text-[9.5px] font-bold ${
                      active
                        ? "bg-white text-[#1348d8]"
                        : "bg-red-500 text-white"
                    }`}
                  >
                    {unreadCount}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* TAB 0: MIX DIBAGIKAN & TERSIMPAN */}
      {activeTab === "posts" && (
        <section className="space-y-4">
          <div className="soft-card flex flex-wrap items-center justify-between gap-3 rounded-[24px] px-5 py-4">
            <div className="flex items-center gap-2">
              <Disc3 className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
              <h3 className="eyebrow-label">Showcase Mix</h3>
            </div>
            <div
              role="tablist"
              aria-label="Filter showcase mix"
              className="relative inline-grid grid-cols-2 rounded-full bg-[#0f172a]/7 p-0.5 text-[11px] font-semibold dark:border dark:border-white/15 dark:bg-white/8"
            >
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
                style={{
                  transform: postsFilter === "saved" ? "translateX(100%)" : "translateX(0%)",
                }}
              />
              {POSTS_FILTER_TABS.map((t) => {
                const active = postsFilter === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setPostsFilter(t.id)}
                    className={`relative z-10 cursor-pointer rounded-full px-3.5 py-1.5 transition-colors duration-200 ${
                      active
                        ? "text-[#111626] dark:text-white"
                        : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
                    }`}
                  >
                    {t.label}
                  </button>
                );
              })}
            </div>
          </div>

          {myPostsLoading ? (
            <div className="soft-card flex items-center justify-center rounded-[28px] py-14 text-xs text-[#4b556b] dark:text-blue-100/75">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
              Memuat mix...
            </div>
          ) : myPosts.length === 0 ? (
            <div className="soft-card rounded-[28px] p-10 text-center">
              <p className="text-sm font-semibold text-[#111626] dark:text-white">
                {postsFilter === "saved"
                  ? "Belum ada mix tersimpan"
                  : "Belum ada mix yang dibagikan"}
              </p>
              <p className="meta-tracked mt-1.5">
                {postsFilter === "saved"
                  ? "Simpan mix favorit dari kreator lain di Explore."
                  : "Buat mix di halaman Home lalu tekan tombol Bagikan di pemutar audio."}
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {myPosts.map((post) => (
                <SharedMixCard
                  key={post.id}
                  post={post}
                  isAuthenticated
                  showOwnerControls={postsFilter === "published"}
                  onOpenAuthor={onOpenCreatorProfile}
                  onToggleLike={(p) => void handleTogglePostLike(p)}
                  onToggleSave={(p) => void handleTogglePostSave(p)}
                  onTryInStudio={onTryPostInStudio}
                  onTogglePin={(p) => void handleTogglePostPin(p)}
                  onToggleVisibility={(p) => void handleTogglePostVisibility(p)}
                  onDelete={(p) => void handleDeletePost(p)}
                  onRequireAuth={() => {}}
                />
              ))}
            </div>
          )}
        </section>
      )}

      {/* TAB 1: KONEKSI (Mutual / Pengikut / Mengikuti) */}
      {activeTab === "connections" && (
        <section className="soft-card rounded-[28px] p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Users className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
              <h3 className="eyebrow-label">Koneksi Sosial</h3>
            </div>

            <div
              role="tablist"
              aria-label="Filter daftar koneksi"
              className="relative inline-grid grid-cols-3 rounded-full bg-[#0f172a]/7 p-0.5 text-[11px] font-semibold dark:border dark:border-white/15 dark:bg-white/8"
            >
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(33.333%-1.33px)] rounded-full bg-white shadow-xs transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] dark:bg-white/20"
                style={{ transform: `translateX(${activeConnIdx * 100}%)` }}
              />
              {CONNECTION_SUBTABS.map((t) => {
                const count =
                  t.id === "mutuals"
                    ? currentUser.mutuals_count
                    : t.id === "followers"
                      ? currentUser.followers_count
                      : currentUser.following_count;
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
                    <span className="font-mono-num text-[10px] opacity-70">
                      {count}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {connLoading ? (
            <div className="flex items-center justify-center py-10 text-xs text-[#4b556b] dark:text-blue-100/75">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
              Memuat koneksi...
            </div>
          ) : connections.length === 0 ? (
            <div className="soft-row rounded-2xl p-9 text-center">
              <p className="text-sm font-semibold text-[#111626] dark:text-white">
                {connTab === "mutuals"
                  ? "Belum ada Mutual"
                  : connTab === "followers"
                    ? "Belum ada Pengikut"
                    : "Belum Mengikuti siapa pun"}
              </p>
              <p className="meta-tracked mt-1.5">
                Buka tab Explore untuk mencari kreator dan mulai saling mengikuti.
              </p>
            </div>
          ) : (
            <div className="space-y-2.5">
              {connections.map((item) => (
                <CreatorListItem
                  key={item.id}
                  creator={item}
                  isAuthenticated
                  busy={busyConnUser === item.username}
                  onOpenCreator={onOpenCreatorProfile}
                  onToggleFollow={(c) => void handleToggleConnectionFollow(c)}
                  onRequireAuth={() => {}}
                  onRemoveFollower={
                    connTab === "followers"
                      ? (c) => void handleRemoveFollower(c)
                      : undefined
                  }
                />
              ))}
            </div>
          )}
        </section>
      )}

      {/* TAB 2: NOTIFIKASI */}
      {activeTab === "notifications" && (
        <section className="soft-card rounded-[28px] p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Bell className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
              <h3 className="eyebrow-label">Notifikasi</h3>
              {unreadCount > 0 && (
                <span className="inline-flex items-center gap-1 text-[10px] font-semibold tracking-[0.12em] text-red-600 uppercase dark:text-red-400">
                  <span className="h-1.5 w-1.5 rounded-full bg-red-500" aria-hidden="true" />
                  {unreadCount} Baru
                </span>
              )}
            </div>

            {unreadCount > 0 && (
              <button
                type="button"
                onClick={onMarkAllNotificationsRead}
                className="inline-flex cursor-pointer items-center gap-1 text-[10.5px] font-semibold tracking-[0.12em] text-[#1348d8] uppercase transition-colors hover:text-[#0f3ab3] dark:text-[#93c5fd] dark:hover:text-white"
              >
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Tandai dibaca</span>
              </button>
            )}
          </div>

          {notifications.length === 0 ? (
            <div className="soft-row rounded-2xl p-9 text-center">
              <p className="text-sm font-semibold text-[#111626] dark:text-white">
                Belum ada notifikasi
              </p>
              <p className="meta-tracked mt-1.5">
                Notifikasi pengikut baru, status mutual, dan aktivitas studio akan muncul di sini.
              </p>
            </div>
          ) : (
            <div className="soft-row divide-y divide-[#0f172a]/8 overflow-hidden rounded-2xl dark:divide-white/10">
              {notifications.map((notif) => {
                const clickable = Boolean(notif.actorUsername);
                return (
                  <div
                    key={notif.id}
                    onClick={() => {
                      if (clickable) onOpenNotification(notif);
                    }}
                    role={clickable ? "button" : undefined}
                    tabIndex={clickable ? 0 : undefined}
                    onKeyDown={(e) => {
                      if (clickable && (e.key === "Enter" || e.key === " ")) {
                        e.preventDefault();
                        onOpenNotification(notif);
                      }
                    }}
                    className={`flex items-start justify-between gap-3 px-4 py-3.5 transition-colors hover:bg-white/45 dark:hover:bg-white/5 ${
                      clickable ? "cursor-pointer" : ""
                    }`}
                  >
                    <div className="flex min-w-0 items-start gap-3">
                      {notif.actorUsername ? (
                        <div className="relative shrink-0">
                          <CreatorAvatar
                            displayName={notif.actorDisplayName || notif.actorUsername}
                            avatarUrl={notif.actorAvatarUrl ?? null}
                            avatarColor={notif.actorAvatarColor ?? "cobalt"}
                            size="sm"
                          />
                          {!notif.read && (
                            <span
                              aria-hidden="true"
                              className="absolute -top-0.5 -right-0.5 h-2.5 w-2.5 rounded-full bg-red-500 ring-2 ring-white dark:ring-[#0c2058]"
                            />
                          )}
                        </div>
                      ) : (
                        <span
                          aria-hidden="true"
                          className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${
                            notif.read
                              ? "bg-[#94a3b8]/45 dark:bg-white/20"
                              : "bg-red-500"
                          }`}
                        />
                      )}
                      <div className="min-w-0">
                        <p className="text-[13px] font-semibold text-[#111626] dark:text-white">
                          {notif.title}
                        </p>
                        <p className="mt-0.5 text-xs text-[#4b556b] dark:text-blue-100/75">
                          {notif.detail}
                        </p>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      <span className="font-mono-num text-[10px] text-[#64708a] dark:text-blue-200/50">
                        {formatNotifTime(notif.createdAt)}
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDismissNotification(notif.id);
                        }}
                        aria-label={`Tutup notifikasi ${notif.title}`}
                        className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[#64708a] transition-colors hover:text-[#111626] dark:text-blue-200/55 dark:hover:text-white"
                      >
                        <X className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      {/* TAB 3: PENGATURAN & ADMIN RBAC */}
      {activeTab === "settings" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Private Account Info */}
            <section className="soft-card rounded-[28px] p-6">
              <div className="mb-4 flex items-center gap-2">
                <Settings className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                <h3 className="eyebrow-label">Informasi Akun Privat</h3>
              </div>
              <dl className="space-y-3 text-sm">
                <div className="soft-row flex items-center justify-between gap-3 rounded-2xl px-4 py-3">
                  <dt className="meta-tracked">Email</dt>
                  <dd className="truncate font-medium text-[#111626] dark:text-white">
                    {currentUser.email}
                  </dd>
                </div>
                <div className="soft-row flex items-center justify-between gap-3 rounded-2xl px-4 py-3">
                  <dt className="meta-tracked">Handle Publik</dt>
                  <dd className="font-mono-num font-medium text-[#1348d8] dark:text-[#93c5fd]">
                    @{currentUser.username}
                  </dd>
                </div>
                <div className="soft-row flex items-center justify-between gap-3 rounded-2xl px-4 py-3">
                  <dt className="meta-tracked">Bergabung</dt>
                  <dd className="font-medium text-[#111626] dark:text-white">
                    {formatJoinedDate(currentUser.created_at)}
                  </dd>
                </div>
              </dl>
              <p className="mt-3 text-[11.5px] text-[#64708a] dark:text-blue-200/55">
                Alamat email hanya terlihat oleh Anda dan administrator, tidak ditampilkan pada profil publik.
              </p>
            </section>

            {/* Change Password */}
            <section className="soft-card rounded-[28px] p-6">
              <div className="mb-4 flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                <h3 className="eyebrow-label">Ganti Password</h3>
              </div>
              <form onSubmit={(e) => void handleChangePassword(e)} className="space-y-3">
                <div>
                  <label htmlFor="pw-current" className="meta-tracked mb-1 block">
                    Password Saat Ini
                  </label>
                  <input
                    id="pw-current"
                    type="password"
                    required
                    value={currentPassword}
                    onChange={(e) => setCurrentPassword(e.target.value)}
                    placeholder="••••••••"
                    className="soft-row w-full rounded-2xl px-4 py-2 text-sm text-[#111626] focus:border-[#1348d8] focus:outline-none dark:text-white"
                  />
                </div>
                <div>
                  <label htmlFor="pw-new" className="meta-tracked mb-1 block">
                    Password Baru (Min. 8 Karakter)
                  </label>
                  <input
                    id="pw-new"
                    type="password"
                    required
                    minLength={8}
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    placeholder="••••••••"
                    className="soft-row w-full rounded-2xl px-4 py-2 text-sm text-[#111626] focus:border-[#1348d8] focus:outline-none dark:text-white"
                  />
                </div>
                <div>
                  <label htmlFor="pw-confirm" className="meta-tracked mb-1 block">
                    Konfirmasi Password Baru
                  </label>
                  <input
                    id="pw-confirm"
                    type="password"
                    required
                    minLength={8}
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="••••••••"
                    className="soft-row w-full rounded-2xl px-4 py-2 text-sm text-[#111626] focus:border-[#1348d8] focus:outline-none dark:text-white"
                  />
                </div>
                <div className="flex justify-end pt-1">
                  <button
                    type="submit"
                    disabled={savingPassword}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[#1348d8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#0f3ab3] disabled:opacity-50 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
                  >
                    {savingPassword && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    <span>Perbarui Password</span>
                  </button>
                </div>
              </form>
            </section>
          </div>

          {/* Admin-Only User Management Panel */}
          {currentUser.role === "admin" && (
            <section className="soft-card rounded-[28px] p-6">
              <div className="mb-4 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Users className="h-4 w-4 text-[#1348d8] dark:text-[#93c5fd]" aria-hidden="true" />
                  <h3 className="eyebrow-label">User Management</h3>
                </div>
              </div>

              {adminLoading ? (
                <div className="flex items-center justify-center py-8 text-xs text-[#4b556b] dark:text-blue-100/75">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#1348d8] dark:text-[#93c5fd]" />
                  Memuat data RBAC...
                </div>
              ) : (
                <>
                  {overview && (
                    <dl className="mb-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <div className="soft-row rounded-2xl p-3.5">
                        <dt className="meta-tracked">Total Akun</dt>
                        <dd className="font-mono-num mt-1 text-xl font-bold text-[#111626] dark:text-white">
                          {overview.total_users}
                        </dd>
                      </div>
                      <div className="soft-row rounded-2xl p-3.5">
                        <dt className="meta-tracked">Akun Aktif</dt>
                        <dd className="font-mono-num mt-1 text-xl font-bold text-[#1348d8] dark:text-[#93c5fd]">
                          {overview.active_users}
                        </dd>
                      </div>
                      <div className="soft-row rounded-2xl p-3.5">
                        <dt className="meta-tracked">Admin Aktif</dt>
                        <dd className="font-mono-num mt-1 text-xl font-bold text-[#111626] dark:text-white">
                          {overview.admin_users}
                        </dd>
                      </div>
                      <div className="soft-row rounded-2xl p-3.5">
                        <dt className="meta-tracked">Total Mix</dt>
                        <dd className="font-mono-num mt-1 text-xl font-bold text-[#111626] dark:text-white">
                          {overview.total_mixes}
                        </dd>
                      </div>
                    </dl>
                  )}

                  <div className="space-y-2.5">
                    {users.map((u) => {
                      const isSelf = u.id === currentUser.id;
                      return (
                        <div
                          key={u.id}
                          className="soft-row flex flex-wrap items-center justify-between gap-3 rounded-2xl px-4 py-3"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <UserCheck
                                className={`h-4 w-4 ${
                                  u.is_active
                                    ? "text-[#1348d8] dark:text-[#93c5fd]"
                                    : "text-[#8b95ab] dark:text-blue-200/35"
                                }`}
                                aria-hidden="true"
                              />
                              <p className="text-sm font-semibold text-[#111626] dark:text-white">
                                {u.display_name}
                                {isSelf ? " (Anda)" : ""}
                              </p>
                              <span className="text-xs text-[#64708a] dark:text-blue-200/55">
                                @{u.username}
                              </span>
                              {!u.is_active && (
                                <span className="rounded-full bg-red-100 px-2 py-0.5 text-[9px] font-semibold tracking-[0.12em] text-red-700 uppercase dark:border dark:border-red-400/35 dark:bg-red-500/20 dark:text-red-200">
                                  Nonaktif
                                </span>
                              )}
                            </div>
                            <p className="meta-tracked mt-0.5">
                              {u.email} · {u.mix_count} Mix · {u.mutuals_count} Mutual
                            </p>
                          </div>

                          <div className="flex items-center gap-2">
                            <select
                              aria-label={`Ubah role untuk ${u.display_name}`}
                              value={u.role}
                              onChange={(e) =>
                                void handleRoleChange(u.id, e.target.value as UserRole)
                              }
                              className="cursor-pointer rounded-full border border-[#0f172a]/12 bg-white/70 px-3 py-1 text-[11px] font-semibold uppercase text-[#111626] focus:border-[#1348d8] focus:outline-none dark:border-white/20 dark:bg-white/10 dark:text-white dark:focus:border-[#93c5fd]"
                            >
                              <option value="user">USER</option>
                              <option value="admin">ADMIN</option>
                            </select>

                            <button
                              type="button"
                              onClick={() => void handleToggleActive(u)}
                              className={`cursor-pointer rounded-full px-3 py-1 text-[10px] font-semibold tracking-[0.1em] uppercase transition-colors ${
                                u.is_active
                                  ? "bg-[#0f172a]/7 text-[#333c52] hover:bg-amber-100 hover:text-amber-800 dark:border dark:border-white/15 dark:bg-white/10 dark:text-blue-100 dark:hover:border-amber-300/40 dark:hover:bg-amber-400/20 dark:hover:text-amber-100"
                                  : "bg-[#1348d8] text-white hover:bg-[#0f3ab3] dark:bg-[#3b82f6] dark:hover:bg-[#2563eb]"
                              }`}
                            >
                              {u.is_active ? "Nonaktifkan" : "Aktifkan"}
                            </button>

                            {!isSelf && (
                              <button
                                type="button"
                                onClick={() => void handleDeleteUser(u)}
                                aria-label={`Hapus pengguna ${u.display_name}`}
                                className="cursor-pointer rounded-full p-1.5 text-[#59647d] transition-colors hover:bg-red-50 hover:text-red-600 dark:text-blue-200/60 dark:hover:bg-red-500/20 dark:hover:text-red-300"
                              >
                                <Trash2 className="h-4 w-4" />
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  );
}
