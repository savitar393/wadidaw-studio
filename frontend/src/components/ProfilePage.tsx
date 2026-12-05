import { useEffect, useState } from "react";
import {
  CheckCircle2,
  Loader2,
  LogOut,
  Shield,
  Trash2,
  UserCheck,
  Users,
} from "lucide-react";
import {
  deleteAdminUser,
  fetchAdminOverview,
  fetchAdminUsers,
  loginUser,
  registerUser,
  setStoredToken,
  updateAdminUser,
} from "../lib/api";
import type {
  AdminOverviewResponse,
  UserPublic,
  UserRole,
} from "../types/api";

interface ProfilePageProps {
  currentUser: UserPublic | null;
  onAuthSuccess: (user: UserPublic) => void;
  onLogout: () => void;
}

const AUTH_VALIDATION_MESSAGES: Record<string, { missing: string; invalid: string }> = {
  "auth-name": {
    missing: "Isi nama tampilan terlebih dahulu.",
    invalid: "Nama tampilan minimal 2 karakter.",
  },
  "auth-email": {
    missing: "Isi email terlebih dahulu.",
    invalid: "Masukkan alamat email yang valid.",
  },
  "auth-password": {
    missing: "Isi password terlebih dahulu.",
    invalid: "Password minimal 8 karakter.",
  },
};

export function ProfilePage({
  currentUser,
  onAuthSuccess,
  onLogout,
}: ProfilePageProps) {
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Admin RBAC panel state
  const [overview, setOverview] = useState<AdminOverviewResponse | null>(null);
  const [users, setUsers] = useState<UserPublic[]>([]);
  const [adminLoading, setAdminLoading] = useState(false);
  const [adminMessage, setAdminMessage] = useState<string | null>(null);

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
  }, [currentUser]);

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
      onAuthSuccess(resp.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Autentikasi gagal.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRoleChange(userId: number, role: UserRole) {
    setError(null);
    setAdminMessage(null);
    try {
      const updated = await updateAdminUser(userId, { role });
      setUsers((prev) => prev.map((u) => (u.id === userId ? updated : u)));
      const ov = await fetchAdminOverview();
      setOverview(ov);
      setAdminMessage(`Role ${updated.display_name} diubah menjadi ${role.toUpperCase()}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal memperbarui role.");
    }
  }

  async function handleToggleActive(user: UserPublic) {
    setError(null);
    setAdminMessage(null);
    try {
      const updated = await updateAdminUser(user.id, {
        is_active: !user.is_active,
      });
      setUsers((prev) => prev.map((u) => (u.id === user.id ? updated : u)));
      const ov = await fetchAdminOverview();
      setOverview(ov);
      setAdminMessage(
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
    setAdminMessage(null);
    try {
      await deleteAdminUser(user.id);
      setUsers((prev) => prev.filter((u) => u.id !== user.id));
      const ov = await fetchAdminOverview();
      setOverview(ov);
      setAdminMessage(`Akun ${user.display_name} dihapus.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Gagal menghapus pengguna.");
    }
  }

  if (!currentUser) {
    return (
      <section className="soft-card mx-auto max-w-md rounded-[28px] p-6 sm:p-7">
        <div className="mb-5 flex items-center justify-between">
          <h2 className="text-lg font-bold text-[#111626] dark:text-white">
            {authMode === "login" ? "Sign in" : "Buat Akun Baru"}
          </h2>

          <div className="inline-flex rounded-full bg-[#0f172a]/7 p-0.5 text-[10px] font-semibold tracking-[0.12em] uppercase dark:border dark:border-white/15 dark:bg-white/8">
            <button
              type="button"
              onClick={() => {
                setAuthMode("login");
                setError(null);
              }}
              className={`cursor-pointer rounded-full px-3 py-1 transition-colors ${
                authMode === "login"
                  ? "bg-white text-[#111626] shadow-xs dark:bg-white/20 dark:text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
              }`}
            >
              Masuk
            </button>
            <button
              type="button"
              onClick={() => {
                setAuthMode("register");
                setError(null);
              }}
              className={`cursor-pointer rounded-full px-3 py-1 transition-colors ${
                authMode === "register"
                  ? "bg-white text-[#111626] shadow-xs dark:bg-white/20 dark:text-white"
                  : "text-[#4b556b] hover:text-[#111626] dark:text-blue-100/70 dark:hover:text-white"
              }`}
            >
              Daftar
            </button>
          </div>
        </div>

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
            if (messages) input.setCustomValidity(input.validity.valueMissing ? messages.missing : messages.invalid);
          }}
          onInput={(event) => {
            if (event.target instanceof HTMLInputElement) event.target.setCustomValidity("");
          }}
          className="space-y-3.5"
        >
          {authMode === "register" && (
            <div>
              <label
                htmlFor="auth-name"
                className="meta-tracked mb-1.5 block"
              >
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
              Email
            </label>
            <input
              id="auth-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="nama@studio.id"
              className="soft-row w-full rounded-2xl px-4 py-2.5 text-sm text-[#111626] placeholder:text-[#6b758c] focus:border-[#1348d8] focus:outline-none focus:ring-2 focus:ring-[#1348d8]/20 dark:text-white dark:placeholder:text-blue-200/45 dark:focus:border-[#93c5fd] dark:focus:ring-[#60a5fa]/30"
            />
          </div>

          <div>
            <label
              htmlFor="auth-password"
              className="meta-tracked mb-1.5 block"
            >
              Password {authMode === "register" ? "(Minimal 8 Karakter)" : ""}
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
            disabled={submitting}
            className="mt-2 flex w-full cursor-pointer items-center justify-center gap-2 rounded-full bg-[#1348d8] px-5 py-3 text-xs font-semibold tracking-[0.1em] text-white uppercase shadow-[0_8px_20px_rgba(19,72,216,0.3)] transition-colors hover:bg-[#0f3ab3] disabled:opacity-50 dark:bg-gradient-to-r dark:from-[#60a5fa] dark:to-[#2563eb] dark:shadow-[0_8px_24px_rgba(59,130,246,0.45)]"
          >
            {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            <span>
              {authMode === "login" ? "Masuk ke Studio" : "Buat Akun"}
            </span>
          </button>
        </form>

      </section>
    );
  }

  const initials = currentUser.display_name
    .split(" ")
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  return (
    <div className="space-y-6">
      {error && (
        <div
          role="alert"
          className="rounded-2xl border border-red-200 bg-white/85 px-4 py-3 text-xs text-red-700 backdrop-blur-md dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
        >
          {error}
        </div>
      )}
      {adminMessage && (
        <div className="flex items-center gap-2 rounded-2xl border border-[#1348d8]/25 bg-white/85 px-4 py-2.5 text-xs text-[#1348d8] backdrop-blur-md dark:border-[#93c5fd]/35 dark:bg-[#3b82f6]/20 dark:text-blue-100">
          <CheckCircle2 className="h-4 w-4 shrink-0 dark:text-[#93c5fd]" aria-hidden="true" />
          <span>{adminMessage}</span>
        </div>
      )}

      {/* User Identity Card */}
      <section className="soft-card rounded-[28px] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <div
              className="art-grain flex h-14 w-14 items-center justify-center rounded-2xl font-bold text-white shadow-md dark:border dark:border-white/25 dark:shadow-[0_8px_24px_rgba(37,99,235,0.45)]"
              style={{
                background:
                  "radial-gradient(circle at 30% 30%, #93c5fd 0%, #2563eb 48%, #1348d8 95%)",
              }}
            >
              {initials}
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h2 className="text-lg font-bold text-[#111626] dark:text-white">
                  {currentUser.display_name}
                </h2>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-semibold tracking-[0.14em] uppercase ${
                    currentUser.role === "admin"
                      ? "bg-[#1348d8] text-white dark:bg-[#3b82f6] dark:shadow-[0_0_12px_rgba(59,130,246,0.5)]"
                      : "bg-[#0f172a]/8 text-[#333c52] dark:border dark:border-white/15 dark:bg-white/10 dark:text-blue-100"
                  }`}
                >
                  <Shield className="h-3 w-3" aria-hidden="true" />
                  {currentUser.role}
                </span>
              </div>
              <p className="meta-tracked mt-1">
                {currentUser.email} · {currentUser.mix_count} Mix Tersimpan
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onLogout}
            className="inline-flex cursor-pointer items-center gap-2 rounded-full border border-[#0f172a]/12 bg-white/65 px-4 py-2 text-xs font-semibold text-[#333c52] transition-colors hover:border-red-300 hover:bg-red-50 hover:text-red-700 dark:border-white/20 dark:bg-white/8 dark:text-blue-50 dark:hover:border-red-400/50 dark:hover:bg-red-500/20 dark:hover:text-red-200"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Keluar</span>
          </button>
        </div>
      </section>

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
                          {!u.is_active && (
                            <span className="rounded-full bg-red-100 px-2 py-0.5 text-[9px] font-semibold tracking-[0.12em] text-red-700 uppercase dark:border dark:border-red-400/35 dark:bg-red-500/20 dark:text-red-200">
                              Nonaktif
                            </span>
                          )}
                        </div>
                        <p className="meta-tracked mt-0.5">
                          {u.email} · {u.mix_count} Mix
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
  );
}
