"""SQLite persistence for WadiDAW Studio users, RBAC roles, and mix history library."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from wadidaw.api.auth import hash_password, verify_password
from wadidaw.data.musdb import ROOT

DEFAULT_DB_PATH = ROOT / "data" / "cache" / "wadidaw_studio.db"
VALID_ROLES = ("user", "admin")
VALID_AVATAR_COLORS = ("cobalt", "indigo", "emerald", "rose", "amber", "violet")
VALID_POST_VISIBILITIES = ("public", "mutuals")
RESERVED_USERNAMES = frozenset({
    "admin", "api", "auth", "explore", "health", "home", "library",
    "login", "me", "mix", "notifications", "profile", "register",
    "settings", "studio", "user", "users",
})
_USERNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_.]*[a-z0-9])?$")


def normalize_username(raw: str) -> str:
    clean = raw.strip().lstrip("@").lower()
    if len(clean) < 3 or len(clean) > 24:
        raise ValueError("Username harus 3–24 karakter.")
    if ".." in clean or not _USERNAME_RE.match(clean):
        raise ValueError("Username hanya boleh huruf kecil, angka, titik, atau garis bawah.")
    if clean in RESERVED_USERNAMES:
        raise ValueError(f"Username '@{clean}' tidak tersedia.")
    return clean


def normalize_style_tags(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tags:
        tag = re.sub(r"\s+", " ", str(raw).strip())
        if not tag:
            continue
        if len(tag) > 24:
            tag = tag[:24].strip()
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(tag)
        if len(cleaned) >= 3:
            break
    return cleaned


class AppDatabase:
    """Thread-safe SQLite store for authentication, RBAC, social profiles, follows, and mix history."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.avatars_dir = self.db_path.parent / "avatars"
        self.avatars_dir.mkdir(parents=True, exist_ok=True)
        self.published_audio_dir = self.db_path.parent / "published_mixes"
        self.published_audio_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mix_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    track_title TEXT NOT NULL,
                    source_mode TEXT NOT NULL,
                    demo_song TEXT,
                    prompt TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    analysis_mode TEXT NOT NULL,
                    analysis_windows_json TEXT NOT NULL,
                    gains_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    is_favorite INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_mix_history_user_created
                    ON mix_history(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS result_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_type TEXT NOT NULL CHECK(target_type IN ('mix', 'split')),
                    target_id TEXT NOT NULL,
                    client_key TEXT NOT NULL,
                    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                    history_id INTEGER REFERENCES mix_history(id) ON DELETE SET NULL,
                    rating INTEGER NOT NULL CHECK(rating IN (-1, 1)),
                    comment TEXT,
                    metadata_json TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(target_type, target_id, client_key)
                );

                CREATE INDEX IF NOT EXISTS idx_result_feedback_target
                    ON result_feedback(target_type, target_id);

                CREATE TABLE IF NOT EXISTS user_follows (
                    follower_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    following_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (follower_id, following_id),
                    CHECK (follower_id != following_id)
                );

                CREATE INDEX IF NOT EXISTS idx_user_follows_following
                    ON user_follows(following_id, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_user_follows_follower
                    ON user_follows(follower_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recipient_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    actor_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL CHECK(kind IN ('follow', 'mutual', 'like', 'save', 'system')),
                    title TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    actor_username TEXT,
                    post_id INTEGER,
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_notifications_recipient
                    ON notifications(recipient_id, is_read, created_at DESC);

                CREATE TABLE IF NOT EXISTS shared_mixes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    history_id INTEGER REFERENCES mix_history(id) ON DELETE SET NULL,
                    title TEXT NOT NULL,
                    caption TEXT NOT NULL DEFAULT '',
                    visibility TEXT NOT NULL DEFAULT 'public' CHECK(visibility IN ('public', 'mutuals')),
                    prompt TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    gains_json TEXT NOT NULL,
                    enable_eq INTEGER NOT NULL DEFAULT 0,
                    eq_model_used TEXT,
                    eq_json TEXT,
                    enable_pan INTEGER NOT NULL DEFAULT 0,
                    pan_model_id TEXT,
                    pan_mode TEXT NOT NULL DEFAULT 'prompt_only',
                    pans_json TEXT,
                    widths_json TEXT,
                    peaks_json TEXT NOT NULL DEFAULT '[]',
                    duration_sec REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    mix_audio_file TEXT NOT NULL,
                    orig_audio_file TEXT NOT NULL,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_shared_mixes_user_created
                    ON shared_mixes(user_id, is_pinned DESC, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_shared_mixes_created
                    ON shared_mixes(created_at DESC);

                CREATE TABLE IF NOT EXISTS shared_mix_likes (
                    post_id INTEGER NOT NULL REFERENCES shared_mixes(id) ON DELETE CASCADE,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (post_id, user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_shared_mix_likes_user
                    ON shared_mix_likes(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS shared_mix_saves (
                    post_id INTEGER NOT NULL REFERENCES shared_mixes(id) ON DELETE CASCADE,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (post_id, user_id)
                );

                CREATE INDEX IF NOT EXISTS idx_shared_mix_saves_user
                    ON shared_mix_saves(user_id, created_at DESC);
                """
            )
            # Migrate older notifications table to allow like/save kinds + post_id column.
            notif_ddl_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'notifications'"
            ).fetchone()
            notif_ddl = str(notif_ddl_row["sql"]) if notif_ddl_row and notif_ddl_row["sql"] else ""
            if "'like'" not in notif_ddl:
                conn.executescript(
                    """
                    CREATE TABLE notifications_v2 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recipient_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        actor_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                        kind TEXT NOT NULL CHECK(kind IN ('follow', 'mutual', 'like', 'save', 'system')),
                        title TEXT NOT NULL,
                        detail TEXT NOT NULL,
                        actor_username TEXT,
                        post_id INTEGER,
                        is_read INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL
                    );
                    INSERT INTO notifications_v2 (
                        id, recipient_id, actor_id, kind, title, detail, actor_username, is_read, created_at
                    )
                    SELECT id, recipient_id, actor_id, kind, title, detail, actor_username, is_read, created_at
                    FROM notifications;
                    DROP TABLE notifications;
                    ALTER TABLE notifications_v2 RENAME TO notifications;
                    CREATE INDEX IF NOT EXISTS idx_notifications_recipient
                        ON notifications(recipient_id, is_read, created_at DESC);
                    """
                )
            # Migrate existing users table with social profile columns.
            user_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "username" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN username TEXT")
            if "bio" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN bio TEXT NOT NULL DEFAULT ''")
            if "style_tags_json" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN style_tags_json TEXT NOT NULL DEFAULT '[]'")
            if "avatar_path" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN avatar_path TEXT")
            if "avatar_color" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN avatar_color TEXT NOT NULL DEFAULT 'cobalt'")
            if "updated_at" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN updated_at REAL")

            # Backfill missing usernames for existing accounts before adding unique index.
            missing_rows = conn.execute(
                "SELECT id, display_name, email, created_at FROM users WHERE username IS NULL OR TRIM(username) = ''"
            ).fetchall()
            for mrow in missing_rows:
                uname = self._generate_unique_username(
                    conn, str(mrow["display_name"]), str(mrow["email"])
                )
                conn.execute(
                    "UPDATE users SET username = ?, updated_at = COALESCE(updated_at, ?) WHERE id = ?",
                    (uname, float(mrow["created_at"]), int(mrow["id"])),
                )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username)"
            )

            # Add mix settings to existing libraries.
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(mix_history)").fetchall()
            }
            if "enable_eq" not in existing_cols:
                conn.execute("ALTER TABLE mix_history ADD COLUMN enable_eq INTEGER NOT NULL DEFAULT 0")
            if "eq_model_used" not in existing_cols:
                conn.execute("ALTER TABLE mix_history ADD COLUMN eq_model_used TEXT")
            if "eq_json" not in existing_cols:
                conn.execute("ALTER TABLE mix_history ADD COLUMN eq_json TEXT")
            if "pan_settings_json" not in existing_cols:
                conn.execute("ALTER TABLE mix_history ADD COLUMN pan_settings_json TEXT")
            if "is_favorite" not in existing_cols:
                conn.execute("ALTER TABLE mix_history ADD COLUMN is_favorite INTEGER NOT NULL DEFAULT 0")
            if "feedback_rating" not in existing_cols:
                conn.execute("ALTER TABLE mix_history ADD COLUMN feedback_rating INTEGER")

    @staticmethod
    def _slug_candidate(display_name: str, email: str) -> str:
        raw = display_name.strip().lower()
        slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
        if len(slug) < 3:
            local = email.split("@", 1)[0].lower()
            slug = re.sub(r"[^a-z0-9]+", "_", local).strip("_")
        slug = re.sub(r"_+", "_", slug)[:18].strip("_.")
        if len(slug) < 3:
            slug = (slug + "studio")[:6]
        if slug in RESERVED_USERNAMES:
            slug = f"{slug}_studio"[:18]
        return slug

    @classmethod
    def _generate_unique_username(cls, conn: sqlite3.Connection, display_name: str, email: str) -> str:
        base = cls._slug_candidate(display_name, email)
        candidate = base
        suffix = 2
        while True:
            if candidate not in RESERVED_USERNAMES:
                exists = conn.execute(
                    "SELECT 1 FROM users WHERE username = ?", (candidate,)
                ).fetchone()
                if exists is None:
                    return candidate
            trim = max(3, 24 - len(str(suffix)))
            candidate = f"{base[:trim].rstrip('_.')}{suffix}"
            suffix += 1

    @staticmethod
    def _parse_style_tags(raw: Any) -> list[str]:
        if not raw:
            return []
        try:
            parsed = json.loads(str(raw))
            if isinstance(parsed, list):
                return [str(x) for x in parsed[:3] if isinstance(x, str) and x.strip()]
        except Exception:
            pass
        return []

    @staticmethod
    def _avatar_url_for(row: sqlite3.Row) -> str | None:
        keys = set(row.keys())
        avatar_path = row["avatar_path"] if "avatar_path" in keys else None
        username = row["username"] if "username" in keys else None
        if not avatar_path or not username:
            return None
        ver = row["updated_at"] if ("updated_at" in keys and row["updated_at"]) else row["created_at"]
        return f"/api/users/{username}/avatar?v={int(float(ver))}"

    @classmethod
    def _social_counts(cls, conn: sqlite3.Connection, user_id: int) -> dict[str, int]:
        uid = int(user_id)
        mix_count = int(
            conn.execute("SELECT COUNT(*) FROM mix_history WHERE user_id = ?", (uid,)).fetchone()[0]
        )
        shared_mix_count = int(
            conn.execute("SELECT COUNT(*) FROM shared_mixes WHERE user_id = ?", (uid,)).fetchone()[0]
        )
        followers_count = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM user_follows f
                JOIN users u ON u.id = f.follower_id AND u.is_active = 1
                WHERE f.following_id = ?
                """,
                (uid,),
            ).fetchone()[0]
        )
        following_count = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM user_follows f
                JOIN users u ON u.id = f.following_id AND u.is_active = 1
                WHERE f.follower_id = ?
                """,
                (uid,),
            ).fetchone()[0]
        )
        mutuals_count = int(
            conn.execute(
                """
                SELECT COUNT(*) FROM user_follows f1
                JOIN user_follows f2
                  ON f1.follower_id = f2.following_id AND f1.following_id = f2.follower_id
                JOIN users u ON u.id = f1.following_id AND u.is_active = 1
                WHERE f1.follower_id = ?
                """,
                (uid,),
            ).fetchone()[0]
        )
        return {
            "mix_count": mix_count,
            "shared_mix_count": shared_mix_count,
            "followers_count": followers_count,
            "following_count": following_count,
            "mutuals_count": mutuals_count,
        }

    @classmethod
    def _row_to_user(
        cls,
        row: sqlite3.Row,
        *,
        mix_count: int = 0,
        shared_mix_count: int = 0,
        followers_count: int = 0,
        following_count: int = 0,
        mutuals_count: int = 0,
    ) -> dict[str, Any]:
        keys = set(row.keys())
        color = str(row["avatar_color"]) if "avatar_color" in keys and row["avatar_color"] else "cobalt"
        if color not in VALID_AVATAR_COLORS:
            color = "cobalt"
        return {
            "id": int(row["id"]),
            "email": str(row["email"]),
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "bio": str(row["bio"]) if "bio" in keys and row["bio"] is not None else "",
            "style_tags": cls._parse_style_tags(row["style_tags_json"] if "style_tags_json" in keys else None),
            "avatar_url": cls._avatar_url_for(row),
            "avatar_color": color,
            "role": str(row["role"]),
            "is_active": bool(row["is_active"]),
            "created_at": float(row["created_at"]),
            "mix_count": int(mix_count),
            "shared_mix_count": int(shared_mix_count),
            "followers_count": int(followers_count),
            "following_count": int(following_count),
            "mutuals_count": int(mutuals_count),
        }

    @classmethod
    def _row_to_creator(
        cls,
        row: sqlite3.Row,
        *,
        counts: dict[str, int],
        viewer_id: int | None,
        is_following: bool,
        is_followed_by: bool,
    ) -> dict[str, Any]:
        keys = set(row.keys())
        uid = int(row["id"])
        color = str(row["avatar_color"]) if "avatar_color" in keys and row["avatar_color"] else "cobalt"
        if color not in VALID_AVATAR_COLORS:
            color = "cobalt"
        is_self = viewer_id is not None and int(viewer_id) == uid
        following_flag = False if is_self else bool(is_following)
        followed_by_flag = False if is_self else bool(is_followed_by)
        return {
            "id": uid,
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "bio": str(row["bio"]) if "bio" in keys and row["bio"] is not None else "",
            "style_tags": cls._parse_style_tags(row["style_tags_json"] if "style_tags_json" in keys else None),
            "avatar_url": cls._avatar_url_for(row),
            "avatar_color": color,
            "is_admin": str(row["role"]) == "admin",
            "created_at": float(row["created_at"]),
            "mix_count": int(counts["mix_count"]),
            "shared_mix_count": int(counts.get("shared_mix_count", 0)),
            "followers_count": int(counts["followers_count"]),
            "following_count": int(counts["following_count"]),
            "mutuals_count": int(counts["mutuals_count"]),
            "is_following": following_flag,
            "is_followed_by": followed_by_flag,
            "is_mutual": following_flag and followed_by_flag,
            "is_self": is_self,
        }

    def register_user(self, *, email: str, display_name: str, password: str) -> dict[str, Any]:
        norm_email = email.strip().lower()
        clean_name = display_name.strip()
        if "@" not in norm_email or "." not in norm_email.split("@")[-1]:
            raise ValueError("Format email tidak valid.")
        if len(clean_name) < 2:
            raise ValueError("Nama tampilan minimal 2 karakter.")
        if len(password) < 8:
            raise ValueError("Password minimal 8 karakter.")

        pw_hash = hash_password(password)
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (norm_email,)).fetchone()
            if existing is not None:
                raise ValueError("Email sudah terdaftar.")
            total_users = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            assigned_role = "admin" if total_users == 0 else "user"
            username = self._generate_unique_username(conn, clean_name, norm_email)
            cur = conn.execute(
                """
                INSERT INTO users (
                    email, username, display_name, bio, style_tags_json,
                    avatar_color, password_hash, role, is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, '', '[]', 'cobalt', ?, ?, 1, ?, ?)
                """,
                (norm_email, username, clean_name, pw_hash, assigned_role, now, now),
            )
            user_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            assert row is not None
            return self._row_to_user(row)

    def authenticate(self, *, email: str, password: str) -> dict[str, Any]:
        identifier = email.strip()
        with self._lock, self._connect() as conn:
            if "@" in identifier and not identifier.startswith("@"):
                row = conn.execute(
                    "SELECT * FROM users WHERE email = ?", (identifier.lower(),)
                ).fetchone()
            else:
                uname = identifier.lstrip("@").lower()
                row = conn.execute(
                    "SELECT * FROM users WHERE username = ?", (uname,)
                ).fetchone()
            if row is None or not verify_password(password, str(row["password_hash"])):
                raise ValueError("Email/username atau password salah.")
            if not bool(row["is_active"]):
                raise PermissionError("Akun ini dinonaktifkan oleh administrator.")
            counts = self._social_counts(conn, int(row["id"]))
            return self._row_to_user(row, **counts)

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                return None
            counts = self._social_counts(conn, int(user_id))
            return self._row_to_user(row, **counts)

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY created_at ASC").fetchall()
            return [self._row_to_user(r, **self._social_counts(conn, int(r["id"]))) for r in rows]

    def update_profile(
        self,
        user_id: int,
        *,
        display_name: str | None = None,
        username: str | None = None,
        bio: str | None = None,
        style_tags: list[str] | None = None,
        avatar_color: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                raise KeyError("Pengguna tidak ditemukan.")

            next_name = str(row["display_name"])
            if display_name is not None:
                clean_name = display_name.strip()
                if len(clean_name) < 2 or len(clean_name) > 60:
                    raise ValueError("Nama tampilan harus 2–60 karakter.")
                next_name = clean_name

            next_username = str(row["username"])
            if username is not None:
                norm_uname = normalize_username(username)
                conflict = conn.execute(
                    "SELECT id FROM users WHERE username = ? AND id != ?",
                    (norm_uname, int(user_id)),
                ).fetchone()
                if conflict is not None:
                    raise ValueError(f"Username '@{norm_uname}' sudah digunakan.")
                next_username = norm_uname

            next_bio = str(row["bio"]) if row["bio"] is not None else ""
            if bio is not None:
                clean_bio = bio.strip()
                if len(clean_bio) > 160:
                    raise ValueError("Bio maksimal 160 karakter.")
                next_bio = clean_bio

            next_tags_json = str(row["style_tags_json"] or "[]")
            if style_tags is not None:
                next_tags_json = json.dumps(normalize_style_tags(style_tags))

            next_color = str(row["avatar_color"] or "cobalt")
            if avatar_color is not None:
                if avatar_color not in VALID_AVATAR_COLORS:
                    raise ValueError(f"Warna avatar tidak valid: '{avatar_color}'.")
                next_color = avatar_color

            now = time.time()
            conn.execute(
                """
                UPDATE users
                SET display_name = ?, username = ?, bio = ?, style_tags_json = ?,
                    avatar_color = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_name, next_username, next_bio, next_tags_json, next_color, now, int(user_id)),
            )
            if next_username != str(row["username"]):
                conn.execute(
                    "UPDATE notifications SET actor_username = ? WHERE actor_id = ?",
                    (next_username, int(user_id)),
                )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            assert updated is not None
            return self._row_to_user(updated, **self._social_counts(conn, int(user_id)))

    def set_user_avatar(self, user_id: int, avatar_filename: str | None) -> dict[str, Any]:
        old_filename: str | None = None
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT avatar_path FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                raise KeyError("Pengguna tidak ditemukan.")
            old_filename = str(row["avatar_path"]) if row["avatar_path"] else None
            conn.execute(
                "UPDATE users SET avatar_path = ?, updated_at = ? WHERE id = ?",
                (avatar_filename, now, int(user_id)),
            )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            assert updated is not None
            result = self._row_to_user(updated, **self._social_counts(conn, int(user_id)))
        if old_filename and old_filename != avatar_filename:
            old_path = self.avatars_dir / Path(old_filename).name
            if old_path.is_file():
                old_path.unlink(missing_ok=True)
        return result

    def get_user_avatar_path(self, username: str) -> Path | None:
        uname = username.strip().lstrip("@").lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT avatar_path FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if row is None or not row["avatar_path"]:
                return None
            candidate = self.avatars_dir / Path(str(row["avatar_path"])).name
            return candidate if candidate.is_file() else None

    def change_password(self, user_id: int, *, current_password: str, new_password: str) -> None:
        if len(new_password) < 8:
            raise ValueError("Password baru minimal 8 karakter.")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                raise KeyError("Pengguna tidak ditemukan.")
            if not verify_password(current_password, str(row["password_hash"])):
                raise ValueError("Password saat ini tidak sesuai.")
            conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (hash_password(new_password), time.time(), int(user_id)),
            )

    def _build_creator_dict(
        self, conn: sqlite3.Connection, row: sqlite3.Row, viewer_id: int | None
    ) -> dict[str, Any]:
        uid = int(row["id"])
        counts = self._social_counts(conn, uid)
        is_following = False
        is_followed_by = False
        if viewer_id is not None and int(viewer_id) != uid:
            is_following = (
                conn.execute(
                    "SELECT 1 FROM user_follows WHERE follower_id = ? AND following_id = ?",
                    (int(viewer_id), uid),
                ).fetchone()
                is not None
            )
            is_followed_by = (
                conn.execute(
                    "SELECT 1 FROM user_follows WHERE follower_id = ? AND following_id = ?",
                    (uid, int(viewer_id)),
                ).fetchone()
                is not None
            )
        return self._row_to_creator(
            row,
            counts=counts,
            viewer_id=viewer_id,
            is_following=is_following,
            is_followed_by=is_followed_by,
        )

    def get_creator_profile(self, username: str, *, viewer_id: int | None = None) -> dict[str, Any]:
        uname = username.strip().lstrip("@").lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Kreator '@{uname}' tidak ditemukan.")
            return self._build_creator_dict(conn, row, viewer_id)

    def list_creators(
        self,
        *,
        viewer_id: int | None = None,
        query: str = "",
        scope: str = "all",
        limit: int = 60,
    ) -> list[dict[str, Any]]:
        q = query.strip().lstrip("@").casefold()
        with self._lock, self._connect() as conn:
            if scope == "mutuals":
                if viewer_id is None:
                    return []
                rows = conn.execute(
                    """
                    SELECT u.* FROM users u
                    JOIN user_follows f1 ON f1.following_id = u.id AND f1.follower_id = ?
                    JOIN user_follows f2 ON f2.follower_id = u.id AND f2.following_id = ?
                    WHERE u.is_active = 1
                    ORDER BY f1.created_at DESC
                    """,
                    (int(viewer_id), int(viewer_id)),
                ).fetchall()
            elif scope == "following":
                if viewer_id is None:
                    return []
                rows = conn.execute(
                    """
                    SELECT u.* FROM users u
                    JOIN user_follows f ON f.following_id = u.id AND f.follower_id = ?
                    WHERE u.is_active = 1
                    ORDER BY f.created_at DESC
                    """,
                    (int(viewer_id),),
                ).fetchall()
            elif scope == "followers":
                if viewer_id is None:
                    return []
                rows = conn.execute(
                    """
                    SELECT u.* FROM users u
                    JOIN user_follows f ON f.follower_id = u.id AND f.following_id = ?
                    WHERE u.is_active = 1
                    ORDER BY f.created_at DESC
                    """,
                    (int(viewer_id),),
                ).fetchall()
            else:
                if viewer_id is not None and not q:
                    rows = conn.execute(
                        "SELECT * FROM users WHERE is_active = 1 AND id != ? ORDER BY created_at DESC",
                        (int(viewer_id),),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM users WHERE is_active = 1 ORDER BY created_at DESC"
                    ).fetchall()

            results: list[dict[str, Any]] = []
            for row in rows:
                if q:
                    haystack = " ".join(
                        [
                            str(row["username"]),
                            str(row["display_name"]),
                            str(row["bio"] or ""),
                            " ".join(self._parse_style_tags(row["style_tags_json"])),
                        ]
                    ).casefold()
                    if q not in haystack:
                        continue
                results.append(self._build_creator_dict(conn, row, viewer_id))
                if len(results) >= limit:
                    break
            return results

    def list_user_connections(
        self,
        username: str,
        *,
        kind: str,
        viewer_id: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if kind not in ("mutuals", "followers", "following"):
            raise ValueError(f"Jenis koneksi tidak valid: '{kind}'.")
        uname = username.strip().lstrip("@").lower()
        with self._lock, self._connect() as conn:
            target = conn.execute(
                "SELECT id FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if target is None:
                raise KeyError(f"Kreator '@{uname}' tidak ditemukan.")
            tid = int(target["id"])
            if kind == "mutuals":
                rows = conn.execute(
                    """
                    SELECT u.* FROM users u
                    JOIN user_follows f1 ON f1.following_id = u.id AND f1.follower_id = ?
                    JOIN user_follows f2 ON f2.follower_id = u.id AND f2.following_id = ?
                    WHERE u.is_active = 1
                    ORDER BY f1.created_at DESC
                    LIMIT ?
                    """,
                    (tid, tid, int(limit)),
                ).fetchall()
            elif kind == "followers":
                rows = conn.execute(
                    """
                    SELECT u.* FROM users u
                    JOIN user_follows f ON f.follower_id = u.id AND f.following_id = ?
                    WHERE u.is_active = 1
                    ORDER BY f.created_at DESC
                    LIMIT ?
                    """,
                    (tid, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT u.* FROM users u
                    JOIN user_follows f ON f.following_id = u.id AND f.follower_id = ?
                    WHERE u.is_active = 1
                    ORDER BY f.created_at DESC
                    LIMIT ?
                    """,
                    (tid, int(limit)),
                ).fetchall()
            return [self._build_creator_dict(conn, r, viewer_id) for r in rows]

    def follow_user(self, follower_id: int, target_username: str) -> dict[str, Any]:
        uname = target_username.strip().lstrip("@").lower()
        now = time.time()
        with self._lock, self._connect() as conn:
            target = conn.execute(
                "SELECT * FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if target is None:
                raise KeyError(f"Kreator '@{uname}' tidak ditemukan.")
            tid = int(target["id"])
            if tid == int(follower_id):
                raise ValueError("Anda tidak dapat mengikuti akun sendiri.")

            actor = conn.execute("SELECT * FROM users WHERE id = ?", (int(follower_id),)).fetchone()
            assert actor is not None

            cur = conn.execute(
                "INSERT OR IGNORE INTO user_follows (follower_id, following_id, created_at) VALUES (?, ?, ?)",
                (int(follower_id), tid, now),
            )
            if cur.rowcount > 0:
                reciprocal = (
                    conn.execute(
                        "SELECT 1 FROM user_follows WHERE follower_id = ? AND following_id = ?",
                        (tid, int(follower_id)),
                    ).fetchone()
                    is not None
                )
                actor_name = str(actor["display_name"])
                actor_uname = str(actor["username"])
                kind = "mutual" if reciprocal else "follow"
                title = "Mutual Baru!" if reciprocal else "Pengikut Baru"
                detail = (
                    f"{actor_name} (@{actor_uname}) mengikuti balik. Kalian sekarang saling Mutual."
                    if reciprocal
                    else f"{actor_name} (@{actor_uname}) mulai mengikutimu."
                )
                # Dedupe unread follow/mutual notifications from the same actor
                conn.execute(
                    "DELETE FROM notifications WHERE recipient_id = ? AND actor_id = ? AND kind IN ('follow', 'mutual') AND is_read = 0",
                    (tid, int(follower_id)),
                )
                conn.execute(
                    """
                    INSERT INTO notifications (
                        recipient_id, actor_id, kind, title, detail, actor_username, is_read, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (tid, int(follower_id), kind, title, detail, actor_uname, now),
                )
            return self._build_creator_dict(conn, target, follower_id)

    def unfollow_user(self, follower_id: int, target_username: str) -> dict[str, Any]:
        uname = target_username.strip().lstrip("@").lower()
        with self._lock, self._connect() as conn:
            target = conn.execute(
                "SELECT * FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if target is None:
                raise KeyError(f"Kreator '@{uname}' tidak ditemukan.")
            conn.execute(
                "DELETE FROM user_follows WHERE follower_id = ? AND following_id = ?",
                (int(follower_id), int(target["id"])),
            )
            return self._build_creator_dict(conn, target, follower_id)

    def remove_follower(self, user_id: int, follower_username: str) -> dict[str, Any]:
        uname = follower_username.strip().lstrip("@").lower()
        with self._lock, self._connect() as conn:
            follower = conn.execute(
                "SELECT * FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if follower is None:
                raise KeyError(f"Kreator '@{uname}' tidak ditemukan.")
            conn.execute(
                "DELETE FROM user_follows WHERE follower_id = ? AND following_id = ?",
                (int(follower["id"]), int(user_id)),
            )
            return self._build_creator_dict(conn, follower, user_id)

    def list_notifications(self, user_id: int, *, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT n.*,
                       a.username AS live_actor_username,
                       a.display_name AS live_actor_display_name,
                       a.avatar_path AS live_actor_avatar_path,
                       a.avatar_color AS live_actor_avatar_color,
                       a.updated_at AS live_actor_updated_at,
                       a.created_at AS live_actor_created_at
                FROM notifications n
                LEFT JOIN users a ON a.id = n.actor_id AND a.is_active = 1
                WHERE n.recipient_id = ?
                ORDER BY n.created_at DESC
                LIMIT ?
                """,
                (int(user_id), int(limit)),
            ).fetchall()
            items: list[dict[str, Any]] = []
            for r in rows:
                live_uname = r["live_actor_username"] or r["actor_username"]
                avatar_url: str | None = None
                if r["live_actor_avatar_path"] and live_uname:
                    ver = r["live_actor_updated_at"] or r["live_actor_created_at"] or r["created_at"]
                    avatar_url = f"/api/users/{live_uname}/avatar?v={int(float(ver))}"
                color = str(r["live_actor_avatar_color"] or "cobalt")
                if color not in VALID_AVATAR_COLORS:
                    color = "cobalt"
                items.append({
                    "id": int(r["id"]),
                    "kind": str(r["kind"]),
                    "title": str(r["title"]),
                    "detail": str(r["detail"]),
                    "actor_username": str(live_uname) if live_uname else None,
                    "actor_display_name": str(r["live_actor_display_name"]) if r["live_actor_display_name"] else None,
                    "actor_avatar_url": avatar_url,
                    "actor_avatar_color": color,
                    "post_id": int(r["post_id"]) if ("post_id" in r.keys() and r["post_id"] is not None) else None,
                    "is_read": bool(r["is_read"]),
                    "created_at": float(r["created_at"]),
                })
            return items

    # --- Shared Mixes (Explore Feed, Profile Showcase, Likes & Saves) ---------

    def _is_mutual_pair(self, conn: sqlite3.Connection, user_a: int, user_b: int) -> bool:
        if int(user_a) == int(user_b):
            return True
        row = conn.execute(
            """
            SELECT 1
            FROM user_follows f1
            JOIN user_follows f2
              ON f1.follower_id = f2.following_id AND f1.following_id = f2.follower_id
            WHERE f1.follower_id = ? AND f1.following_id = ?
            """,
            (int(user_a), int(user_b)),
        ).fetchone()
        return row is not None

    def _can_view_post(self, conn: sqlite3.Connection, post_row: sqlite3.Row, viewer_id: int | None) -> bool:
        author_id = int(post_row["user_id"])
        if viewer_id is not None and int(viewer_id) == author_id:
            return True
        if str(post_row["visibility"]) == "public":
            return True
        if viewer_id is None:
            return False
        return self._is_mutual_pair(conn, int(viewer_id), author_id)

    def _build_shared_mix_dict(
        self, conn: sqlite3.Connection, row: sqlite3.Row, viewer_id: int | None
    ) -> dict[str, Any]:
        post_id = int(row["id"])
        author_id = int(row["user_id"])
        author_row = conn.execute("SELECT * FROM users WHERE id = ?", (author_id,)).fetchone()
        assert author_row is not None

        is_self = viewer_id is not None and int(viewer_id) == author_id
        is_following = False
        is_followed_by = False
        if viewer_id is not None and not is_self:
            is_following = (
                conn.execute(
                    "SELECT 1 FROM user_follows WHERE follower_id = ? AND following_id = ?",
                    (int(viewer_id), author_id),
                ).fetchone()
                is not None
            )
            is_followed_by = (
                conn.execute(
                    "SELECT 1 FROM user_follows WHERE follower_id = ? AND following_id = ?",
                    (author_id, int(viewer_id)),
                ).fetchone()
                is not None
            )

        color = str(author_row["avatar_color"] or "cobalt")
        if color not in VALID_AVATAR_COLORS:
            color = "cobalt"
        author = {
            "id": author_id,
            "username": str(author_row["username"]),
            "display_name": str(author_row["display_name"]),
            "avatar_url": self._avatar_url_for(author_row),
            "avatar_color": color,
            "is_admin": str(author_row["role"]) == "admin",
            "is_following": is_following,
            "is_followed_by": is_followed_by,
            "is_mutual": is_following and is_followed_by,
            "is_self": is_self,
        }

        likes_count = int(
            conn.execute("SELECT COUNT(*) FROM shared_mix_likes WHERE post_id = ?", (post_id,)).fetchone()[0]
        )
        saves_count = int(
            conn.execute("SELECT COUNT(*) FROM shared_mix_saves WHERE post_id = ?", (post_id,)).fetchone()[0]
        )
        is_liked = (
            viewer_id is not None
            and conn.execute(
                "SELECT 1 FROM shared_mix_likes WHERE post_id = ? AND user_id = ?",
                (post_id, int(viewer_id)),
            ).fetchone()
            is not None
        )
        is_saved = (
            viewer_id is not None
            and conn.execute(
                "SELECT 1 FROM shared_mix_saves WHERE post_id = ? AND user_id = ?",
                (post_id, int(viewer_id)),
            ).fetchone()
            is not None
        )
        peaks: list[float] = []
        try:
            raw_peaks = json.loads(str(row["peaks_json"] or "[]"))
            if isinstance(raw_peaks, list):
                peaks = [float(x) for x in raw_peaks[:64]]
        except Exception:
            peaks = []

        return {
            "id": post_id,
            "author": author,
            "title": str(row["title"]),
            "caption": str(row["caption"] or ""),
            "visibility": str(row["visibility"]),
            "prompt": str(row["prompt"]),
            "model_used": str(row["model_used"]),
            "gains_db": json.loads(row["gains_json"]),
            "enable_eq": bool(row["enable_eq"]),
            "eq_model_used": row["eq_model_used"],
            "eq_db": json.loads(row["eq_json"]) if row["eq_json"] else None,
            "enable_pan": bool(row["enable_pan"]),
            "pan_model_id": row["pan_model_id"],
            "pan_mode": str(row["pan_mode"] or "prompt_only"),
            "pans": json.loads(row["pans_json"]) if row["pans_json"] else None,
            "widths": json.loads(row["widths_json"]) if row["widths_json"] else None,
            "peaks": peaks,
            "duration_sec": float(row["duration_sec"]),
            "sample_rate": int(row["sample_rate"]),
            "mixed_audio_url": f"/api/explore/posts/{post_id}/audio?variant=mixed",
            "original_audio_url": f"/api/explore/posts/{post_id}/audio?variant=original",
            "likes_count": likes_count,
            "saves_count": saves_count,
            "is_liked": is_liked,
            "is_saved": is_saved,
            "is_pinned": bool(row["is_pinned"]),
            "is_owner": is_self,
            "created_at": float(row["created_at"]),
        }

    def create_shared_mix(
        self,
        *,
        user_id: int,
        title: str,
        caption: str,
        visibility: str,
        prompt: str,
        model_used: str,
        gains_db: dict[str, float],
        enable_eq: bool,
        eq_model_used: str | None,
        eq_db: dict[str, dict[str, float]] | None,
        enable_pan: bool,
        pan_model_id: str | None,
        pan_mode: str,
        pans: dict[str, float] | None,
        widths: dict[str, float] | None,
        peaks: list[float],
        duration_sec: float,
        sample_rate: int,
        mix_audio_file: str,
        orig_audio_file: str,
        history_id: int | None = None,
    ) -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title or len(clean_title) > 100:
            raise ValueError("Judul mix harus 1–100 karakter.")
        clean_caption = caption.strip()
        if len(clean_caption) > 280:
            raise ValueError("Catatan maksimal 280 karakter.")
        if visibility not in VALID_POST_VISIBILITIES:
            raise ValueError(f"Visibilitas tidak valid: '{visibility}'.")
        now = time.time()
        with self._lock, self._connect() as conn:
            valid_history_id: int | None = None
            if history_id is not None:
                owned = conn.execute(
                    "SELECT id FROM mix_history WHERE id = ? AND user_id = ?",
                    (int(history_id), int(user_id)),
                ).fetchone()
                if owned is not None:
                    valid_history_id = int(owned["id"])
            cur = conn.execute(
                """
                INSERT INTO shared_mixes (
                    user_id, history_id, title, caption, visibility, prompt, model_used,
                    gains_json, enable_eq, eq_model_used, eq_json,
                    enable_pan, pan_model_id, pan_mode, pans_json, widths_json,
                    peaks_json, duration_sec, sample_rate, mix_audio_file, orig_audio_file,
                    is_pinned, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    int(user_id),
                    valid_history_id,
                    clean_title,
                    clean_caption,
                    visibility,
                    prompt.strip(),
                    model_used,
                    json.dumps(gains_db),
                    1 if enable_eq else 0,
                    eq_model_used,
                    json.dumps(eq_db) if eq_db is not None else None,
                    1 if enable_pan else 0,
                    pan_model_id,
                    pan_mode,
                    json.dumps(pans) if pans is not None else None,
                    json.dumps(widths) if widths is not None else None,
                    json.dumps([round(float(p), 3) for p in peaks[:64]]),
                    float(duration_sec),
                    int(sample_rate),
                    Path(mix_audio_file).name,
                    Path(orig_audio_file).name,
                    now,
                    now,
                ),
            )
            post_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM shared_mixes WHERE id = ?", (post_id,)).fetchone()
            assert row is not None
            return self._build_shared_mix_dict(conn, row, viewer_id=int(user_id))

    def get_shared_mix(self, post_id: int, *, viewer_id: int | None = None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.* FROM shared_mixes s
                JOIN users u ON u.id = s.user_id AND u.is_active = 1
                WHERE s.id = ?
                """,
                (int(post_id),),
            ).fetchone()
            if row is None:
                raise KeyError("Postingan mix tidak ditemukan.")
            if not self._can_view_post(conn, row, viewer_id):
                raise PermissionError("Mix ini hanya dapat dilihat oleh Mutual kreator.")
            return self._build_shared_mix_dict(conn, row, viewer_id=viewer_id)

    def get_shared_mix_audio_path(
        self, post_id: int, *, variant: str, viewer_id: int | None = None
    ) -> Path:
        if variant not in ("mixed", "original"):
            raise ValueError(f"Varian audio tidak valid: '{variant}'.")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.* FROM shared_mixes s
                JOIN users u ON u.id = s.user_id AND u.is_active = 1
                WHERE s.id = ?
                """,
                (int(post_id),),
            ).fetchone()
            if row is None:
                raise KeyError("Postingan mix tidak ditemukan.")
            if not self._can_view_post(conn, row, viewer_id):
                raise PermissionError("Mix ini hanya dapat diputar oleh Mutual kreator.")
            filename = str(row["mix_audio_file"] if variant == "mixed" else row["orig_audio_file"])
            candidate = self.published_audio_dir / Path(filename).name
            if not candidate.is_file():
                raise KeyError("Berkas audio preview tidak ditemukan.")
            return candidate

    def list_feed(
        self,
        *,
        viewer_id: int | None = None,
        tab: str = "for_you",
        query: str = "",
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        q = query.strip().lstrip("@").casefold()
        with self._lock, self._connect() as conn:
            if tab == "following":
                if viewer_id is None:
                    return []
                rows = conn.execute(
                    """
                    SELECT s.*, u.username AS author_uname, u.display_name AS author_name, u.style_tags_json AS author_tags
                    FROM shared_mixes s
                    JOIN users u ON u.id = s.user_id AND u.is_active = 1
                    WHERE s.user_id IN (SELECT following_id FROM user_follows WHERE follower_id = ?)
                       OR s.user_id = ?
                    ORDER BY s.created_at DESC
                    """,
                    (int(viewer_id), int(viewer_id)),
                ).fetchall()
            elif tab == "saved":
                if viewer_id is None:
                    return []
                rows = conn.execute(
                    """
                    SELECT s.*, u.username AS author_uname, u.display_name AS author_name, u.style_tags_json AS author_tags
                    FROM shared_mix_saves sv
                    JOIN shared_mixes s ON s.id = sv.post_id
                    JOIN users u ON u.id = s.user_id AND u.is_active = 1
                    WHERE sv.user_id = ?
                    ORDER BY sv.created_at DESC
                    """,
                    (int(viewer_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.*, u.username AS author_uname, u.display_name AS author_name, u.style_tags_json AS author_tags
                    FROM shared_mixes s
                    JOIN users u ON u.id = s.user_id AND u.is_active = 1
                    ORDER BY s.created_at DESC
                    """
                ).fetchall()

            results: list[dict[str, Any]] = []
            for r in rows:
                if not self._can_view_post(conn, r, viewer_id):
                    continue
                if q:
                    haystack = " ".join(
                        [
                            str(r["title"]),
                            str(r["caption"] or ""),
                            str(r["prompt"]),
                            str(r["author_uname"]),
                            str(r["author_name"]),
                            " ".join(self._parse_style_tags(r["author_tags"])),
                        ]
                    ).casefold()
                    if q not in haystack:
                        continue
                results.append(self._build_shared_mix_dict(conn, r, viewer_id=viewer_id))
                if len(results) >= limit:
                    break
            return results

    def list_user_shared_mixes(
        self, username: str, *, kind: str = "published", viewer_id: int | None = None, limit: int = 40
    ) -> list[dict[str, Any]]:
        if kind not in ("published", "liked"):
            raise ValueError(f"Jenis daftar mix tidak valid: '{kind}'.")
        uname = username.strip().lstrip("@").lower()
        with self._lock, self._connect() as conn:
            target = conn.execute(
                "SELECT id FROM users WHERE username = ? AND is_active = 1", (uname,)
            ).fetchone()
            if target is None:
                raise KeyError(f"Kreator '@{uname}' tidak ditemukan.")
            tid = int(target["id"])
            if kind == "liked":
                rows = conn.execute(
                    """
                    SELECT s.* FROM shared_mix_likes lk
                    JOIN shared_mixes s ON s.id = lk.post_id
                    JOIN users u ON u.id = s.user_id AND u.is_active = 1
                    WHERE lk.user_id = ?
                    ORDER BY lk.created_at DESC
                    """,
                    (tid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.* FROM shared_mixes s
                    WHERE s.user_id = ?
                    ORDER BY s.is_pinned DESC, s.created_at DESC
                    """,
                    (tid,),
                ).fetchall()

            results: list[dict[str, Any]] = []
            for r in rows:
                if not self._can_view_post(conn, r, viewer_id):
                    continue
                results.append(self._build_shared_mix_dict(conn, r, viewer_id=viewer_id))
                if len(results) >= limit:
                    break
            return results

    def update_shared_mix(
        self,
        post_id: int,
        *,
        user_id: int,
        title: str | None = None,
        caption: str | None = None,
        visibility: str | None = None,
        is_pinned: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM shared_mixes WHERE id = ?", (int(post_id),)).fetchone()
            if row is None:
                raise KeyError("Postingan mix tidak ditemukan.")
            if int(row["user_id"]) != int(user_id):
                raise PermissionError("Hanya pemilik mix yang dapat mengubah postingan ini.")

            next_title = str(row["title"])
            if title is not None:
                clean_title = title.strip()
                if not clean_title or len(clean_title) > 100:
                    raise ValueError("Judul mix harus 1–100 karakter.")
                next_title = clean_title

            next_caption = str(row["caption"] or "")
            if caption is not None:
                clean_caption = caption.strip()
                if len(clean_caption) > 280:
                    raise ValueError("Catatan maksimal 280 karakter.")
                next_caption = clean_caption

            next_vis = str(row["visibility"])
            if visibility is not None:
                if visibility not in VALID_POST_VISIBILITIES:
                    raise ValueError(f"Visibilitas tidak valid: '{visibility}'.")
                next_vis = visibility

            next_pinned = int(row["is_pinned"])
            if is_pinned is not None:
                next_pinned = 1 if is_pinned else 0
                if next_pinned == 1:
                    conn.execute(
                        "UPDATE shared_mixes SET is_pinned = 0 WHERE user_id = ? AND id != ?",
                        (int(user_id), int(post_id)),
                    )

            conn.execute(
                """
                UPDATE shared_mixes
                SET title = ?, caption = ?, visibility = ?, is_pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_title, next_caption, next_vis, next_pinned, time.time(), int(post_id)),
            )
            updated = conn.execute("SELECT * FROM shared_mixes WHERE id = ?", (int(post_id),)).fetchone()
            assert updated is not None
            return self._build_shared_mix_dict(conn, updated, viewer_id=int(user_id))

    def delete_shared_mix(self, post_id: int, *, requester_id: int, is_admin: bool) -> None:
        files_to_remove: list[str] = []
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, mix_audio_file, orig_audio_file FROM shared_mixes WHERE id = ?",
                (int(post_id),),
            ).fetchone()
            if row is None:
                raise KeyError("Postingan mix tidak ditemukan.")
            if not is_admin and int(row["user_id"]) != int(requester_id):
                raise PermissionError("Anda tidak memiliki izin menghapus postingan ini.")
            files_to_remove = [str(row["mix_audio_file"]), str(row["orig_audio_file"])]
            conn.execute("DELETE FROM shared_mixes WHERE id = ?", (int(post_id),))
        for fname in files_to_remove:
            p = self.published_audio_dir / Path(fname).name
            if p.is_file():
                p.unlink(missing_ok=True)

    def toggle_post_like(self, post_id: int, *, user_id: int, active: bool) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.* FROM shared_mixes s
                JOIN users u ON u.id = s.user_id AND u.is_active = 1
                WHERE s.id = ?
                """,
                (int(post_id),),
            ).fetchone()
            if row is None:
                raise KeyError("Postingan mix tidak ditemukan.")
            if not self._can_view_post(conn, row, int(user_id)):
                raise PermissionError("Mix ini hanya dapat diakses oleh Mutual kreator.")
            if active:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO shared_mix_likes (post_id, user_id, created_at) VALUES (?, ?, ?)",
                    (int(post_id), int(user_id), now),
                )
                author_id = int(row["user_id"])
                if cur.rowcount > 0 and author_id != int(user_id):
                    actor = conn.execute("SELECT display_name, username FROM users WHERE id = ?", (int(user_id),)).fetchone()
                    if actor is not None:
                        conn.execute(
                            "DELETE FROM notifications WHERE recipient_id = ? AND actor_id = ? AND kind = 'like' AND post_id = ? AND is_read = 0",
                            (author_id, int(user_id), int(post_id)),
                        )
                        conn.execute(
                            """
                            INSERT INTO notifications (
                                recipient_id, actor_id, kind, title, detail, actor_username, post_id, is_read, created_at
                            )
                            VALUES (?, ?, 'like', 'Mix Disukai', ?, ?, ?, 0, ?)
                            """,
                            (
                                author_id,
                                int(user_id),
                                f"{actor['display_name']} (@{actor['username']}) menyukai mix \"{row['title']}\".",
                                str(actor["username"]),
                                int(post_id),
                                now,
                            ),
                        )
            else:
                conn.execute(
                    "DELETE FROM shared_mix_likes WHERE post_id = ? AND user_id = ?",
                    (int(post_id), int(user_id)),
                )
            return self._build_shared_mix_dict(conn, row, viewer_id=int(user_id))

    def toggle_post_save(self, post_id: int, *, user_id: int, active: bool) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.* FROM shared_mixes s
                JOIN users u ON u.id = s.user_id AND u.is_active = 1
                WHERE s.id = ?
                """,
                (int(post_id),),
            ).fetchone()
            if row is None:
                raise KeyError("Postingan mix tidak ditemukan.")
            if not self._can_view_post(conn, row, int(user_id)):
                raise PermissionError("Mix ini hanya dapat diakses oleh Mutual kreator.")
            if active:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO shared_mix_saves (post_id, user_id, created_at) VALUES (?, ?, ?)",
                    (int(post_id), int(user_id), now),
                )
                author_id = int(row["user_id"])
                if cur.rowcount > 0 and author_id != int(user_id):
                    actor = conn.execute("SELECT display_name, username FROM users WHERE id = ?", (int(user_id),)).fetchone()
                    if actor is not None:
                        conn.execute(
                            "DELETE FROM notifications WHERE recipient_id = ? AND actor_id = ? AND kind = 'save' AND post_id = ? AND is_read = 0",
                            (author_id, int(user_id), int(post_id)),
                        )
                        conn.execute(
                            """
                            INSERT INTO notifications (
                                recipient_id, actor_id, kind, title, detail, actor_username, post_id, is_read, created_at
                            )
                            VALUES (?, ?, 'save', 'Mix Difavoritkan', ?, ?, ?, 0, ?)
                            """,
                            (
                                author_id,
                                int(user_id),
                                f"{actor['display_name']} (@{actor['username']}) menyimpan mix \"{row['title']}\".",
                                str(actor["username"]),
                                int(post_id),
                                now,
                            ),
                        )
            else:
                conn.execute(
                    "DELETE FROM shared_mix_saves WHERE post_id = ? AND user_id = ?",
                    (int(post_id), int(user_id)),
                )
            return self._build_shared_mix_dict(conn, row, viewer_id=int(user_id))

    def mark_notifications_read(self, user_id: int, notification_id: int | None = None) -> int:
        with self._lock, self._connect() as conn:
            if notification_id is not None:
                cur = conn.execute(
                    "UPDATE notifications SET is_read = 1 WHERE id = ? AND recipient_id = ?",
                    (int(notification_id), int(user_id)),
                )
            else:
                cur = conn.execute(
                    "UPDATE notifications SET is_read = 1 WHERE recipient_id = ? AND is_read = 0",
                    (int(user_id),),
                )
            return int(cur.rowcount)

    def delete_notification(self, user_id: int, notification_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM notifications WHERE id = ? AND recipient_id = ?",
                (int(notification_id), int(user_id)),
            )

    def update_user_rbac(
        self,
        user_id: int,
        *,
        role: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any]:
        if role is not None and role not in VALID_ROLES:
            raise ValueError(f"Role tidak valid: '{role}'.")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                raise KeyError(f"Pengguna #{user_id} tidak ditemukan.")

            next_role = role if role is not None else str(row["role"])
            next_active = bool(is_active) if is_active is not None else bool(row["is_active"])

            # Guard: never leave zero active admins
            was_active_admin = str(row["role"]) == "admin" and bool(row["is_active"])
            will_be_active_admin = next_role == "admin" and next_active
            if was_active_admin and not will_be_active_admin:
                active_admins = int(
                    conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0]
                )
                if active_admins <= 1:
                    raise ValueError("Minimal harus tersisa satu akun admin aktif.")

            conn.execute(
                "UPDATE users SET role = ?, is_active = ? WHERE id = ?",
                (next_role, 1 if next_active else 0, int(user_id)),
            )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            assert updated is not None
            return self._row_to_user(updated, **self._social_counts(conn, int(user_id)))

    def delete_user(self, user_id: int) -> None:
        avatar_to_remove: str | None = None
        audio_files_to_remove: list[str] = []
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                raise KeyError(f"Pengguna #{user_id} tidak ditemukan.")
            if str(row["role"]) == "admin" and bool(row["is_active"]):
                active_admins = int(
                    conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0]
                )
                if active_admins <= 1:
                    raise ValueError("Tidak dapat menghapus satu-satunya admin aktif.")
            if row["avatar_path"]:
                avatar_to_remove = str(row["avatar_path"])
            post_rows = conn.execute(
                "SELECT mix_audio_file, orig_audio_file FROM shared_mixes WHERE user_id = ?",
                (int(user_id),),
            ).fetchall()
            for pr in post_rows:
                audio_files_to_remove.extend([str(pr["mix_audio_file"]), str(pr["orig_audio_file"])])
            conn.execute("DELETE FROM users WHERE id = ?", (int(user_id),))
        if avatar_to_remove:
            old_path = self.avatars_dir / Path(avatar_to_remove).name
            if old_path.is_file():
                old_path.unlink(missing_ok=True)
        for fname in audio_files_to_remove:
            p = self.published_audio_dir / Path(fname).name
            if p.is_file():
                p.unlink(missing_ok=True)

    def record_mix(
        self,
        *,
        user_id: int,
        track_title: str,
        source_mode: str,
        demo_song: str | None,
        prompt: str,
        model_id: str,
        model_used: str,
        analysis_mode: str,
        analysis_windows_sec: list[float],
        gains_db: dict[str, float],
        metrics: dict[str, Any],
        duration_sec: float,
        latency_ms: float,
        enable_eq: bool = False,
        eq_model_used: str | None = None,
        eq_db: dict[str, dict[str, float]] | None = None,
        pan_model_id: str | None = None,
        pan_mode: str = "prompt_only",
        pans: dict[str, float] | None = None,
        widths: dict[str, float] | None = None,
        is_favorite: bool = False,
    ) -> dict[str, Any]:
        now = time.time()
        pan_settings: dict[str, Any] | None = None
        if pan_model_id or pans is not None or widths is not None:
            pan_settings = {"pan_model_id": pan_model_id, "pan_mode": pan_mode}
            if pans is not None:
                pan_settings["pans"] = pans
            if widths is not None:
                pan_settings["widths"] = widths
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mix_history (
                    user_id, track_title, source_mode, demo_song, prompt,
                    model_id, model_used, analysis_mode, analysis_windows_json,
                    gains_json, metrics_json, duration_sec, latency_ms, created_at,
                    enable_eq, eq_model_used, eq_json, pan_settings_json, is_favorite
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(user_id),
                    track_title,
                    source_mode,
                    demo_song,
                    prompt,
                    model_id,
                    model_used,
                    analysis_mode,
                    json.dumps(analysis_windows_sec),
                    json.dumps(gains_db),
                    json.dumps(metrics),
                    float(duration_sec),
                    float(latency_ms),
                    now,
                    1 if enable_eq else 0,
                    eq_model_used,
                    json.dumps(eq_db) if eq_db is not None else None,
                    json.dumps(pan_settings) if pan_settings else None,
                    int(is_favorite),
                ),
            )
            return self._get_history_item(conn, int(cur.lastrowid))

    def _get_history_item(self, conn: sqlite3.Connection, item_id: int) -> dict[str, Any]:
        row = conn.execute(
            """
            SELECT m.*, u.display_name AS owner_name, u.email AS owner_email
            FROM mix_history m
            JOIN users u ON u.id = m.user_id
            WHERE m.id = ?
            """,
            (item_id,),
        ).fetchone()
        if row is None:
            raise KeyError("Riwayat mix tidak ditemukan.")
        return self._row_to_history(row)

    def set_mix_favorite(self, item_id: int, *, user_id: int, is_favorite: bool) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            updated = conn.execute(
                "UPDATE mix_history SET is_favorite = ? WHERE id = ? AND user_id = ?",
                (int(is_favorite), item_id, user_id),
            )
            if not updated.rowcount:
                raise KeyError("Riwayat mix tidak ditemukan.")
            return self._get_history_item(conn, item_id)

    def set_result_feedback(
        self,
        *,
        target_type: str,
        target_id: str,
        rating: int,
        user_id: int | None = None,
        client_id: str | None = None,
        history_id: int | None = None,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if target_type not in ("mix", "split"):
            raise ValueError(f"Target feedback tidak valid: '{target_type}'.")
        if rating not in (-1, 0, 1):
            raise ValueError("Rating feedback harus -1, 0, atau 1.")
        clean_target = target_id.strip()
        if not clean_target:
            raise ValueError("Target ID feedback tidak boleh kosong.")
        if user_id is not None:
            client_key = f"user:{int(user_id)}"
        else:
            clean_client = (client_id or "anonymous").strip()[:64] or "anonymous"
            client_key = f"guest:{clean_client}"
        now = time.time()
        clean_comment = comment.strip() if isinstance(comment, str) and comment.strip() else None
        meta_json = json.dumps(metadata) if metadata is not None else None

        with self._lock, self._connect() as conn:
            valid_history_id: int | None = None
            if target_type == "mix" and history_id is not None and user_id is not None:
                owned = conn.execute(
                    "SELECT id FROM mix_history WHERE id = ? AND user_id = ?",
                    (int(history_id), int(user_id)),
                ).fetchone()
                if owned is not None:
                    valid_history_id = int(owned["id"])

            if rating == 0:
                conn.execute(
                    "DELETE FROM result_feedback WHERE target_type = ? AND target_id = ? AND client_key = ?",
                    (target_type, clean_target, client_key),
                )
                if valid_history_id is not None:
                    conn.execute(
                        "UPDATE mix_history SET feedback_rating = NULL WHERE id = ? AND user_id = ?",
                        (valid_history_id, int(user_id)),
                    )
            else:
                conn.execute(
                    """
                    INSERT INTO result_feedback (
                        target_type, target_id, client_key, user_id, history_id,
                        rating, comment, metadata_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(target_type, target_id, client_key) DO UPDATE SET
                        user_id = COALESCE(excluded.user_id, result_feedback.user_id),
                        history_id = COALESCE(excluded.history_id, result_feedback.history_id),
                        rating = excluded.rating,
                        comment = COALESCE(excluded.comment, result_feedback.comment),
                        metadata_json = COALESCE(excluded.metadata_json, result_feedback.metadata_json),
                        updated_at = excluded.updated_at
                    """,
                    (
                        target_type,
                        clean_target,
                        client_key,
                        int(user_id) if user_id is not None else None,
                        valid_history_id,
                        int(rating),
                        clean_comment,
                        meta_json,
                        now,
                        now,
                    ),
                )
                if valid_history_id is not None:
                    conn.execute(
                        "UPDATE mix_history SET feedback_rating = ? WHERE id = ? AND user_id = ?",
                        (int(rating), valid_history_id, int(user_id)),
                    )

        return {
            "target_type": target_type,
            "target_id": clean_target,
            "rating": int(rating),
            "history_id": valid_history_id,
            "updated_at": now,
        }

    @staticmethod
    def _row_to_history(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        eq_raw = row["eq_json"] if "eq_json" in keys else None
        pan_raw = row["pan_settings_json"] if "pan_settings_json" in keys else None
        pan = json.loads(pan_raw) if pan_raw else {}
        return {
            "id": int(row["id"]),
            "user_id": int(row["user_id"]),
            "owner_name": str(row["owner_name"]),
            "owner_email": str(row["owner_email"]),
            "track_title": str(row["track_title"]),
            "source_mode": str(row["source_mode"]),
            "demo_song": row["demo_song"],
            "prompt": str(row["prompt"]),
            "model_id": str(row["model_id"]),
            "model_used": str(row["model_used"]),
            "analysis_mode": str(row["analysis_mode"]),
            "analysis_windows_sec": json.loads(row["analysis_windows_json"]),
            "gains_db": json.loads(row["gains_json"]),
            "enable_eq": bool(row["enable_eq"]) if "enable_eq" in keys else False,
            "eq_model_used": row["eq_model_used"] if "eq_model_used" in keys else None,
            "eq_db": json.loads(eq_raw) if eq_raw else None,
            "pan_model_id": pan.get("pan_model_id"),
            "pan_mode": pan.get("pan_mode", "prompt_only"),
            "pans": pan.get("pans"),
            "widths": pan.get("widths"),
            "is_favorite": bool(row["is_favorite"]),
            "feedback_rating": (
                int(row["feedback_rating"])
                if ("feedback_rating" in keys and row["feedback_rating"] in (-1, 1))
                else None
            ),
            "metrics": json.loads(row["metrics_json"]),
            "duration_sec": float(row["duration_sec"]),
            "latency_ms": float(row["latency_ms"]),
            "created_at": float(row["created_at"]),
        }

    def list_mix_history(
        self, *, user_id: int | None = None, favorites_only: bool = False, limit: int = 100
    ) -> list[dict[str, Any]]:
        filters = []
        params = []
        if user_id is not None:
            filters.append("m.user_id = ?")
            params.append(user_id)
        if favorites_only:
            filters.append("m.is_favorite = 1")
        where = "WHERE " + " AND ".join(filters) if filters else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT m.*, u.display_name AS owner_name, u.email AS owner_email
                FROM mix_history m
                JOIN users u ON u.id = m.user_id
                {where}
                ORDER BY m.created_at DESC
                LIMIT ?
                """,
                (*params, limit),
            ).fetchall()
            return [self._row_to_history(r) for r in rows]

    def delete_mix_history(self, item_id: int, *, requester_id: int, is_admin: bool) -> None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT user_id FROM mix_history WHERE id = ?", (int(item_id),)).fetchone()
            if row is None:
                raise KeyError(f"Riwayat mix #{item_id} tidak ditemukan.")
            if not is_admin and int(row["user_id"]) != int(requester_id):
                raise PermissionError("Anda tidak memiliki izin menghapus riwayat milik pengguna lain.")
            conn.execute("DELETE FROM mix_history WHERE id = ?", (int(item_id),))

    def get_admin_overview(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            total_users = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            active_users = int(conn.execute("SELECT COUNT(*) FROM users WHERE is_active = 1").fetchone()[0])
            admin_users = int(
                conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0]
            )
            total_mixes = int(conn.execute("SELECT COUNT(*) FROM mix_history").fetchone()[0])
            model_rows = conn.execute(
                "SELECT model_used, COUNT(*) AS cnt FROM mix_history GROUP BY model_used ORDER BY cnt DESC"
            ).fetchall()
            return {
                "total_users": total_users,
                "active_users": active_users,
                "admin_users": admin_users,
                "total_mixes": total_mixes,
                "mixes_by_model": {str(r["model_used"]): int(r["cnt"]) for r in model_rows},
            }
