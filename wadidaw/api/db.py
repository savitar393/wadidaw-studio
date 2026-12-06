"""SQLite persistence for WadiDAW Studio users, RBAC roles, and mix history library."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from wadidaw.api.auth import hash_password, verify_password
from wadidaw.data.musdb import ROOT

DEFAULT_DB_PATH = ROOT / "data" / "cache" / "wadidaw_studio.db"
VALID_ROLES = ("user", "admin")


class AppDatabase:
    """Thread-safe SQLite store for authentication, RBAC management, and mix history."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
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
                """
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

    @staticmethod
    def _row_to_user(row: sqlite3.Row, mix_count: int = 0) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "email": str(row["email"]),
            "display_name": str(row["display_name"]),
            "role": str(row["role"]),
            "is_active": bool(row["is_active"]),
            "created_at": float(row["created_at"]),
            "mix_count": int(mix_count),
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
            cur = conn.execute(
                """
                INSERT INTO users (email, display_name, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (norm_email, clean_name, pw_hash, assigned_role, now),
            )
            user_id = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            assert row is not None
            return self._row_to_user(row, mix_count=0)

    def authenticate(self, *, email: str, password: str) -> dict[str, Any]:
        norm_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (norm_email,)).fetchone()
            if row is None or not verify_password(password, str(row["password_hash"])):
                raise ValueError("Email atau password salah.")
            if not bool(row["is_active"]):
                raise PermissionError("Akun ini dinonaktifkan oleh administrator.")
            mix_count = int(
                conn.execute("SELECT COUNT(*) FROM mix_history WHERE user_id = ?", (int(row["id"]),)).fetchone()[0]
            )
            return self._row_to_user(row, mix_count=mix_count)

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            if row is None:
                return None
            mix_count = int(
                conn.execute("SELECT COUNT(*) FROM mix_history WHERE user_id = ?", (int(user_id),)).fetchone()[0]
            )
            return self._row_to_user(row, mix_count=mix_count)

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT u.*, COUNT(m.id) AS mix_count
                FROM users u
                LEFT JOIN mix_history m ON m.user_id = u.id
                GROUP BY u.id
                ORDER BY u.created_at ASC
                """
            ).fetchall()
            return [self._row_to_user(r, mix_count=int(r["mix_count"])) for r in rows]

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
            mix_count = int(
                conn.execute("SELECT COUNT(*) FROM mix_history WHERE user_id = ?", (int(user_id),)).fetchone()[0]
            )
            return self._row_to_user(updated, mix_count=mix_count)

    def delete_user(self, user_id: int) -> None:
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
            conn.execute("DELETE FROM users WHERE id = ?", (int(user_id),))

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
