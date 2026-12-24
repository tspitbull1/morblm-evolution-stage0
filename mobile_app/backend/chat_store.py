"""Thread-safe SQLite chat, message, and attachment store with Ukrainian-calibrated context-% tracking.

Designed with zero external dependencies (pure Python stdlib ``sqlite3``) so it runs
effortlessly inside Android Termux (Galaxy S26 Ultra 12GB) as well as desktop Linux.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CONTEXT_PROFILE = "mobile_lapa_4k"
DEFAULT_CHAT_TITLE = "Новий чат"

CONTEXT_PROFILES: dict[str, dict[str, Any]] = {
    "mobile_lapa_4k": {
        "id": "mobile_lapa_4k",
        "label": "Mobile Lapa 12B (4K)",
        "max_tokens": 4096,
        "chars_per_token_uk": 3.8,
        "chars_per_token_en": 3.9,
        "system_overhead_tokens": 140,
        "description": "S26 Ultra 12GB — Lapa LLM 12B IQ3_XS (український токенізатор ~3.8 симв/ток)",
    },
    "mobile_gemma4b_16k": {
        "id": "mobile_gemma4b_16k",
        "label": "Mobile Gemma 3 4B (16K)",
        "max_tokens": 16384,
        "chars_per_token_uk": 2.6,
        "chars_per_token_en": 3.8,
        "system_overhead_tokens": 180,
        "description": "S26 Ultra 12GB — Gemma 3 4B Q4_K_M (швидкий 16K контекст, стандартний BPE)",
    },
    "desktop_lapa_32k": {
        "id": "desktop_lapa_32k",
        "label": "Desktop Lapa 12B (32K)",
        "max_tokens": 32768,
        "chars_per_token_uk": 3.8,
        "chars_per_token_en": 3.9,
        "system_overhead_tokens": 180,
        "description": "Fasolka 32GB — Lapa LLM 12B Q4_K_M (повний 32K контекст)",
    },
    "morblm_native_256": {
        "id": "morblm_native_256",
        "label": "MorbLM Native Tier-0 (256)",
        "max_tokens": 256,
        "chars_per_token_uk": 2.6,
        "chars_per_token_en": 3.6,
        "system_overhead_tokens": 24,
        "description": "Вбудований Tier-0 MorbLM v0.4b (ультралегкий режим без зовнішнього LLM)",
    },
    "custom": {
        "id": "custom",
        "label": "Custom Context",
        "max_tokens": 4096,
        "chars_per_token_uk": 3.2,
        "chars_per_token_en": 3.8,
        "system_overhead_tokens": 140,
        "description": "Користувацький ліміт контекстного вікна",
    },
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def resolve_context_profile(
    context_profile: str | None = None,
    max_context_tokens: int | None = None,
) -> tuple[str, int]:
    """Validate and resolve ``(context_profile, max_context_tokens)``."""
    prof = (context_profile or DEFAULT_CONTEXT_PROFILE).strip()
    if prof not in CONTEXT_PROFILES:
        if max_context_tokens is not None:
            prof = "custom"
        else:
            prof = DEFAULT_CONTEXT_PROFILE
    spec = CONTEXT_PROFILES[prof]
    if max_context_tokens is not None:
        max_tok = max(64, int(max_context_tokens))
    else:
        max_tok = int(spec["max_tokens"])
    return prof, max_tok


def estimate_tokens(text: str, profile: str = DEFAULT_CONTEXT_PROFILE) -> int:
    """Estimate token count calibrated for Ukrainian vs English across Lapa & standard BPE tokenizers.

    - Lapa Ukrainian tokenizer: ~3.8 chars/token for Cyrillic Ukrainian text.
    - Standard BPE (Gemma/Qwen/MorbLM native): ~2.6 chars/token for Cyrillic Ukrainian text,
      ~3.8 chars/token for Latin/English text.
    """
    if not text:
        return 0
    spec = CONTEXT_PROFILES.get(profile) or CONTEXT_PROFILES[DEFAULT_CONTEXT_PROFILE]
    uk_rate = float(spec["chars_per_token_uk"])
    en_rate = float(spec["chars_per_token_en"])

    total_chars = len(text)
    cyr_chars = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    cyr_ratio = cyr_chars / total_chars if total_chars > 0 else 0.0
    chars_per_tok = uk_rate * cyr_ratio + en_rate * (1.0 - cyr_ratio)
    return max(1, math.ceil(total_chars / max(1.0, chars_per_tok)))


def compute_context_usage(
    messages: list[dict[str, Any]],
    profile: str = DEFAULT_CONTEXT_PROFILE,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Compute context window usage percentage, warning level, and new-chat recommendation."""
    prof, resolved_max = resolve_context_profile(profile, max_tokens)
    spec = CONTEXT_PROFILES.get(prof, CONTEXT_PROFILES[DEFAULT_CONTEXT_PROFILE])

    # System prompt overhead (scaled safely for tiny custom/native contexts)
    sys_overhead = min(int(spec["system_overhead_tokens"]), max(8, resolved_max // 8))
    used = sys_overhead

    att_fixed_overhead = min(48, max(8, resolved_max // 32))
    for msg in messages:
        # Per-message role/turn delimiter overhead
        used += 6
        content = msg.get("content") or ""
        used += estimate_tokens(str(content), prof)

        attachments = msg.get("attachments") or []
        if isinstance(attachments, list):
            for att in attachments:
                used += att_fixed_overhead
                if isinstance(att, dict):
                    att_text = " ".join(
                        str(att.get(k, ""))
                        for k in ("filename", "summary")
                        if att.get(k)
                    ).strip()
                    if att_text:
                        used += estimate_tokens(att_text, prof)

    percent = round((used / float(resolved_max)) * 100.0, 1)
    remaining = max(0, resolved_max - used)
    if percent >= 90.0:
        level = "critical"
    elif percent >= 70.0:
        level = "warning"
    else:
        level = "ok"

    return {
        "used_tokens": int(used),
        "max_tokens": int(resolved_max),
        "percent": float(percent),
        "remaining_tokens": int(remaining),
        "level": level,
        "recommend_new_chat": bool(percent >= 85.0),
    }


def derive_chat_title(text: str, fallback: str = DEFAULT_CHAT_TITLE, max_len: int = 48) -> str:
    """Create a clean concise chat title from the first user message."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return fallback
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


class ChatStore:
    """Thread-safe SQLite store for MorbLM Mobile AI chats, messages, and file attachments."""

    def __init__(self, db_path: str | Path, uploads_dir: str | Path):
        self.db_path = Path(db_path)
        self.uploads_dir = Path(uploads_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                context_profile TEXT NOT NULL DEFAULT 'mobile_lapa_4k',
                max_context_tokens INTEGER NOT NULL DEFAULT 4096,
                auto_titled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'auto',
                route TEXT NOT NULL DEFAULT '',
                latency_ms REAL NOT NULL DEFAULT 0.0,
                meta_json TEXT NOT NULL DEFAULT '{}',
                attachments_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                chat_id TEXT NULL REFERENCES chats(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                mime_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                kind TEXT NOT NULL DEFAULT 'other',
                size_bytes INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL DEFAULT '',
                suggested_actions_json TEXT NOT NULL DEFAULT '[]',
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_chat_seq ON messages(chat_id, seq);
            CREATE INDEX IF NOT EXISTS idx_attachments_chat ON attachments(chat_id);
            CREATE INDEX IF NOT EXISTS idx_chats_updated ON chats(updated_at DESC);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Internal serialization helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        try:
            meta = json.loads(row["meta_json"] or "{}")
        except json.JSONDecodeError:
            meta = {}
        try:
            attachments = json.loads(row["attachments_json"] or "[]")
        except json.JSONDecodeError:
            attachments = []

        msg: dict[str, Any] = {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "mode": row["mode"],
            "route": row["route"],
            "latency_ms": float(row["latency_ms"]),
            "meta": meta,
            "attachments": attachments,
            "created_at": row["created_at"],
        }
        # Surface common assistant metadata fields at top level as convenience aliases
        if "citations" in meta:
            msg["citations"] = meta["citations"]
        if "legal_warnings" in meta:
            msg["legal_warnings"] = meta["legal_warnings"]
        if meta.get("download_url"):
            msg["download_url"] = meta["download_url"]
        return msg

    @staticmethod
    def _row_to_attachment(row: sqlite3.Row, include_path: bool = False) -> dict[str, Any]:
        try:
            suggested = json.loads(row["suggested_actions_json"] or "[]")
        except json.JSONDecodeError:
            suggested = []
        try:
            meta = json.loads(row["meta_json"] or "{}")
        except json.JSONDecodeError:
            meta = {}

        att: dict[str, Any] = {
            "id": row["id"],
            "chat_id": row["chat_id"],
            "filename": row["filename"],
            "mime_type": row["mime_type"],
            "kind": row["kind"],
            "size_bytes": int(row["size_bytes"]),
            "summary": row["summary"],
            "suggested_actions": suggested,
            "download_url": f"/api/files/{row['id']}",
            "meta": meta,
            "created_at": row["created_at"],
        }
        if include_path:
            att["stored_path"] = row["stored_path"]
        return att

    def _get_messages_unlocked(self, chat_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq ASC, created_at ASC",
            (chat_id,),
        ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def _build_chat_summary_unlocked(self, row: sqlite3.Row) -> dict[str, Any]:
        chat_id = row["id"]
        msgs = self._get_messages_unlocked(chat_id)
        last_preview = ""
        if msgs:
            raw_prev = " ".join((msgs[-1].get("content") or "").split())
            last_preview = raw_prev[:120] + ("…" if len(raw_prev) > 120 else "")
        usage = compute_context_usage(
            msgs,
            profile=row["context_profile"],
            max_tokens=int(row["max_context_tokens"]),
        )
        return {
            "id": chat_id,
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "context_profile": row["context_profile"],
            "max_context_tokens": int(row["max_context_tokens"]),
            "message_count": len(msgs),
            "last_preview": last_preview,
            "context_usage": usage,
        }

    # ------------------------------------------------------------------
    # Chat CRUD
    # ------------------------------------------------------------------
    def create_chat(
        self,
        title: str | None = None,
        context_profile: str | None = None,
        max_context_tokens: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        chat_id = f"chat_{uuid.uuid4().hex[:12]}"
        clean_title = (title or "").strip()
        auto_titled = 1 if not clean_title else 0
        final_title = clean_title or DEFAULT_CHAT_TITLE
        prof, max_tok = resolve_context_profile(context_profile, max_context_tokens)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO chats (id, title, context_profile, max_context_tokens, auto_titled, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (chat_id, final_title, prof, max_tok, auto_titled, now, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            assert row is not None
            return self._build_chat_summary_unlocked(row)

    def list_chats(self, query: str | None = None) -> list[dict[str, Any]]:
        q_low = (query or "").strip().lower()
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chats ORDER BY updated_at DESC").fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                if q_low:
                    title_hit = q_low in (row["title"] or "").lower()
                    if not title_hit:
                        # Unicode-safe case-insensitive message search (handles Cyrillic properly)
                        msg_rows = self._conn.execute(
                            "SELECT content FROM messages WHERE chat_id = ?",
                            (row["id"],),
                        ).fetchall()
                        if not any(q_low in (m["content"] or "").lower() for m in msg_rows):
                            continue
                out.append(self._build_chat_summary_unlocked(row))
            return out

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return None
            return self._build_chat_summary_unlocked(row)

    def get_chat_with_messages(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return None
            msgs = self._get_messages_unlocked(chat_id)
            chat = self._build_chat_summary_unlocked(row)
            return {
                "chat": chat,
                "messages": msgs,
                "context_usage": chat["context_usage"],
            }

    def update_chat(
        self,
        chat_id: str,
        *,
        title: str | None = None,
        context_profile: str | None = None,
        max_context_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return None

            new_title = row["title"]
            new_auto_titled = int(row["auto_titled"])
            if title is not None:
                stripped = title.strip()
                if stripped:
                    new_title = stripped
                    new_auto_titled = 0

            new_prof = row["context_profile"]
            new_max = int(row["max_context_tokens"])
            if context_profile is not None or max_context_tokens is not None:
                target_prof = context_profile if context_profile is not None else new_prof
                new_prof, new_max = resolve_context_profile(target_prof, max_context_tokens)

            now = utc_now_iso()
            self._conn.execute(
                """
                UPDATE chats
                SET title = ?, context_profile = ?, max_context_tokens = ?, auto_titled = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, new_prof, new_max, new_auto_titled, now, chat_id),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            assert updated is not None
            chat = self._build_chat_summary_unlocked(updated)
            return {"chat": chat, "context_usage": chat["context_usage"]}

    def maybe_auto_title(self, chat_id: str, first_text: str) -> str | None:
        """Auto-title a chat from the first user message if it still has the default title."""
        with self._lock:
            row = self._conn.execute("SELECT title, auto_titled FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None or not int(row["auto_titled"]):
                return None
            new_title = derive_chat_title(first_text, fallback=row["title"])
            self._conn.execute(
                "UPDATE chats SET title = ?, auto_titled = 0, updated_at = ? WHERE id = ?",
                (new_title, utc_now_iso(), chat_id),
            )
            self._conn.commit()
            return new_title

    def delete_chat(self, chat_id: str) -> bool:
        """Cascade-delete a chat, its messages, and all uploaded/processed files belonging to it."""
        with self._lock:
            row = self._conn.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return False

            att_rows = self._conn.execute(
                "SELECT stored_path FROM attachments WHERE chat_id = ?",
                (chat_id,),
            ).fetchall()
            for ar in att_rows:
                self._safe_unlink(ar["stored_path"])

            # Remove per-chat upload directory cleanly
            chat_upload_dir = (self.uploads_dir / chat_id).resolve()
            if self._is_within_uploads(chat_upload_dir) and chat_upload_dir.exists():
                shutil.rmtree(chat_upload_dir, ignore_errors=True)

            self._conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            self._conn.commit()
            return True

    def delete_all_chats(self) -> int:
        """OPSEC wipe: permanently delete ALL chats, messages, attachments, and uploaded files."""
        with self._lock:
            cnt = int(self._conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0])
            att_rows = self._conn.execute("SELECT stored_path FROM attachments").fetchall()
            for ar in att_rows:
                self._safe_unlink(ar["stored_path"])

            # Clear entire uploads directory cleanly
            if self.uploads_dir.exists():
                for child in self.uploads_dir.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        try:
                            child.unlink(missing_ok=True)
                        except OSError:
                            pass

            self._conn.execute("DELETE FROM messages")
            self._conn.execute("DELETE FROM attachments")
            self._conn.execute("DELETE FROM chats")
            self._conn.commit()
            try:
                self._conn.execute("VACUUM")
            except sqlite3.Error:
                pass
            return cnt

    # ------------------------------------------------------------------
    # Messages & Context Compaction
    # ------------------------------------------------------------------
    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        *,
        mode: str = "auto",
        route: str = "",
        latency_ms: float = 0.0,
        meta: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        meta_str = json.dumps(meta or {}, ensure_ascii=False)
        att_str = json.dumps(attachments or [], ensure_ascii=False)

        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1 if row is not None else 1

            self._conn.execute(
                """
                INSERT INTO messages
                    (id, chat_id, seq, role, content, mode, route, latency_ms, meta_json, attachments_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, chat_id, next_seq, role, content, mode, route, float(latency_ms), meta_str, att_str, now),
            )
            self._conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            self._conn.commit()

            saved = self._conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
            assert saved is not None
            return self._row_to_message(saved)

    def get_messages(self, chat_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._get_messages_unlocked(chat_id)

    def get_context_usage(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT context_profile, max_context_tokens FROM chats WHERE id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                return None
            msgs = self._get_messages_unlocked(chat_id)
            return compute_context_usage(
                msgs,
                profile=row["context_profile"],
                max_tokens=int(row["max_context_tokens"]),
            )

    def replace_older_messages_with_summary(
        self,
        chat_id: str,
        *,
        summary_content: str,
        keep_recent: int = 2,
        compacted_count: int = 0,
    ) -> list[dict[str, Any]]:
        """Replace older messages with a concise system summary message, preserving recent turns."""
        now = utc_now_iso()
        summary_id = f"msg_{uuid.uuid4().hex[:12]}"
        meta_str = json.dumps(
            {"compacted": True, "compacted_count": compacted_count},
            ensure_ascii=False,
        )

        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY seq ASC, created_at ASC",
                (chat_id,),
            ).fetchall()
            if not rows:
                return []

            keep_n = max(0, min(keep_recent, len(rows)))
            if keep_n == len(rows):
                return [self._row_to_message(r) for r in rows]

            kept_rows = rows[len(rows) - keep_n :] if keep_n > 0 else []
            old_ids = [r["id"] for r in rows[: len(rows) - keep_n]]

            if old_ids:
                placeholders = ",".join("?" for _ in old_ids)
                self._conn.execute(f"DELETE FROM messages WHERE id IN ({placeholders})", old_ids)

            # Re-sequence cleanly: summary at seq=1, kept messages at seq=2..N
            # First bump kept seqs temporarily to avoid any ordering ambiguity
            self._conn.execute(
                """
                INSERT INTO messages
                    (id, chat_id, seq, role, content, mode, route, latency_ms, meta_json, attachments_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary_id,
                    chat_id,
                    1,
                    "system",
                    summary_content,
                    "compact",
                    "context_compactor",
                    0.0,
                    meta_str,
                    "[]",
                    now,
                ),
            )
            for idx, kr in enumerate(kept_rows, start=2):
                self._conn.execute(
                    "UPDATE messages SET seq = ? WHERE id = ?",
                    (idx, kr["id"]),
                )

            self._conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            self._conn.commit()
            return self._get_messages_unlocked(chat_id)

    # ------------------------------------------------------------------
    # Attachments CRUD
    # ------------------------------------------------------------------
    def register_attachment(
        self,
        *,
        chat_id: str | None,
        filename: str,
        stored_path: str | Path,
        mime_type: str,
        kind: str,
        size_bytes: int,
        summary: str = "",
        suggested_actions: list[str] | None = None,
        meta: dict[str, Any] | None = None,
        attachment_id: str | None = None,
    ) -> dict[str, Any]:
        att_id = attachment_id or f"att_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        sugg_str = json.dumps(suggested_actions or [], ensure_ascii=False)
        meta_str = json.dumps(meta or {}, ensure_ascii=False)

        with self._lock:
            valid_chat_id = None
            if chat_id:
                exists = self._conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
                if exists is not None:
                    valid_chat_id = chat_id

            self._conn.execute(
                """
                INSERT INTO attachments
                    (id, chat_id, filename, stored_path, mime_type, kind, size_bytes, summary, suggested_actions_json, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    att_id,
                    valid_chat_id,
                    filename,
                    str(Path(stored_path).resolve()),
                    mime_type,
                    kind,
                    int(size_bytes),
                    summary,
                    sugg_str,
                    meta_str,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM attachments WHERE id = ?", (att_id,)).fetchone()
            assert row is not None
            return self._row_to_attachment(row, include_path=False)

    def get_attachment(self, attachment_id: str, include_path: bool = True) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM attachments WHERE id = ?", (attachment_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_attachment(row, include_path=include_path)

    def link_attachment_to_chat(self, attachment_id: str, chat_id: str) -> None:
        """Attach an initially global upload to a specific chat so cascade-delete cleans it up."""
        with self._lock:
            row = self._conn.execute(
                "SELECT chat_id FROM attachments WHERE id = ?",
                (attachment_id,),
            ).fetchone()
            if row is not None and row["chat_id"] is None:
                exists = self._conn.execute("SELECT 1 FROM chats WHERE id = ?", (chat_id,)).fetchone()
                if exists is not None:
                    self._conn.execute(
                        "UPDATE attachments SET chat_id = ? WHERE id = ?",
                        (chat_id, attachment_id),
                    )
                    self._conn.commit()

    # ------------------------------------------------------------------
    # Safe filesystem helpers
    # ------------------------------------------------------------------
    def _is_within_uploads(self, target: Path) -> bool:
        try:
            target.resolve().relative_to(self.uploads_dir.resolve())
            return True
        except ValueError:
            return False

    def _safe_unlink(self, path_str: str) -> None:
        if not path_str:
            return
        try:
            p = Path(path_str).resolve()
            if self._is_within_uploads(p) and p.is_file():
                p.unlink(missing_ok=True)
        except OSError:
            pass
