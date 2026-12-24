"""MorbLM v2.0 Mobile AI Chat HTTP Backend (pure Python stdlib ThreadingHTTPServer + SQLite).

Zero FastAPI/uvicorn/pydantic dependencies so it runs cleanly in Android Termux
(Samsung Galaxy S26 Ultra 12GB) as well as desktop Linux / Fasolka LAN.

Usage:
    python -m mobile_app.backend.server --port 8765 --mobile-12gb
    python -m mobile_app.backend.server --lan --port 8765
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import email.parser
import email.policy
import json
import mimetypes
import os
import re
import sys
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, TypeVar

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mobile_app.backend.chat_store import (
    CONTEXT_PROFILES,
    ChatStore,
    estimate_tokens,
    utc_now_iso,
)
from morblm.core.llm_bridge import LLMBridgeConfig
from morblm.core.plugins import _process_current_rss_mb
from morblm.runtime_v2 import MorbLMv2Runtime

T = TypeVar("T")

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"})
VIDEO_EXTS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})
DOCUMENT_EXTS = frozenset({".pdf", ".docx", ".xlsx", ".csv", ".tsv", ".md", ".markdown", ".txt", ".html", ".htm", ".json"})

EXTRA_MIME_TYPES: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".webm": "video/webm",
}

_SAFE_FILENAME_RE = re.compile(r"[^0-9A-Za-zА-Яа-яЄєІіЇїҐґ._-]+")


def sanitize_filename(filename: str, default: str = "upload.bin") -> str:
    """Sanitize user-provided filename while preserving Unicode letters and extension."""
    base = Path(str(filename or "")).name.strip().replace("\x00", "")
    if not base:
        return default
    p = Path(base)
    clean_suffix = re.sub(r"[^0-9A-Za-z.]+", "", p.suffix)[:16]
    if clean_suffix and not clean_suffix.startswith("."):
        clean_suffix = "." + clean_suffix
    raw_stem = p.stem if p.suffix else base
    clean_stem = _SAFE_FILENAME_RE.sub("_", raw_stem).strip("._")
    if not clean_stem:
        clean_stem = Path(default).stem or "upload"
    max_stem = max(1, 100 - len(clean_suffix))
    clean_stem = clean_stem[:max_stem]
    return f"{clean_stem}{clean_suffix}" if clean_suffix else clean_stem


def detect_file_kind(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in DOCUMENT_EXTS:
        return "document"
    return "other"


def guess_mime_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in EXTRA_MIME_TYPES:
        return EXTRA_MIME_TYPES[ext]
    mime, _ = mimetypes.guess_type(filename)
    return mime or "application/octet-stream"


def make_content_disposition(filename: str, disposition: str = "attachment") -> str:
    """Build a latin-1 safe RFC 5987 Content-Disposition header supporting Ukrainian filenames."""
    clean_name = Path(filename).name.replace('"', "_").replace("\r", "").replace("\n", "")
    ascii_fallback = clean_name.encode("ascii", errors="ignore").decode("ascii").strip()
    if not ascii_fallback or ascii_fallback.startswith("."):
        ext = Path(clean_name).suffix.encode("ascii", errors="ignore").decode("ascii")
        ascii_fallback = f"morblm_file{ext}"
    encoded_utf8 = urllib.parse.quote(clean_name, safe="")
    if ascii_fallback == clean_name:
        return f'{disposition}; filename="{ascii_fallback}"'
    return f"{disposition}; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded_utf8}"


def parse_multipart_form_data(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Pure Python 3.12 stdlib multipart/form-data parser (zero ``cgi`` dependency).

    Returns ``(fields, files)`` where ``files[field_name]`` has keys
    ``filename``, ``content_type``, and ``data`` (raw bytes).
    """
    boundary: str | None = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip()
            if len(boundary) >= 2 and boundary[0] == '"' and boundary[-1] == '"':
                boundary = boundary[1:-1]
            break
    if not boundary:
        raise ValueError("Missing multipart boundary in Content-Type header")

    delim = b"--" + boundary.encode("latin-1")
    chunks = body.split(delim)

    fields: dict[str, str] = {}
    files: dict[str, dict[str, Any]] = {}
    header_parser = email.parser.HeaderParser(policy=email.policy.default)

    for raw_chunk in chunks[1:]:
        if not raw_chunk or raw_chunk.startswith(b"--"):
            continue
        if raw_chunk.startswith(b"\r\n"):
            raw_chunk = raw_chunk[2:]
        elif raw_chunk.startswith(b"\n"):
            raw_chunk = raw_chunk[1:]

        if raw_chunk.endswith(b"\r\n"):
            raw_chunk = raw_chunk[:-2]
        elif raw_chunk.endswith(b"\n"):
            raw_chunk = raw_chunk[:-1]

        sep_idx = raw_chunk.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = raw_chunk.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        header_text = raw_chunk[:sep_idx].decode("utf-8", errors="replace")
        payload = raw_chunk[sep_idx + sep_len :]
        headers = header_parser.parsestr(header_text)

        cd = headers.get("Content-Disposition", "")
        if not cd:
            continue
        name = headers.get_param("name", header="Content-Disposition")
        if isinstance(name, tuple):
            name = name[2]
        if not name:
            continue

        filename = headers.get_param("filename", header="Content-Disposition")
        if isinstance(filename, tuple):
            # RFC 2231 / 5987 encoded tuple: (charset, language, value)
            charset, _, val = filename
            try:
                filename = urllib.parse.unquote(val, encoding=charset or "utf-8")
            except Exception:
                filename = str(val)

        if filename is not None:
            files[str(name)] = {
                "filename": str(filename),
                "content_type": headers.get_content_type() or "application/octet-stream",
                "data": payload,
            }
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace")

    return fields, files


def _build_history_prompt(
    current_query: str,
    prior_messages: list[dict[str, Any]],
    *,
    profile: str,
    max_context_tokens: int,
) -> str:
    """Pack prior conversation turns into a compact context prefix for Tier-1 LLM."""
    if not prior_messages:
        return current_query

    # Reserve ~55% of context window for prior history, leaving room for system + current + generation
    history_budget = max(128, int(max_context_tokens * 0.55))
    selected: list[str] = []
    used = 0
    for msg in reversed(prior_messages):
        role = msg.get("role", "user")
        role_label = {"user": "Користувач", "assistant": "Асистент", "system": "Система"}.get(role, role)
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        line = f"{role_label}: {text}"
        toks = estimate_tokens(line, profile)
        if used + toks > history_budget and selected:
            break
        selected.append(line)
        used += toks

    if not selected:
        return current_query
    selected.reverse()
    return "[ІСТОРІЯ ДІАЛОГУ]\n" + "\n".join(selected) + f"\n[КІНЕЦЬ ІСТОРІЇ]\n\nПоточний запит: {current_query}"


class MorbLMMobileApp:
    """Stateful application controller shared across HTTP request handler threads.

    All ``MorbLMv2Runtime`` invocations run on a dedicated single-thread executor so
    non-thread-shared SQLite organs (such as ``ZSUStatutesKB`` / ``AtomicMemoryStore``)
    and CPU inference stay 100% thread-safe under ``ThreadingHTTPServer``.
    """

    def __init__(
        self,
        *,
        data_dir: str | Path,
        static_dir: str | Path | None = None,
        mobile_12gb: bool = False,
        zsu_db_path: str | Path | None = None,
        llm_bridge_config: LLMBridgeConfig | None = None,
        runtime: MorbLMv2Runtime | None = None,
    ):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.data_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir = Path(static_dir).expanduser().resolve() if static_dir else (REPO_ROOT / "mobile_app" / "pwa").resolve()
        self.mobile_12gb = bool(mobile_12gb)

        self.store = ChatStore(
            db_path=self.data_dir / "mobile_chat.sqlite",
            uploads_dir=self.uploads_dir,
        )

        # Single-thread executor dedicated to MorbLMv2Runtime calls
        self._rt_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="morblm-rt",
        )
        self._doc_index_path = self.data_dir / "doc_evidence_index.sqlite"

        if runtime is not None:
            self.rt = runtime
            self.mobile_12gb = bool(getattr(runtime, "mobile_12gb", mobile_12gb))
        else:
            self.rt = self._run_rt(
                lambda: MorbLMv2Runtime(
                    zsu_db_path=zsu_db_path,
                    doc_index_path=self._doc_index_path,
                    lazy_backbone=True,
                    verify_integrity=False,
                    llm_bridge_config=llm_bridge_config,
                    mobile_12gb=self.mobile_12gb,
                )
            )

    def _run_rt(self, fn: Callable[[], T]) -> T:
        return self._rt_executor.submit(fn).result()

    def shutdown(self) -> None:
        try:
            self._run_rt(self.rt.shutdown)
        except Exception:
            pass
        self._rt_executor.shutdown(wait=True)
        self.store.close()

    # ------------------------------------------------------------------
    # Health & Status
    # ------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "morblm-mobile",
            "version": "2.0",
            "mobile_12gb": self.mobile_12gb,
        }

    def status(self) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            rt_info = self.rt.info(run_verify=False)
            try:
                zsu_kb = self.rt.plugins.get("zsu_statutes")
                zsu_stats = zsu_kb.stats()
            except Exception as exc:
                zsu_stats = {"available": False, "error": str(exc)}
            return {
                "ok": True,
                "runtime": rt_info,
                "mobile_12gb": self.mobile_12gb,
                "ram_mb": round(_process_current_rss_mb(), 2),
                "context_profiles": CONTEXT_PROFILES,
                "zsu_stats": zsu_stats,
            }

        return self._run_rt(_collect)

    def unload_plugins(self) -> dict[str, Any]:
        def _unload() -> dict[str, Any]:
            unloaded = self.rt.plugins.unload_all()
            return {
                "ok": True,
                "unloaded": unloaded,
                "ram_mb": round(_process_current_rss_mb(), 2),
            }

        return self._run_rt(_unload)

    # ------------------------------------------------------------------
    # Upload & Quick Automatic Inspection
    # ------------------------------------------------------------------
    def _save_bytes_as_attachment(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        chat_id: str | None = None,
        mime_type: str | None = None,
        inspect: bool = True,
        override_summary: str | None = None,
        override_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_name = sanitize_filename(filename)
        kind = detect_file_kind(safe_name)
        resolved_mime = mime_type or guess_mime_type(safe_name)
        att_id = f"att_{uuid.uuid4().hex[:12]}"

        # Determine safe target subdir under <data_dir>/uploads/<chat_id_or_global>/
        folder_key = "global"
        if chat_id and self.store.get_chat(chat_id) is not None:
            folder_key = chat_id
        target_dir = self.uploads_dir / folder_key
        target_dir.mkdir(parents=True, exist_ok=True)
        stored_path = target_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        stored_path.write_bytes(raw_bytes)
        size_bytes = len(raw_bytes)

        summary = override_summary or ""
        suggested_actions: list[str] = []
        meta: dict[str, Any] = dict(override_meta or {})

        if inspect:
            inspected = self._run_rt(lambda: self._inspect_file_rt(stored_path, kind, safe_name, size_bytes))
            if not summary:
                summary = inspected["summary"]
            suggested_actions = inspected["suggested_actions"]
            meta.update(inspected["meta"])
        else:
            suggested_actions = self._default_actions_for_kind(kind)

        return self.store.register_attachment(
            attachment_id=att_id,
            chat_id=chat_id if folder_key != "global" else None,
            filename=safe_name,
            stored_path=stored_path,
            mime_type=resolved_mime,
            kind=kind,
            size_bytes=size_bytes,
            summary=summary,
            suggested_actions=suggested_actions,
            meta=meta,
        )

    @staticmethod
    def _default_actions_for_kind(kind: str) -> list[str]:
        if kind == "image":
            return ["strip_exif", "redact", "ocr", "vlm_describe", "deskew", "enhance", "convert_pdf"]
        if kind == "document":
            return ["doc_read", "doc_index", "doc_search", "translate", "proofread"]
        if kind == "video":
            return ["video_analyze", "video_trim"]
        return []

    def _inspect_file_rt(self, path: Path, kind: str, filename: str, size_bytes: int) -> dict[str, Any]:
        suggested = self._default_actions_for_kind(kind)
        meta: dict[str, Any] = {}
        summary = f"Файл {filename} ({round(size_bytes / 1024.0, 1)} KB)"

        try:
            if kind == "image":
                info = self.rt.analyze_image(path, use_frame_cache=False)
                has_gps = bool(info.get("has_gps"))
                w, h = info.get("width", 0), info.get("height", 0)
                fmt = info.get("format", "")
                exif_cnt = len(info.get("exif") or {})
                gps_flag = " ⚠️ ВИЯВЛЕНО GPS EXIF (рекомендовано OPSEC очищення!)" if has_gps else " (GPS відсутній)"
                summary = f"Зображення {w}x{h} {fmt}, EXIF тегів: {exif_cnt}.{gps_flag}"
                meta = {
                    "width": w,
                    "height": h,
                    "format": fmt,
                    "has_gps": has_gps,
                    "exif_count": exif_cnt,
                    "is_blurry": info.get("is_blurry"),
                }
            elif kind == "document":
                doc = self.rt.read_document(path)
                wc = doc.get("word_count", 0)
                pc = len(doc.get("pages") or [])
                fmt = doc.get("format", "")
                preview = " ".join((doc.get("full_text") or "").split())[:180]
                summary = f"Документ {fmt.upper()} ({pc} стор./секц., {wc} слів). {preview}"
                meta = {
                    "format": fmt,
                    "word_count": wc,
                    "char_count": doc.get("char_count", 0),
                    "pages_count": pc,
                    "sha256": doc.get("sha256"),
                }
            elif kind == "video":
                probe = self.rt.plugins.get("video").probe(path)
                dur = probe.get("duration_sec", 0.0)
                w, h = probe.get("width", 0), probe.get("height", 0)
                fps = probe.get("fps", 0.0)
                fc = probe.get("frame_count", 0)
                summary = f"Відео {w}x{h}, {dur:.1f}с ({fc} кадрів @ {fps:.1f} fps)"
                meta = probe
        except Exception as exc:
            meta["inspect_warning"] = str(exc)

        if self.mobile_12gb:
            self.rt.enforce_memory_budget()

        return {"summary": summary, "suggested_actions": suggested, "meta": meta}

    def handle_upload_bytes(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        chat_id: str | None = None,
        mime_type: str | None = None,
    ) -> dict[str, Any]:
        att = self._save_bytes_as_attachment(
            filename=filename,
            raw_bytes=raw_bytes,
            chat_id=chat_id,
            mime_type=mime_type,
            inspect=True,
        )
        return {"attachment": att}

    # ------------------------------------------------------------------
    # Unified Tool Execution (POST /api/tools/run)
    # ------------------------------------------------------------------
    def _allocate_output_path(self, chat_id: str | None, stem: str, suffix: str) -> Path:
        folder_key = chat_id if (chat_id and self.store.get_chat(chat_id) is not None) else "global"
        out_dir = self.uploads_dir / folder_key
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = sanitize_filename(stem, default="output")
        return out_dir / f"{uuid.uuid4().hex[:8]}_{safe_stem}{suffix}"

    def run_tool(
        self,
        *,
        action: str,
        attachment_id: str | None = None,
        chat_id: str | None = None,
        params: dict[str, Any] | None = None,
        append_to_chat: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        act = (action or "").strip().lower()
        p = dict(params or {})

        att = self.store.get_attachment(attachment_id, include_path=True) if attachment_id else None
        if attachment_id and att is None:
            raise FileNotFoundError(f"Attachment not found: {attachment_id}")
        if att is not None and chat_id:
            self.store.link_attachment_to_chat(att["id"], chat_id)

        def _require_att_path() -> tuple[Path, dict[str, Any]]:
            if att is None:
                raise ValueError(f"Action '{act}' requires an attachment_id")
            src_p = Path(att["stored_path"])
            if not src_p.is_file():
                raise FileNotFoundError(f"Attachment file missing on disk: {att['filename']}")
            return src_p, att

        def _exec_rt() -> dict[str, Any]:
            out_path: Path | None = None
            out_filename: str | None = None
            summary_text = ""
            result: dict[str, Any] = {}
            citations: list[dict[str, Any]] = []
            legal_warnings: list[str] = []

            if act == "strip_exif":
                src_p, src_att = _require_att_path()
                ext = src_p.suffix.lower() if src_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
                stem = Path(src_att["filename"]).stem + "_clean"
                out_path = self._allocate_output_path(chat_id, stem, ext)
                out_filename = f"{stem}{ext}"
                result = self.rt.strip_image_exif(src_p, out_path)
                removed = result.get("exif_tags_removed", 0)
                had_gps = result.get("had_gps", False)
                verified = result.get("verified_clean", False)
                summary_text = (
                    f"OPSEC очищення EXIF завершено для `{src_att['filename']}`.\n"
                    f"- Видалено EXIF тегів: {removed}\n"
                    f"- Було GPS: {'так (видалено)' if had_gps else 'ні'}\n"
                    f"- Перевірка чистоти: {'OK (0 тегів)' if verified else 'перевірте файл'}"
                )

            elif act == "redact":
                src_p, src_att = _require_att_path()
                mode = str(p.get("mode") or "blur").lower()
                if mode not in ("blur", "pixelate", "blackout"):
                    mode = "blur"
                raw_boxes = p.get("boxes")
                boxes: list[tuple[int, int, int, int]] = []
                if isinstance(raw_boxes, list) and raw_boxes:
                    for b in raw_boxes:
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                        elif isinstance(b, dict):
                            boxes.append((int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])))
                if not boxes:
                    from PIL import Image

                    with Image.open(src_p) as im:
                        w, h = im.size
                    # Default safe center/upper-middle redaction region
                    boxes = [(max(0, w // 5), max(0, h // 6), max(1, (4 * w) // 5), max(1, h // 2))]

                ext = src_p.suffix.lower() if src_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".png"
                stem = Path(src_att["filename"]).stem + f"_redacted_{mode}"
                out_path = self._allocate_output_path(chat_id, stem, ext)
                out_filename = f"{stem}{ext}"
                result = self.rt.redact_image(src_p, out_path, boxes=boxes, mode=mode)
                summary_text = (
                    f"Редагування/приховування (`{mode}`) виконано для `{src_att['filename']}`: "
                    f"оброблено зон: {result.get('redacted_count', len(boxes))}."
                )

            elif act == "deskew":
                src_p, src_att = _require_att_path()
                ext = src_p.suffix.lower() if src_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".png"
                stem = Path(src_att["filename"]).stem + "_deskewed"
                out_path = self._allocate_output_path(chat_id, stem, ext)
                out_filename = f"{stem}{ext}"
                result = self.rt.edit_image("auto_deskew", src_p, out_path)
                summary_text = (
                    f"Вирівнювання горизонту (`auto_deskew`) для `{src_att['filename']}`: "
                    f"виявлено кут {result.get('detected_angle', 0.0)}°, застосовано {result.get('applied_angle', 0.0)}°."
                )

            elif act == "enhance":
                src_p, src_att = _require_att_path()
                ext = src_p.suffix.lower() if src_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".png"
                stem = Path(src_att["filename"]).stem + "_enhanced"
                out_path = self._allocate_output_path(chat_id, stem, ext)
                out_filename = f"{stem}{ext}"
                result = self.rt.edit_image(
                    "enhance",
                    src_p,
                    out_path,
                    contrast=float(p.get("contrast", 1.15)),
                    brightness=float(p.get("brightness", 1.05)),
                    sharpness=float(p.get("sharpness", 1.2)),
                    denoise=bool(p.get("denoise", False)),
                    clahe=bool(p.get("clahe", True)),
                )
                summary_text = f"Покращення зображення (`enhance`) виконано для `{src_att['filename']}`."

            elif act == "convert_pdf":
                src_p, src_att = _require_att_path()
                stem = Path(src_att["filename"]).stem
                out_path = self._allocate_output_path(chat_id, stem, ".pdf")
                out_filename = f"{stem}.pdf"
                result = self.rt.edit_image("convert_format", src_p, out_path)
                summary_text = (
                    f"Конвертовано `{src_att['filename']}` у PDF "
                    f"({result.get('width')}x{result.get('height')}, {result.get('file_size_kb')} KB)."
                )

            elif act == "ocr":
                src_p, src_att = _require_att_path()
                result = self.rt.ocr_image(src_p)
                if result.get("available") is False:
                    summary_text = (
                        f"OCR рушій не встановлено на цьому пристрої. "
                        f"{result.get('message') or result.get('hint') or ''}"
                    ).strip()
                else:
                    txt = (result.get("full_text") or "").strip()
                    summary_text = (
                        f"Розпізнаний текст (OCR, `{src_att['filename']}`):\n\n{txt}"
                        if txt
                        else f"OCR завершено для `{src_att['filename']}`, тексту не виявлено."
                    )

            elif act == "vlm_describe":
                src_p, src_att = _require_att_path()
                result = self.rt.describe_image(src_p)
                desc = result.get("description") or result.get("answer") or json.dumps(result, ensure_ascii=False)
                summary_text = f"Опис зображення (`{src_att['filename']}`):\n{desc}"

            elif act == "vlm_vqa":
                src_p, src_att = _require_att_path()
                question = str(p.get("question") or p.get("query") or "Що зображено на цьому фото?")
                result = self.rt.describe_image(src_p, question=question)
                ans = result.get("answer") or result.get("description") or json.dumps(result, ensure_ascii=False)
                summary_text = f"VQA (`{src_att['filename']}`) — {question}\n\n{ans}"

            elif act == "doc_read":
                src_p, src_att = _require_att_path()
                result = self.rt.read_document(src_p, use_ocr_for_empty_pdf=bool(p.get("use_ocr", False)))
                full_text = (result.get("full_text") or "").strip()
                excerpt = full_text[:3000] + ("\n…[обрізано]" if len(full_text) > 3000 else "")
                summary_text = (
                    f"Документ `{src_att['filename']}` ({result.get('format', '').upper()}, "
                    f"{result.get('word_count', 0)} слів):\n\n{excerpt}"
                )

            elif act == "doc_index":
                src_p, src_att = _require_att_path()
                result = self.rt.index_documents(src_p)
                summary_text = f"Документ `{src_att['filename']}` проіндексовано в FTS5 Evidence Index."

            elif act == "doc_search":
                query = str(p.get("query") or p.get("text") or "").strip()
                if not query:
                    raise ValueError("doc_search requires params.query")
                if att is not None:
                    src_p = Path(att["stored_path"])
                    if src_p.is_file():
                        self.rt.index_documents(src_p)
                result = self.rt.search_documents(query, top_k=int(p.get("top_k", 5)))
                citations = result.get("citations") or []
                summary_text = result.get("answer") or "ABSTAIN: NOT_FOUND_IN_DOCUMENTS"

            elif act == "generate_docx":
                title = str(p.get("title") or "РАПОРТ").strip()
                raw_sections = p.get("sections") or []
                sections: list[tuple[str, str]] = []
                if isinstance(raw_sections, str):
                    sections.append(("Зміст", raw_sections))
                elif isinstance(raw_sections, list):
                    for item in raw_sections:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            sections.append((str(item[0]), str(item[1])))
                        elif isinstance(item, dict):
                            hd = str(item.get("heading") or item.get("title") or "")
                            bd = str(item.get("body") or item.get("text") or item.get("content") or "")
                            sections.append((hd, bd))
                        elif isinstance(item, str):
                            sections.append(("", item))
                if not sections:
                    sections = [("Суть звернення", str(p.get("body") or p.get("text") or ""))]
                metadata = p.get("metadata") if isinstance(p.get("metadata"), dict) else {}
                stem = sanitize_filename(title.lower().replace(" ", "_"), default="document")
                out_path = self._allocate_output_path(chat_id, stem, ".docx")
                out_filename = f"{stem}.docx"
                result = self.rt.generate_docx(out_path, title=title, sections=sections, metadata=metadata)
                summary_text = f"Згенеровано DOCX документ `{out_filename}` (заголовок: «{title}», секцій: {len(sections)})."

            elif act == "video_analyze":
                src_p, src_att = _require_att_path()
                kf_dir = self._allocate_output_path(chat_id, Path(src_att["filename"]).stem + "_kf", "")
                kf_dir.mkdir(parents=True, exist_ok=True)
                result = self.rt.analyze_video(
                    src_p,
                    out_dir=kf_dir,
                    run_ocr=bool(p.get("run_ocr", False)),
                    run_vlm=bool(p.get("run_vlm", False)),
                    run_asr=bool(p.get("run_asr", False)),
                    ingest_to_memory=bool(p.get("ingest_to_memory", True)),
                )
                probe = result.get("probe") or {}
                timeline = result.get("timeline") or []
                lines = [
                    f"Аналіз відео `{src_att['filename']}`:",
                    f"- Тривалість: {probe.get('duration_sec', 0)}с, {probe.get('width', 0)}x{probe.get('height', 0)}, {probe.get('frame_count', 0)} кадрів",
                    f"- Виявлено ключових сцен: {len(timeline)}",
                ]
                for ev in timeline[:8]:
                    ts = ev.get("timestamp_str") or f"{ev.get('timestamp_sec', 0):.1f}s"
                    desc = ev.get("description") or ev.get("summary") or f"сцена #{ev.get('index', '')}"
                    lines.append(f"  • [{ts}] {desc}")
                summary_text = "\n".join(lines)

            elif act == "video_trim":
                src_p, src_att = _require_att_path()
                probe = self.rt.plugins.get("video").probe(src_p)
                dur = float(probe.get("duration_sec") or 0.0)
                start_sec = float(p.get("start_sec", 0.0))
                default_end = min(dur, start_sec + 5.0) if dur > 0 else start_sec + 5.0
                end_sec = float(p.get("end_sec", default_end))
                if end_sec <= start_sec:
                    end_sec = start_sec + max(0.5, min(5.0, dur or 1.0))
                ext = src_p.suffix.lower() if src_p.suffix.lower() in VIDEO_EXTS else ".mp4"
                stem = Path(src_att["filename"]).stem + f"_trim_{int(start_sec)}_{int(end_sec)}"
                out_path = self._allocate_output_path(chat_id, stem, ext)
                out_filename = f"{stem}{ext}"
                result = self.rt.trim_video(src_p, out_path, start_sec=start_sec, end_sec=end_sec)
                summary_text = (
                    f"Обрізано відео `{src_att['filename']}` ({start_sec:.2f}с – {end_sec:.2f}с) -> `{out_filename}`."
                )

            elif act == "translate":
                text = str(p.get("text") or "").strip()
                src_lang = str(p.get("src_lang") or "auto")
                tgt_lang = str(p.get("tgt_lang") or "uk")
                if not text and att is not None:
                    src_p = Path(att["stored_path"])
                    if src_p.is_file():
                        doc = self.rt.read_document(src_p)
                        text = (doc.get("full_text") or "").strip()
                if not text:
                    raise ValueError("translate requires params.text or a document attachment")
                result = self.rt.translate(text, src_lang=src_lang, tgt_lang=tgt_lang)
                summary_text = result.get("text") or ""

            elif act == "proofread":
                text = str(p.get("text") or "").strip()
                if not text and att is not None:
                    src_p = Path(att["stored_path"])
                    if src_p.is_file():
                        doc = self.rt.read_document(src_p)
                        text = (doc.get("full_text") or "").strip()
                if not text:
                    raise ValueError("proofread requires params.text or a document attachment")
                result = self.rt.proofread_ukrainian(text)
                corrected = result.get("corrected", text)
                ec = result.get("edit_count", 0)
                summary_text = f"{corrected}\n\n_(Виправлень: {ec})_" if ec else f"{corrected}\n\n_(Помилок не виявлено)_"

            elif act == "zsu":
                query = str(p.get("query") or p.get("text") or "").strip()
                if not query:
                    raise ValueError("zsu requires params.query")
                statute = p.get("statute") or None
                result = self.rt.query_zsu_statutes(
                    query,
                    statute=statute,
                    top_k=int(p.get("top_k", 5)),
                    use_tier1_llm=bool(p.get("use_tier1_llm", False)),
                )
                citations = result.get("citations") or []
                legal_warnings = result.get("legal_warnings") or []
                summary_text = result.get("synthesized_answer") or result.get("answer") or "ABSTAIN: NOT_FOUND_IN_STATUTES"

            else:
                raise ValueError(f"Unsupported tool action: {act!r}")

            if self.mobile_12gb:
                self.rt.enforce_memory_budget()

            return {
                "out_path": out_path,
                "out_filename": out_filename,
                "summary": summary_text,
                "result": result,
                "citations": citations,
                "legal_warnings": legal_warnings,
            }

        exec_out = self._run_rt(_exec_rt)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        output_attachment: dict[str, Any] | None = None
        download_url: str | None = None
        out_path: Path | None = exec_out["out_path"]
        out_filename: str | None = exec_out["out_filename"]
        if out_path is not None and out_path.is_file():
            fname = out_filename or out_path.name
            output_attachment = self.store.register_attachment(
                chat_id=chat_id,
                filename=fname,
                stored_path=out_path,
                mime_type=guess_mime_type(fname),
                kind=detect_file_kind(fname),
                size_bytes=out_path.stat().st_size,
                summary=f"Результат інструменту `{act}`",
                suggested_actions=self._default_actions_for_kind(detect_file_kind(fname)),
                meta={"source_action": act, "source_attachment_id": attachment_id},
            )
            download_url = output_attachment["download_url"]

        assistant_msg: dict[str, Any] | None = None
        context_usage: dict[str, Any] | None = None
        if append_to_chat and chat_id and self.store.get_chat(chat_id) is not None:
            msg_meta: dict[str, Any] = {
                "tool_action": act,
                "citations": exec_out["citations"],
                "legal_warnings": exec_out["legal_warnings"],
            }
            if download_url:
                msg_meta["download_url"] = download_url
                if output_attachment:
                    msg_meta["download_filename"] = output_attachment["filename"]
            if isinstance(exec_out["result"], dict):
                # Keep compact metadata without blowing up SQLite row size
                msg_meta["tool_result_keys"] = list(exec_out["result"].keys())

            msg_atts = [output_attachment] if output_attachment else []
            assistant_msg = self.store.add_message(
                chat_id,
                "assistant",
                exec_out["summary"],
                mode="tool",
                route=f"tool:{act}",
                latency_ms=latency_ms,
                meta=msg_meta,
                attachments=msg_atts,
            )
            context_usage = self.store.get_context_usage(chat_id)

        return {
            "ok": True,
            "action": act,
            "summary": exec_out["summary"],
            "result": exec_out["result"],
            "download_url": download_url,
            "output_attachment": output_attachment,
            "citations": exec_out["citations"],
            "legal_warnings": exec_out["legal_warnings"],
            "assistant_message": assistant_msg,
            "context_usage": context_usage,
            "latency_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Chat Messaging (POST /api/chats/{chat_id}/messages)
    # ------------------------------------------------------------------
    def send_message(
        self,
        chat_id: str,
        *,
        content: str,
        mode: str = "auto",
        attachment_id: str | None = None,
        action: str | None = None,
        tgt_lang: str | None = None,
        use_tier1_llm: bool = False,
    ) -> dict[str, Any]:
        chat_bundle = self.store.get_chat_with_messages(chat_id)
        if chat_bundle is None:
            raise KeyError(f"Chat not found: {chat_id}")

        chat_info = chat_bundle["chat"]
        prior_messages = chat_bundle["messages"]

        att = self.store.get_attachment(attachment_id, include_path=True) if attachment_id else None
        if attachment_id and att is None:
            raise FileNotFoundError(f"Attachment not found: {attachment_id}")
        if att is not None:
            self.store.link_attachment_to_chat(att["id"], chat_id)

        clean_content = (content or "").strip()
        mode_norm = (mode or "auto").strip().lower()
        user_atts = [{k: v for k, v in att.items() if k != "stored_path"}] if att else []

        # 1. Save user message & auto-title chat if it's the first message
        user_msg = self.store.add_message(
            chat_id,
            "user",
            clean_content or (f"[Вкладення: {att['filename']}]" if att else ""),
            mode=mode_norm,
            route="user",
            latency_ms=0.0,
            meta={"action": action} if action else {},
            attachments=user_atts,
        )
        title_seed = clean_content or (att["filename"] if att else "")
        if title_seed:
            self.store.maybe_auto_title(chat_id, title_seed)

        # 2. If explicit tool action was requested inline with message, run tool directly
        if action:
            act_low = action.strip().lower()
            tool_params: dict[str, Any] = {}
            if clean_content:
                tool_params["query"] = clean_content
                tool_params["question"] = clean_content
                # When translating/proofreading an attached document, use document content rather than UI instruction text
                if not (act_low in ("translate", "proofread") and att is not None and att["kind"] == "document"):
                    tool_params["text"] = clean_content
            if tgt_lang:
                tool_params["tgt_lang"] = tgt_lang
            if use_tier1_llm:
                tool_params["use_tier1_llm"] = True

            tool_out = self.run_tool(
                action=action,
                attachment_id=attachment_id,
                chat_id=chat_id,
                params=tool_params,
                append_to_chat=True,
            )
            return {
                "user_message": user_msg,
                "assistant_message": tool_out["assistant_message"],
                "context_usage": tool_out["context_usage"],
            }

        # 3. Route to MorbLMv2Runtime organ
        t0 = time.perf_counter()

        def _dispatch_rt() -> dict[str, Any]:
            route = "morblm_v2"
            answer_text = ""
            citations: list[dict[str, Any]] = []
            legal_warnings: list[str] = []
            meta: dict[str, Any] = {}
            download_url: str | None = None
            produced_attachments: list[dict[str, Any]] = []

            if mode_norm == "zsu":
                res = self.rt.query_zsu_statutes(clean_content, use_tier1_llm=use_tier1_llm)
                route = "zsu_statutes_kb"
                answer_text = res.get("synthesized_answer") or res.get("answer") or "ABSTAIN: NOT_FOUND_IN_STATUTES"
                citations = res.get("citations") or []
                legal_warnings = res.get("legal_warnings") or []
                meta["found"] = res.get("found", False)
                if "tier1_llm" in res:
                    meta["tier1_llm"] = res["tier1_llm"]

            elif mode_norm == "docs":
                if att is not None and att["kind"] == "document":
                    src_p = Path(att["stored_path"])
                    doc = self.rt.read_document(src_p)
                    self.rt.index_documents(src_p)
                    if clean_content and len(clean_content) > 6:
                        sres = self.rt.search_documents(clean_content)
                        if sres.get("found"):
                            route = "doc_evidence_index"
                            answer_text = sres.get("answer", "")
                            citations = sres.get("citations") or []
                        else:
                            route = "doc_reader"
                            excerpt = (doc.get("full_text") or "").strip()[:2000]
                            answer_text = (
                                f"Документ `{att['filename']}` проіндексовано ({doc.get('word_count', 0)} слів), "
                                f"прямих збігів за запитом не знайдено. Фрагмент:\n\n{excerpt}"
                            )
                    else:
                        route = "doc_reader"
                        excerpt = (doc.get("full_text") or "").strip()[:2500]
                        answer_text = f"Документ `{att['filename']}` ({doc.get('word_count', 0)} слів):\n\n{excerpt}"
                else:
                    sres = self.rt.search_documents(clean_content)
                    route = "doc_evidence_index"
                    answer_text = sres.get("answer") or "ABSTAIN: NOT_FOUND_IN_DOCUMENTS"
                    citations = sres.get("citations") or []
                    meta["found"] = sres.get("found", False)

            elif mode_norm == "vision":
                if att is not None and att["kind"] == "image":
                    src_p = Path(att["stored_path"])
                    info = self.rt.analyze_image(src_p)
                    desc_res = self.rt.describe_image(src_p, question=clean_content or None)
                    route = "vision_vlm"
                    desc_txt = desc_res.get("answer") or desc_res.get("description") or ""
                    gps_warn = (
                        "\n\n⚠️ OPSEC УВАГА: у зображенні виявлено GPS EXIF! Натисніть «Очистити EXIF» перед пересиланням."
                        if info.get("has_gps")
                        else ""
                    )
                    answer_text = f"{desc_txt}{gps_warn}".strip()
                    meta["image_analysis"] = {
                        "width": info.get("width"),
                        "height": info.get("height"),
                        "has_gps": info.get("has_gps"),
                        "frame_reused": info.get("frame_reused"),
                    }
                else:
                    route = "vision_hint"
                    answer_text = "Прикріпіть зображення (JPG/PNG/WEBP), щоб виконати аналіз, OPSEC очищення EXIF, OCR або VQA."

            elif mode_norm == "video":
                if att is not None and att["kind"] == "video":
                    src_p = Path(att["stored_path"])
                    kf_dir = self._allocate_output_path(chat_id, Path(att["filename"]).stem + "_kf", "")
                    kf_dir.mkdir(parents=True, exist_ok=True)
                    vres = self.rt.analyze_video(
                        src_p,
                        out_dir=kf_dir,
                        run_ocr=False,
                        run_vlm=False,
                        run_asr=False,
                    )
                    route = "video_analyzer"
                    probe = vres.get("probe") or {}
                    tl = vres.get("timeline") or []
                    answer_text = (
                        f"Відео `{att['filename']}` проаналізовано: {probe.get('duration_sec', 0)}с, "
                        f"{probe.get('width', 0)}x{probe.get('height', 0)}, {probe.get('frame_count', 0)} кадрів, "
                        f"ключових сцен: {len(tl)}."
                    )
                    meta["probe"] = probe
                    meta["scenes_count"] = len(tl)
                else:
                    route = "video_hint"
                    answer_text = "Прикріпіть відеофайл (MP4/AVI/MOV/MKV) для офлайн-аналізу сцен та обрізки."

            elif mode_norm == "translate":
                from morblm.ukrainian import detect_language

                target = tgt_lang
                if not target:
                    detected = detect_language(clean_content)
                    target = "en" if detected == "uk" else "uk"
                tres = self.rt.translate(clean_content, src_lang="auto", tgt_lang=target)
                route = f"translator:{tres.get('backend', 'offline')}"
                answer_text = tres.get("text") or ""
                meta["src_lang"] = tres.get("src_lang")
                meta["tgt_lang"] = tres.get("tgt_lang")
                meta["status"] = tres.get("status")

            elif mode_norm == "proofread":
                pres = self.rt.proofread_ukrainian(clean_content)
                route = "ukrainian_editor"
                corrected = pres.get("corrected", clean_content)
                ec = pres.get("edit_count", 0)
                answer_text = f"{corrected}\n\n_(Виправлень: {ec})_" if ec else f"{corrected}\n\n_(Помилок не виявлено)_"
                meta["edit_count"] = ec
                meta["edits"] = pres.get("edits", [])

            elif mode_norm == "tier1_llm":
                evidence_blocks: list[dict[str, Any]] = []
                if self.rt.is_zsu_statute_query(clean_content):
                    zsu = self.rt.query_zsu_statutes(clean_content)
                    if zsu.get("found"):
                        citations = zsu.get("citations") or []
                        legal_warnings = zsu.get("legal_warnings") or []
                        evidence_blocks = [
                            {
                                "source": c.get("citation") or f"{c.get('statute_code')} ст. {c.get('article_num')}",
                                "text": c.get("text", ""),
                                "warning": c.get("legal_status_warning"),
                            }
                            for c in (zsu.get("results") or citations)[:3]
                        ]
                if att is not None and att["kind"] == "document":
                    doc = self.rt.read_document(Path(att["stored_path"]))
                    evidence_blocks.append({
                        "source": att["filename"],
                        "text": (doc.get("full_text") or "")[:2500],
                    })

                prompt_with_history = _build_history_prompt(
                    clean_content,
                    prior_messages,
                    profile=chat_info["context_profile"],
                    max_context_tokens=int(chat_info["max_context_tokens"]),
                )
                llm_out = self.rt.llm_bridge.generate(prompt_with_history, evidence_blocks=evidence_blocks or None)
                if llm_out.get("ok"):
                    route = f"tier1_llm:{llm_out.get('model')}"
                    answer_text = llm_out.get("answer") or ""
                    meta["grounding_check"] = llm_out.get("grounding_check")
                    meta["backend"] = llm_out.get("backend")
                else:
                    route = "tier1_llm:unavailable"
                    answer_text = llm_out.get("error") or "Локальний Tier-1 LLM недоступний."
                    meta["tier1_error"] = llm_out.get("error")

            else:
                # mode == "auto": smart routing based on attachment + query intent
                if att is not None:
                    src_p = Path(att["stored_path"])
                    low_q = clean_content.lower()
                    if att["kind"] == "image":
                        if any(k in low_q for k in ("exif", "gps", "очист", "opsec")):
                            ext = src_p.suffix.lower() if src_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
                            stem = Path(att["filename"]).stem + "_clean"
                            out_p = self._allocate_output_path(chat_id, stem, ext)
                            res = self.rt.strip_image_exif(src_p, out_p)
                            out_att = self.store.register_attachment(
                                chat_id=chat_id,
                                filename=f"{stem}{ext}",
                                stored_path=out_p,
                                mime_type=guess_mime_type(f"{stem}{ext}"),
                                kind="image",
                                size_bytes=out_p.stat().st_size,
                                summary="OPSEC EXIF-очищене зображення",
                                suggested_actions=self._default_actions_for_kind("image"),
                                meta=res,
                            )
                            produced_attachments.append(out_att)
                            download_url = out_att["download_url"]
                            route = "tool:strip_exif"
                            answer_text = (
                                f"EXIF/GPS метадані очищено для `{att['filename']}` "
                                f"(видалено тегів: {res.get('exif_tags_removed', 0)}, чисто: {res.get('verified_clean')})."
                            )
                        elif "ocr" in low_q or "текст" in low_q:
                            ocr_res = self.rt.ocr_image(src_p)
                            route = "vision_ocr"
                            answer_text = ocr_res.get("full_text") or ocr_res.get("message") or "Тексту не знайдено."
                            meta["ocr"] = {"available": ocr_res.get("available", True)}
                        else:
                            info = self.rt.analyze_image(src_p)
                            desc = self.rt.describe_image(src_p, question=clean_content or None)
                            route = "vision_auto"
                            gps_warn = " ⚠️ Виявлено GPS EXIF!" if info.get("has_gps") else ""
                            answer_text = f"{desc.get('answer') or desc.get('description') or ''}{gps_warn}".strip()
                            meta["has_gps"] = info.get("has_gps", False)
                    elif att["kind"] == "document":
                        doc = self.rt.read_document(src_p)
                        self.rt.index_documents(src_p)
                        if clean_content:
                            sres = self.rt.search_documents(clean_content)
                            if sres.get("found"):
                                route = "doc_evidence_index"
                                answer_text = sres.get("answer", "")
                                citations = sres.get("citations") or []
                            else:
                                route = "doc_reader"
                                summ = self.rt.summarize_ukrainian(doc.get("full_text", ""), max_sentences=4)
                                answer_text = f"Стислий зміст `{att['filename']}`:\n\n{summ or (doc.get('full_text') or '')[:1500]}"
                        else:
                            route = "doc_reader"
                            summ = self.rt.summarize_ukrainian(doc.get("full_text", ""), max_sentences=4)
                            answer_text = f"Документ `{att['filename']}` ({doc.get('word_count', 0)} слів):\n\n{summ}"
                    elif att["kind"] == "video":
                        kf_dir = self._allocate_output_path(chat_id, Path(att["filename"]).stem + "_kf", "")
                        kf_dir.mkdir(parents=True, exist_ok=True)
                        vres = self.rt.analyze_video(src_p, out_dir=kf_dir, run_ocr=False, run_vlm=False, run_asr=False)
                        route = "video_analyzer"
                        probe = vres.get("probe") or {}
                        answer_text = (
                            f"Аналіз відео `{att['filename']}`: {probe.get('duration_sec', 0)}с, "
                            f"{probe.get('width', 0)}x{probe.get('height', 0)}, сцен: {len(vres.get('timeline') or [])}."
                        )
                        meta["probe"] = probe
                    else:
                        route = "attachment_ack"
                        answer_text = f"Отримано файл `{att['filename']}` ({att['size_bytes']} байт)."
                else:
                    # Pure text auto-routing
                    def _safe_route_and_answer(try_tier1_on_missing: bool = True) -> None:
                        nonlocal route, answer_text, citations, legal_warnings
                        try:
                            res = self.rt.route_and_answer(clean_content, use_tier1_llm=False)
                            route = str(res.get("route") or "morblm_v1")
                            answer_text = str(res.get("answer") or "")
                            citations = res.get("citations") or []
                            legal_warnings = res.get("legal_warnings") or []
                            if "found" in res:
                                meta["found"] = res["found"]
                        except FileNotFoundError as exc:
                            if try_tier1_on_missing:
                                hist_prompt = _build_history_prompt(
                                    clean_content,
                                    prior_messages,
                                    profile=chat_info["context_profile"],
                                    max_context_tokens=int(chat_info["max_context_tokens"]),
                                )
                                llm_fb = self.rt.llm_bridge.generate(hist_prompt)
                                if llm_fb.get("ok"):
                                    route = f"tier1_llm:{llm_fb.get('model')}"
                                    answer_text = llm_fb.get("answer") or ""
                                    meta["grounding_check"] = llm_fb.get("grounding_check")
                                    meta["v1_checkpoint_missing"] = str(exc)
                                    return
                            route = "morblm_v1:no_checkpoint"
                            meta["v1_checkpoint_missing"] = str(exc)
                            answer_text = (
                                "Базовий чекпойнт MorbLM v0.4b (`MorbLM_v0.4b_sft.pt`) не знайдено на цьому пристрої, "
                                "а локальний Tier-1 LLM (Ollama / llama-server) зараз не запущено.\n\n"
                                "Усі спеціалізовані офлайн-органи працюють прямо зараз:\n"
                                "- 🛡️ **Статути ЗСУ** (напр. `ст. 11 СВС`, `Коли чатовому дозволено застосувати зброю?`)\n"
                                "- 🧮 **Точна арифметика та порівняння** (напр. `347 + 589`)\n"
                                "- 📄 **Документи**, 📷 **Фото / OPSEC EXIF**, 🎬 **Відео**, 🌐 **Переклад**, ✍️ **Вичитка**\n\n"
                                "Для вільного діалогу запустіть `llama-server` (Gemma 3 4B / Lapa 12B) або підключіть Fasolka у Налаштуваннях."
                            )

                    if self.rt.is_zsu_statute_query(clean_content):
                        res = self.rt.query_zsu_statutes(clean_content, use_tier1_llm=use_tier1_llm)
                        route = "zsu_statutes_kb"
                        answer_text = res.get("synthesized_answer") or res.get("answer") or "ABSTAIN: NOT_FOUND_IN_STATUTES"
                        citations = res.get("citations") or []
                        legal_warnings = res.get("legal_warnings") or []
                        meta["found"] = res.get("found", False)
                    elif use_tier1_llm:
                        prompt_with_history = _build_history_prompt(
                            clean_content,
                            prior_messages,
                            profile=chat_info["context_profile"],
                            max_context_tokens=int(chat_info["max_context_tokens"]),
                        )
                        llm_out = self.rt.llm_bridge.generate(prompt_with_history)
                        if llm_out.get("ok"):
                            route = f"tier1_llm:{llm_out.get('model')}"
                            answer_text = llm_out.get("answer") or ""
                            meta["grounding_check"] = llm_out.get("grounding_check")
                        else:
                            meta["tier1_fallback"] = llm_out.get("error")
                            _safe_route_and_answer(try_tier1_on_missing=False)
                    else:
                        _safe_route_and_answer(try_tier1_on_missing=True)

            if self.mobile_12gb:
                meta["memory_budget"] = self.rt.enforce_memory_budget()

            meta["citations"] = citations
            meta["legal_warnings"] = legal_warnings
            if download_url:
                meta["download_url"] = download_url

            return {
                "route": route,
                "answer": answer_text,
                "meta": meta,
                "attachments": produced_attachments,
            }

        res_rt = self._run_rt(_dispatch_rt)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        asst_msg = self.store.add_message(
            chat_id,
            "assistant",
            res_rt["answer"],
            mode=mode_norm,
            route=res_rt["route"],
            latency_ms=latency_ms,
            meta=res_rt["meta"],
            attachments=res_rt["attachments"],
        )
        context_usage = self.store.get_context_usage(chat_id)
        return {
            "user_message": user_msg,
            "assistant_message": asst_msg,
            "context_usage": context_usage,
        }

    # ------------------------------------------------------------------
    # Context Compaction (POST /api/chats/{chat_id}/compact)
    # ------------------------------------------------------------------
    def compact_chat(self, chat_id: str) -> dict[str, Any]:
        bundle = self.store.get_chat_with_messages(chat_id)
        if bundle is None:
            raise KeyError(f"Chat not found: {chat_id}")

        before_usage = bundle["context_usage"]
        msgs = bundle["messages"]
        if len(msgs) <= 1:
            return {
                "ok": True,
                "before_percent": before_usage["percent"],
                "after_percent": before_usage["percent"],
                "context_usage": before_usage,
                "messages": msgs,
            }

        keep_recent = 2 if len(msgs) >= 4 else 1
        older = msgs[:-keep_recent]
        combined_text = "\n".join(
            f"{m.get('role', 'user')}: {(m.get('content') or '').strip()}"
            for m in older
            if (m.get("content") or "").strip()
        )

        def _summarize() -> str:
            editor = self.rt.plugins.get("ukrainian_editor")
            raw_sum = editor.summarize_extractive(combined_text, max_sentences=3)
            # Ensure genuine compression even if input had very few punctuation boundaries
            max_chars = max(120, int(len(combined_text) * 0.45))
            if len(raw_sum) > max_chars:
                raw_sum = raw_sum[:max_chars].rstrip() + "…"
            if not raw_sum:
                raw_sum = combined_text[:max_chars].rstrip()
            if self.mobile_12gb:
                self.rt.enforce_memory_budget()
            return raw_sum

        summary_body = self._run_rt(_summarize)
        summary_msg = f"[Стислий підсумок ({len(older)} повід.)]\n{summary_body}"

        updated_msgs = self.store.replace_older_messages_with_summary(
            chat_id,
            summary_content=summary_msg,
            keep_recent=keep_recent,
            compacted_count=len(older),
        )
        after_usage = self.store.get_context_usage(chat_id)
        assert after_usage is not None
        return {
            "ok": True,
            "before_percent": before_usage["percent"],
            "after_percent": after_usage["percent"],
            "context_usage": after_usage,
            "messages": updated_msgs,
        }

    # ------------------------------------------------------------------
    # Export (GET /api/chats/{chat_id}/export?fmt=md|json)
    # ------------------------------------------------------------------
    def export_chat(self, chat_id: str, fmt: str = "md") -> tuple[bytes, str, str]:
        bundle = self.store.get_chat_with_messages(chat_id)
        if bundle is None:
            raise KeyError(f"Chat not found: {chat_id}")

        chat = bundle["chat"]
        msgs = bundle["messages"]
        usage = bundle["context_usage"]
        fmt_norm = (fmt or "md").strip().lower()

        if fmt_norm == "json":
            payload = {
                "exported_at": utc_now_iso(),
                "service": "morblm-mobile",
                "version": "2.0",
                "chat": chat,
                "context_usage": usage,
                "messages": msgs,
            }
            data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            return data, "application/json; charset=utf-8", f"morblm_{chat_id}.json"

        # Default: Markdown export
        lines = [
            f"# {chat['title']}",
            "",
            f"- **ID:** `{chat['id']}`",
            f"- **Профіль контексту:** `{chat['context_profile']}` ({usage['used_tokens']}/{usage['max_tokens']} tok, {usage['percent']}%)",
            f"- **Створено:** {chat['created_at']}",
            f"- **Експортовано:** {utc_now_iso()}",
            "",
            "---",
            "",
        ]
        for m in msgs:
            role_hdr = {"user": "Користувач", "assistant": "MorbLM", "system": "Система"}.get(m["role"], m["role"])
            route_tag = f" · `{m['route']}` ({m['latency_ms']:.1f} ms)" if m.get("route") and m["role"] == "assistant" else ""
            lines.append(f"### {role_hdr}{route_tag}")
            lines.append(f"_{m['created_at']}_")
            lines.append("")
            lines.append(m.get("content") or "")
            meta = m.get("meta") or {}
            warns = meta.get("legal_warnings") or []
            if warns:
                lines.append("")
                for w in warns:
                    lines.append(f"> ⚠️ {w}")
            cits = meta.get("citations") or []
            if cits:
                lines.append("")
                lines.append("**Джерела:** " + ", ".join(c.get("citation") or str(c.get("title", "")) for c in cits))
            lines.append("")
        data = "\n".join(lines).encode("utf-8")
        return data, "text/markdown; charset=utf-8", f"morblm_{chat_id}.md"


class MorbLMHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], app: MorbLMMobileApp):
        self.app = app
        super().__init__(server_address, MorbLMRequestHandler)


class MorbLMRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    MAX_BODY_BYTES = 128 * 1024 * 1024  # 128 MB max upload

    @property
    def app(self) -> MorbLMMobileApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("MORBLM_HTTP_QUIET") == "1":
            return
        super().log_message(format, *args)

    # ------------------------------------------------------------------
    # Response & CORS Helpers
    # ------------------------------------------------------------------
    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Expose-Headers", "Content-Disposition")

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message})

    def _read_body(self) -> bytes:
        length_str = self.headers.get("Content-Length")
        if not length_str:
            return b""
        try:
            length = int(length_str)
        except ValueError:
            raise ValueError("Invalid Content-Length header")
        if length < 0:
            raise ValueError("Negative Content-Length")
        if length > self.MAX_BODY_BYTES:
            raise ValueError(f"Request body too large (max {self.MAX_BODY_BYTES} bytes)")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> dict[str, Any]:
        raw = self._read_body()
        if not raw.strip():
            return {}
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Expected JSON object body")
        return obj

    def _parse_url(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urllib.parse.urlsplit(self.path)
        return parsed.path, urllib.parse.parse_qs(parsed.query)

    # ------------------------------------------------------------------
    # Static PWA File Serving
    # ------------------------------------------------------------------
    def _serve_static(self, req_path: str) -> None:
        static_root = self.app.static_dir
        rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
        target = (static_root / rel).resolve()
        try:
            target.relative_to(static_root)
        except ValueError:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path")
            return

        if target.is_dir():
            target = (target / "index.html").resolve()

        if not target.is_file():
            if req_path in ("", "/"):
                html = (
                    "<!doctype html><html lang='uk'><head><meta charset='utf-8'>"
                    "<title>MorbLM Mobile Backend</title></head><body>"
                    "<h1>MorbLM v2.0 Mobile Backend Ready</h1>"
                    "<p>API active at <code>/api/health</code>. Place PWA assets in <code>mobile_app/pwa/</code>.</p>"
                    "</body></html>"
                ).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, html, "text/html; charset=utf-8")
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Static asset not found: {req_path}")
            return

        data = target.read_bytes()
        self._send_bytes(HTTPStatus.OK, data, guess_mime_type(target.name))

    # ------------------------------------------------------------------
    # HTTP Verb Handlers
    # ------------------------------------------------------------------
    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path, qs = self._parse_url()
        try:
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, self.app.health())
                return

            if path == "/api/status":
                self._send_json(HTTPStatus.OK, self.app.status())
                return

            if path == "/api/chats":
                q = qs.get("q", [""])[0]
                chats = self.app.store.list_chats(query=q or None)
                self._send_json(HTTPStatus.OK, {"chats": chats})
                return

            m_export = re.fullmatch(r"/api/chats/([^/]+)/export", path)
            if m_export:
                chat_id = urllib.parse.unquote(m_export.group(1))
                fmt = qs.get("fmt", ["md"])[0]
                data, ctype, fname = self.app.export_chat(chat_id, fmt=fmt)
                self._send_bytes(
                    HTTPStatus.OK,
                    data,
                    ctype,
                    extra_headers={"Content-Disposition": make_content_disposition(fname, "attachment")},
                )
                return

            m_chat = re.fullmatch(r"/api/chats/([^/]+)", path)
            if m_chat:
                chat_id = urllib.parse.unquote(m_chat.group(1))
                bundle = self.app.store.get_chat_with_messages(chat_id)
                if bundle is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Chat not found: {chat_id}")
                    return
                self._send_json(HTTPStatus.OK, bundle)
                return

            m_file = re.fullmatch(r"/api/files/([^/]+)", path)
            if m_file:
                file_id = urllib.parse.unquote(m_file.group(1))
                att = self.app.store.get_attachment(file_id, include_path=True)
                if att is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"File not found: {file_id}")
                    return
                fpath = Path(att["stored_path"]).resolve()
                if not fpath.is_file() or not self.app.store._is_within_uploads(fpath):
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"File missing on disk: {file_id}")
                    return
                disposition = "inline" if qs.get("inline", ["0"])[0] in ("1", "true") else "attachment"
                size = fpath.stat().st_size
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", att["mime_type"] or guess_mime_type(att["filename"]))
                self.send_header("Content-Length", str(size))
                self.send_header("Content-Disposition", make_content_disposition(att["filename"], disposition))
                self.end_headers()
                with open(fpath, "rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            if path.startswith("/api/"):
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: GET {path}")
                return

            self._serve_static(path)

        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def do_POST(self) -> None:
        path, _ = self._parse_url()
        try:
            if path == "/api/chats":
                body = self._read_json()
                chat = self.app.store.create_chat(
                    title=body.get("title"),
                    context_profile=body.get("context_profile"),
                    max_context_tokens=body.get("max_context_tokens"),
                )
                self._send_json(HTTPStatus.CREATED, {"chat": chat})
                return

            m_msg = re.fullmatch(r"/api/chats/([^/]+)/messages", path)
            if m_msg:
                chat_id = urllib.parse.unquote(m_msg.group(1))
                body = self._read_json()
                res = self.app.send_message(
                    chat_id,
                    content=str(body.get("content") or ""),
                    mode=str(body.get("mode") or "auto"),
                    attachment_id=body.get("attachment_id"),
                    action=body.get("action"),
                    tgt_lang=body.get("tgt_lang"),
                    use_tier1_llm=bool(body.get("use_tier1_llm", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            m_compact = re.fullmatch(r"/api/chats/([^/]+)/compact", path)
            if m_compact:
                chat_id = urllib.parse.unquote(m_compact.group(1))
                res = self.app.compact_chat(chat_id)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/upload":
                ctype = self.headers.get("Content-Type", "")
                raw_body = self._read_body()
                if ctype.lower().startswith("multipart/form-data"):
                    fields, files = parse_multipart_form_data(ctype, raw_body)
                    file_entry = files.get("file") or (next(iter(files.values())) if files else None)
                    if file_entry is None:
                        raise ValueError("Missing 'file' field in multipart/form-data upload")
                    res = self.app.handle_upload_bytes(
                        filename=file_entry["filename"],
                        raw_bytes=file_entry["data"],
                        chat_id=(fields.get("chat_id") or "").strip() or None,
                        mime_type=file_entry.get("content_type"),
                    )
                else:
                    body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
                    if not isinstance(body, dict):
                        raise ValueError("Expected JSON object for base64 upload")
                    fname = str(body.get("filename") or "").strip()
                    b64 = str(body.get("content_base64") or "").strip()
                    if not fname or not b64:
                        raise ValueError("JSON upload requires 'filename' and 'content_base64'")
                    # Support optional data URI prefix (e.g. data:image/png;base64,...)
                    if "," in b64 and b64.lower().startswith("data:"):
                        b64 = b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64)
                    res = self.app.handle_upload_bytes(
                        filename=fname,
                        raw_bytes=raw_bytes,
                        chat_id=body.get("chat_id"),
                    )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/tools/run":
                body = self._read_json()
                action = str(body.get("action") or "").strip()
                if not action:
                    raise ValueError("Missing required 'action' field")
                res = self.app.run_tool(
                    action=action,
                    attachment_id=body.get("attachment_id"),
                    chat_id=body.get("chat_id"),
                    params=body.get("params") if isinstance(body.get("params"), dict) else {},
                    append_to_chat=True,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/plugins/unload":
                res = self.app.unload_plugins()
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: POST {path}")

        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def do_PATCH(self) -> None:
        path, _ = self._parse_url()
        try:
            m_chat = re.fullmatch(r"/api/chats/([^/]+)", path)
            if m_chat:
                chat_id = urllib.parse.unquote(m_chat.group(1))
                body = self._read_json()
                res = self.app.store.update_chat(
                    chat_id,
                    title=body.get("title"),
                    context_profile=body.get("context_profile"),
                    max_context_tokens=body.get("max_context_tokens"),
                )
                if res is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Chat not found: {chat_id}")
                    return
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: PATCH {path}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def do_DELETE(self) -> None:
        path, _ = self._parse_url()
        try:
            if path == "/api/chats":
                deleted_count = self.app.store.delete_all_chats()
                self._send_json(HTTPStatus.OK, {"ok": True, "deleted_count": deleted_count})
                return

            m_chat = re.fullmatch(r"/api/chats/([^/]+)", path)
            if m_chat:
                chat_id = urllib.parse.unquote(m_chat.group(1))
                deleted = self.app.store.delete_chat(chat_id)
                if not deleted:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Chat not found: {chat_id}")
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "deleted_chat_id": chat_id})
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: DELETE {path}")
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    data_dir: str | Path | None = None,
    static_dir: str | Path | None = None,
    mobile_12gb: bool = False,
    zsu_db_path: str | Path | None = None,
    llm_bridge_config: LLMBridgeConfig | None = None,
    runtime: MorbLMv2Runtime | None = None,
) -> MorbLMHTTPServer:
    """Create a configured ``MorbLMHTTPServer`` ready to ``serve_forever()``."""
    resolved_data = (
        Path(data_dir)
        if data_dir is not None
        else Path(os.environ.get("MORBLM_MOBILE_DATA_DIR", str(Path.home() / "CGE_DATA" / "mobile_chat")))
    )
    app = MorbLMMobileApp(
        data_dir=resolved_data,
        static_dir=static_dir,
        mobile_12gb=mobile_12gb,
        zsu_db_path=zsu_db_path,
        llm_bridge_config=llm_bridge_config,
        runtime=runtime,
    )
    return MorbLMHTTPServer((host, int(port)), app)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MorbLM v2.0 Mobile AI Chat Backend Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--lan", action="store_true", help="Bind to 0.0.0.0 for Fasolka LAN / Tailscale access")
    parser.add_argument("--mobile-12gb", action="store_true", help="Enable strict 12 GB Android mobile RAM budget mode")
    parser.add_argument("--data-dir", type=Path, default=None, help="SQLite DB & uploads directory")
    parser.add_argument("--static-dir", type=Path, default=None, help="PWA static directory (default: mobile_app/pwa)")
    parser.add_argument("--zsu-db", type=Path, default=None, help="Optional custom ZSU Statutes SQLite DB path")
    parser.add_argument("--ollama-url", default=None, help="Override Ollama URL")
    parser.add_argument("--openai-url", default=None, help="Override OpenAI-compatible llama-server URL")
    parser.add_argument("--tier1-model", default=None, help="Override Tier-1 LLM model name")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bind_host = "0.0.0.0" if args.lan else args.host

    bridge_cfg: LLMBridgeConfig | None = None
    if args.ollama_url or args.openai_url or args.tier1_model:
        bridge_cfg = LLMBridgeConfig(
            ollama_url=args.ollama_url or os.environ.get("MORBLM_OLLAMA_URL", "http://127.0.0.1:11434"),
            openai_base_url=args.openai_url or os.environ.get("MORBLM_OPENAI_URL", ""),
            model=args.tier1_model or os.environ.get("MORBLM_TIER1_MODEL", ""),
            context_length=4096 if args.mobile_12gb and not os.environ.get("MORBLM_TIER1_CTX") else int(os.environ.get("MORBLM_TIER1_CTX", "32768")),
        )

    srv = create_server(
        host=bind_host,
        port=args.port,
        data_dir=args.data_dir,
        static_dir=args.static_dir,
        mobile_12gb=args.mobile_12gb,
        zsu_db_path=args.zsu_db,
        llm_bridge_config=bridge_cfg,
    )
    actual_host, actual_port = srv.server_address[:2]
    print(f"[MorbLM Mobile v2.0] Listening on http://{actual_host}:{actual_port} (mobile_12gb={args.mobile_12gb})")
    if args.lan:
        print(f"[MorbLM Mobile v2.0] LAN/Tailscale mode enabled — open http://<device-ip>:{actual_port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[MorbLM Mobile v2.0] Shutting down cleanly...")
    finally:
        srv.server_close()
        srv.app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
