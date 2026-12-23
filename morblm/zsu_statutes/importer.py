"""Offline & online importer for full official ZSU Statutes texts into SQLite FTS5.

Supports:
- Local `.txt`, `.html`/`.htm`, and `.pdf` (via `pypdf`) files.
- Optional online fetching from official `zakon.rada.gov.ua` pages.
- Hierarchical Ukrainian legal structure splitting (`Частина` / `Розділ` / `Глава` / `Стаття`).
- SHA-256 integrity hashing of source files and generated SQLite DB (`CGE_DATA/zsu_statutes.sqlite`),
  plus JSON manifest generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from morblm.zsu_statutes.builtin_data import STATUTES_METADATA
from morblm.zsu_statutes.kb import ZSUStatutesKB, resolve_statute_code

DEFAULT_DB_PATH = Path("CGE_DATA") / "zsu_statutes.sqlite"
DEFAULT_MANIFEST_PATH = Path("CGE_DATA") / "zsu_statutes_manifest.json"

_PART_RE = re.compile(r"^(ЧАСТИНА|Частина)\s+([IVXLCDM\d]+[\.\s\-—:].*|[IVXLCDM\d]+)$")
_SECTION_RE = re.compile(r"^(РОЗДІЛ|Розділ)\s+([IVXLCDM\d]+[\.\s\-—:].*|[IVXLCDM\d]+)$")
_CHAPTER_RE = re.compile(r"^(ГЛАВА|Глава)\s+([IVXLCDM\d]+[\.\s\-—:].*|[IVXLCDM\d]+)$")
_APPENDIX_RE = re.compile(r"^(ДОДАТОК|Додаток)\s+([IVXLCDM\d]+[\.\s\-—:].*|[IVXLCDM\d]+)$")

# Explicit "Стаття 11." / "Стаття 11-1." / "Ст. 11."
_EXPLICIT_ARTICLE_RE = re.compile(
    r"^(?:Стаття|СТАТТЯ|Ст\.)\s*(\d+(?:[-–]\d+)?)\s*\.?\s*(.*)$"
)

# Official zakon.rada.gov.ua ZSU Statute format: "11. Необхідність виконання завдань..."
_NUMBERED_ARTICLE_RE = re.compile(
    r"^(\d+(?:[-–]\d+)?)\.\s+([А-ЯІЇЄҐ«\"(].+)$"
)


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text converter preserving structural line breaks."""

    _BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "header", "footer", "blockquote", "pre",
    }
    _SKIP_TAGS = {"script", "style", "noscript", "head", "nav"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_text_from_html(html_content: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html_content)
    parser.close()
    return parser.get_text()


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to import PDF statute files; install it in .venv."
        ) from exc

    reader = PdfReader(str(pdf_path))
    pages: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(txt)
    return "\n".join(pages)


def read_statute_source(file_path: str | Path) -> tuple[str, str]:
    """Read local `.txt`, `.html`/`.htm`, or `.pdf` file and return (plain_text, sha256)."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Statute source file not found: {p}")

    digest = sha256_file(p)
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        return extract_text_from_pdf(p), digest

    raw_bytes = p.read_bytes()
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("cp1251", errors="replace")

    if suffix in (".html", ".htm"):
        return extract_text_from_html(decoded), digest
    return decoded, digest


def _derive_article_title(article_num: str, first_line: str, body: str) -> str:
    """Derive a concise title for an imported article."""
    candidate = first_line.strip()
    if 4 <= len(candidate) <= 140 and not candidate.endswith(","):
        # If first line looks like a heading (short sentence or phrase without terminal period mid-text)
        first_sent = re.split(r"(?<=[.!?])\s+", candidate, maxsplit=1)[0]
        if len(first_sent) <= 120:
            return first_sent.rstrip(".")
    snippet = re.sub(r"\s+", " ", body).strip()[:96]
    if len(body) > 96:
        snippet = snippet.rsplit(" ", 1)[0] + "..."
    return snippet or f"Стаття {article_num}"


def parse_statute_text(text: str, statute_code: str) -> list[dict[str, Any]]:
    """Split Ukrainian statute text by Частина / Розділ / Глава / Стаття into structured articles."""
    code = resolve_statute_code(statute_code)
    if not code:
        raise ValueError(f"Unknown statute code: {statute_code}")

    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    current_part = ""
    current_section = ""
    current_chapter = ""

    parsed: list[dict[str, Any]] = []
    current_art_num: str | None = None
    current_art_first_line = ""
    current_art_lines: list[str] = []
    seen_major_nums: list[int] = []

    def _flush() -> None:
        nonlocal current_art_num, current_art_first_line, current_art_lines
        if current_art_num is None:
            return
        body = re.sub(r"\s+", " ", " ".join(current_art_lines)).strip()
        if body:
            sec_parts = [p for p in (current_part, current_section) if p]
            section_str = " / ".join(sec_parts) if sec_parts else "Загальні положення"
            title = _derive_article_title(current_art_num, current_art_first_line, body)
            parsed.append(
                {
                    "statute_code": code,
                    "article_num": current_art_num.replace("–", "-"),
                    "section": section_str,
                    "chapter": current_chapter,
                    "title": title,
                    "text": body,
                    "keywords": f"{code.lower()} стаття {current_art_num}",
                }
            )
        current_art_num = None
        current_art_first_line = ""
        current_art_lines = []

    for idx, line in enumerate(lines):
        # Check hierarchical structure headers
        if _PART_RE.match(line):
            _flush()
            current_part = line
            continue
        if _SECTION_RE.match(line):
            _flush()
            current_section = line
            current_chapter = ""
            continue
        if _CHAPTER_RE.match(line):
            _flush()
            current_chapter = line
            continue
        if _APPENDIX_RE.match(line):
            _flush()
            current_section = line
            current_chapter = ""
            continue

        # Explicit "Стаття N." match
        m_exp = _EXPLICIT_ARTICLE_RE.match(line)
        if m_exp:
            _flush()
            art_num = m_exp.group(1).replace("–", "-")
            rest = m_exp.group(2).strip()
            current_art_num = art_num
            current_art_first_line = rest
            current_art_lines = [rest] if rest else []
            major = int(art_num.split("-")[0])
            seen_major_nums.append(major)
            continue

        # Official Rada numbered article match: "11. Текст..."
        m_num = _NUMBERED_ARTICLE_RE.match(line)
        if m_num:
            art_num = m_num.group(1).replace("–", "-")
            rest = m_num.group(2).strip()
            major = int(art_num.split("-")[0])
            # Sanity check: avoid mistaking small inline list items (e.g. "1. Пункт") inside article 195
            # for a new article unless it's advancing or the first article in the document.
            last_major = seen_major_nums[-1] if seen_major_nums else 0
            is_plausible_article = (
                not seen_major_nums
                or (major > last_major and major <= last_major + 150)
                or (major == last_major and "-" in art_num)
            )
            if is_plausible_article:
                _flush()
                current_art_num = art_num
                current_art_first_line = rest
                current_art_lines = [rest]
                seen_major_nums.append(major)
                continue

        # Continuation line for active article (or heading subtitle right after Розділ/Глава)
        if current_art_num is not None:
            current_art_lines.append(line)
        else:
            # Attach descriptive subtitle to current section/chapter if short
            if len(line) <= 140:
                if current_chapter and len(current_chapter) < 40:
                    current_chapter = f"{current_chapter}. {line}"
                elif current_section and len(current_section) < 40:
                    current_section = f"{current_section}. {line}"

    _flush()

    # Deduplicate if an article number appeared twice (e.g. table of contents + body): keep longest body
    dedup: dict[str, dict[str, Any]] = {}
    for art in parsed:
        key = art["article_num"]
        if key not in dedup or len(art["text"]) > len(dedup[key]["text"]):
            dedup[key] = art
    return list(dedup.values())


@dataclass
class ImportReport:
    statute_code: str
    source: str
    source_sha256: str
    articles_parsed: int
    articles_imported: int


class ZSUStatutesImporter:
    """Imports full or supplemental ZSU statute texts from files or zakon.rada.gov.ua into SQLite FTS5."""

    def fetch_from_rada(self, statute_code: str, timeout: int = 20) -> tuple[str, str, str]:
        """Fetch official statute page from zakon.rada.gov.ua; returns (plain_text, sha256, url)."""
        code = resolve_statute_code(statute_code)
        if not code:
            raise ValueError(f"Unknown statute code: {statute_code}")
        meta = STATUTES_METADATA[code]
        candidate_urls = [
            f"https://zakon.rada.gov.ua/laws/show/{meta.rada_doc_id}/print",
            meta.source_url,
        ]
        last_err: Exception | None = None
        for url in candidate_urls:
            req = Request(
                url,
                headers={
                    "User-Agent": "MorbLM-v2-ZSU-Statutes-Importer/2.0 (+offline-kb)",
                    "Accept-Language": "uk-UA,uk;q=0.9",
                },
            )
            try:
                with urlopen(req, timeout=timeout) as resp:
                    raw = resp.read()
                digest = sha256_bytes(raw)
                html_str = raw.decode("utf-8", errors="replace")
                return extract_text_from_html(html_str), digest, url
            except (URLError, TimeoutError, OSError) as exc:
                last_err = exc
        raise RuntimeError(
            f"Failed to fetch {code} from zakon.rada.gov.ua (offline or blocked): {last_err}"
        ) from last_err

    def import_text(
        self,
        text: str,
        statute_code: str,
        kb: ZSUStatutesKB,
        source_label: str = "inline_text",
        source_sha256: str | None = None,
        replace_statute: bool = True,
    ) -> ImportReport:
        code = resolve_statute_code(statute_code)
        if not code:
            raise ValueError(f"Unknown statute code: {statute_code}")

        digest = source_sha256 or sha256_bytes(text.encode("utf-8"))
        articles = parse_statute_text(text, code)
        if not articles:
            raise ValueError(
                f"No articles could be parsed for statute {code} from {source_label}."
            )

        imported = kb.upsert_articles(
            articles,
            source_type=f"imported:{source_label}",
            replace_statute_code=code if replace_statute else None,
        )
        kb.conn.execute(
            "UPDATE statutes SET sha256=?, updated_at=? WHERE code=?",
            (digest, datetime.now(timezone.utc).isoformat(), code),
        )
        kb.conn.commit()
        return ImportReport(
            statute_code=code,
            source=source_label,
            source_sha256=digest,
            articles_parsed=len(articles),
            articles_imported=imported,
        )

    def import_file(
        self,
        file_path: str | Path,
        statute_code: str,
        kb: ZSUStatutesKB,
        replace_statute: bool = True,
    ) -> ImportReport:
        text, digest = read_statute_source(file_path)
        return self.import_text(
            text=text,
            statute_code=statute_code,
            kb=kb,
            source_label=str(file_path),
            source_sha256=digest,
            replace_statute=replace_statute,
        )

    def import_from_rada(
        self,
        statute_code: str,
        kb: ZSUStatutesKB,
        timeout: int = 20,
        replace_statute: bool = True,
    ) -> ImportReport:
        text, digest, url = self.fetch_from_rada(statute_code, timeout=timeout)
        return self.import_text(
            text=text,
            statute_code=statute_code,
            kb=kb,
            source_label=url,
            source_sha256=digest,
            replace_statute=replace_statute,
        )

    def build_database(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        source_files: dict[str, str | Path] | None = None,
        fetch_online: bool = False,
        include_builtin: bool = True,
        manifest_path: str | Path | None = None,
        timeout: int = 20,
    ) -> dict[str, Any]:
        """Build the SQLite FTS5 database, compute SHA-256, and write a manifest JSON."""
        db_p = Path(db_path)
        db_p.parent.mkdir(parents=True, exist_ok=True)
        if db_p.exists():
            db_p.unlink()

        kb = ZSUStatutesKB(db_path=db_p, auto_load_builtin=include_builtin)
        reports: list[dict[str, Any]] = []
        fetch_errors: dict[str, str] = {}

        try:
            # 1) Optional online fetch from zakon.rada.gov.ua
            if fetch_online:
                for code in STATUTES_METADATA:
                    if source_files and code in source_files:
                        continue
                    try:
                        rep = self.import_from_rada(code, kb=kb, timeout=timeout, replace_statute=True)
                        reports.append(
                            {
                                "statute_code": rep.statute_code,
                                "source": rep.source,
                                "source_sha256": rep.source_sha256,
                                "articles_parsed": rep.articles_parsed,
                                "articles_imported": rep.articles_imported,
                            }
                        )
                    except Exception as exc:
                        fetch_errors[code] = str(exc)

            # 2) Local source files override builtin or online for specified statutes
            if source_files:
                for raw_code, fpath in source_files.items():
                    rep = self.import_file(fpath, raw_code, kb=kb, replace_statute=True)
                    reports.append(
                        {
                            "statute_code": rep.statute_code,
                            "source": rep.source,
                            "source_sha256": rep.source_sha256,
                            "articles_parsed": rep.articles_parsed,
                            "articles_imported": rep.articles_imported,
                        }
                    )

            kb.conn.execute("VACUUM")
            kb.conn.commit()
            kb_stats = kb.stats()
            statutes_info = kb.list_statutes()
        finally:
            kb.close()

        db_sha256 = sha256_file(db_p)
        manifest: dict[str, Any] = {
            "schema_version": "morblm-zsu-statutes-v2.0",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "db_path": str(db_p),
            "db_sha256": db_sha256,
            "db_size_bytes": db_p.stat().st_size,
            "total_articles": kb_stats["articles_count"],
            "articles_per_statute": kb_stats["articles_per_statute"],
            "fts5_enabled": True,
            "sqlite_version": kb_stats["sqlite_version"],
            "statutes": [
                {
                    "code": s["code"],
                    "title": s["title"],
                    "law_number": s["law_number"],
                    "status": s["status"],
                    "superseded_by": s["superseded_by"],
                    "valid_from": s["valid_from"],
                    "valid_to": s["valid_to"],
                    "article_count": s["article_count"],
                    "source_sha256": s["sha256"],
                }
                for s in statutes_info
            ],
            "imported_sources": reports,
            "fetch_errors": fetch_errors,
        }

        m_path = Path(manifest_path) if manifest_path else db_p.parent / "zsu_statutes_manifest.json"
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(m_path)
        return manifest
