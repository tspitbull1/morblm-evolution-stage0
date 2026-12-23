"""
Universal Offline Document Reader for MorbLM v2.0.

Reads `.pdf` (with optional OCR hook on empty/scanned pages), `.docx`
(paragraphs + tables), `.xlsx` (all sheets), `.csv`/`.tsv`, `.md`, `.txt`,
`.html` (stripping scripts/styles cleanly), and `.json` into a structured
`DocumentContent` object with SHA-256 provenance and word/character metrics.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable


def compute_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 64 KiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DocumentPage:
    """Represents a single page, sheet, or logical heading section of a document."""

    page_num: int
    text: str
    title: str = ""
    tables: list[list[list[str]]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    ocr_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_num": self.page_num,
            "title": self.title,
            "text": self.text,
            "tables": self.tables,
            "metadata": self.metadata,
            "ocr_applied": self.ocr_applied,
        }


@dataclass
class DocumentContent:
    """Structured parsed document with exact provenance and content stats."""

    path: str
    format: str
    pages: list[DocumentPage]
    full_text: str
    tables: list[dict[str, Any]]
    metadata: dict[str, Any]
    sha256: str
    word_count: int
    char_count: int

    @property
    def sections(self) -> list[DocumentPage]:
        """Alias for `pages` (useful for Markdown/DOCX section-oriented callers)."""
        return self.pages

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format": self.format,
            "pages": [p.to_dict() for p in self.pages],
            "full_text": self.full_text,
            "tables": self.tables,
            "metadata": self.metadata,
            "sha256": self.sha256,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


class _CleanHTMLParser(HTMLParser):
    """HTML text + table + metadata extractor that strips scripts and styles cleanly."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
    _BLOCK_TAGS = frozenset({
        "p", "div", "section", "article", "header", "footer", "main", "aside",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "br", "hr", "pre",
        "blockquote", "dt", "dd",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.text_parts: list[str] = []

        # Table extraction state
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cur_table: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []
        self.tables: list[list[list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "title":
            self._in_title = True
        elif t == "meta":
            name = attr_map.get("name") or attr_map.get("property")
            content = attr_map.get("content", "")
            if name and content:
                self.meta[name] = content

        if t == "table":
            self._in_table = True
            self._cur_table = []
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._cur_row = []
        elif t in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cur_cell = []

        if t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if t == "title":
            self._in_title = False
        elif t in ("td", "th") and self._in_cell:
            self._in_cell = False
            cell_txt = " ".join("".join(self._cur_cell).split())
            self._cur_row.append(cell_txt)
            self.text_parts.append(" | ")
        elif t == "tr" and self._in_row:
            self._in_row = False
            if any(c for c in self._cur_row):
                self._cur_table.append(self._cur_row)
            self.text_parts.append("\n")
        elif t == "table" and self._in_table:
            self._in_table = False
            if self._cur_table:
                self.tables.append(self._cur_table)
            self._cur_table = []

        if t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._in_cell:
            self._cur_cell.append(data)
        self.text_parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self.text_parts)
        lines = [" ".join(ln.split()).strip(" |") for ln in raw.splitlines()]
        non_empty = [ln for ln in lines if ln]
        return "\n".join(non_empty)


def _decode_text_bytes(raw: bytes, encoding: str = "utf-8") -> tuple[str, str]:
    """Decode text file bytes safely with UTF-8 / CP1251 / Latin-1 fallbacks."""
    tried = []
    for enc in (f"{encoding}-sig" if encoding.lower() == "utf-8" else encoding, "utf-8", "cp1251", "latin-1"):
        if enc in tried:
            continue
        tried.append(enc)
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def _format_table_rows(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows if any(c.strip() for c in row))


def _flatten_json(obj: Any, prefix: str = "") -> list[str]:
    """Render arbitrary JSON into searchable human-readable key: value lines."""
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                lines.extend(_flatten_json(v, key))
            else:
                lines.append(f"{key}: {v}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            key = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            if isinstance(item, (dict, list)):
                lines.extend(_flatten_json(item, key))
            else:
                lines.append(f"{key}: {item}")
    else:
        lines.append(f"{prefix}: {obj}" if prefix else str(obj))
    return lines


def _extract_md_tables(md_text: str) -> list[list[list[str]]]:
    """Extract standard GitHub-flavored Markdown pipe tables."""
    tables: list[list[list[str]]] = []
    lines = md_text.splitlines()
    i = 0
    sep_re = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
    while i < len(lines) - 1:
        if "|" in lines[i] and sep_re.match(lines[i + 1]):
            rows: list[list[str]] = []
            header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row)
                i += 1
            if rows:
                tables.append(rows)
        else:
            i += 1
    return tables


class DocumentReader:
    """
    Unified offline document reader supporting PDF, DOCX, XLSX, CSV, TSV, MD, TXT, HTML, JSON.
    """

    SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
        ".pdf", ".docx", ".xlsx", ".csv", ".tsv", ".md", ".markdown",
        ".txt", ".text", ".html", ".htm", ".json",
    })

    def __init__(
        self,
        ocr_fn: Callable[[Path, int], str] | None = None,
        encoding: str = "utf-8",
    ) -> None:
        """
        Args:
            ocr_fn: Optional OCR callback invoked as `ocr_fn(pdf_path, page_idx_0based)`
                    whenever a PDF page extracts empty text.
            encoding: Preferred text encoding for plain-text formats.
        """
        self.ocr_fn = ocr_fn
        self.encoding = encoding

    def read(
        self,
        path: str | Path,
        *,
        ocr_fn: Callable[[Path, int], str] | None = None,
    ) -> DocumentContent:
        """Read a supported file into a structured `DocumentContent` object."""
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Document not found: {p}")
        if not p.is_file():
            raise ValueError(f"Path is not a file: {p}")

        ext = p.suffix.lower()
        sha256 = compute_sha256(p)
        active_ocr = ocr_fn if ocr_fn is not None else self.ocr_fn

        if ext == ".pdf":
            fmt, pages, tables, meta = self._read_pdf(p, active_ocr)
        elif ext == ".docx":
            fmt, pages, tables, meta = self._read_docx(p)
        elif ext == ".xlsx":
            fmt, pages, tables, meta = self._read_xlsx(p)
        elif ext in (".csv", ".tsv"):
            fmt, pages, tables, meta = self._read_csv(p, delimiter="\t" if ext == ".tsv" else None)
        elif ext in (".md", ".markdown"):
            fmt, pages, tables, meta = self._read_markdown(p)
        elif ext in (".html", ".htm"):
            fmt, pages, tables, meta = self._read_html(p)
        elif ext == ".json":
            fmt, pages, tables, meta = self._read_json(p)
        elif ext in (".txt", ".text", ".log", ".ini", ".cfg", ".yaml", ".yml"):
            fmt, pages, tables, meta = self._read_txt(p)
        else:
            raise ValueError(
                f"Unsupported document format '{ext}' for {p.name}. "
                f"Supported: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        meta.setdefault("filename", p.name)
        meta.setdefault("size_bytes", p.stat().st_size)

        full_text = "\n\n".join(pg.text for pg in pages if pg.text.strip()).strip()
        word_count = len(re.findall(r"\S+", full_text))
        char_count = len(full_text)

        return DocumentContent(
            path=str(p),
            format=fmt,
            pages=pages,
            full_text=full_text,
            tables=tables,
            metadata=meta,
            sha256=sha256,
            word_count=word_count,
            char_count=char_count,
        )

    def _read_pdf(
        self,
        path: Path,
        ocr_fn: Callable[[Path, int], str] | None,
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        import pypdf

        reader = pypdf.PdfReader(str(path))
        meta: dict[str, Any] = {"num_pages": len(reader.pages)}
        raw_meta = reader.metadata or {}
        for k, v in raw_meta.items():
            clean_k = str(k).lstrip("/").lower()
            if v is not None:
                meta[clean_k] = str(v)

        pages: list[DocumentPage] = []
        for idx, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            ocr_applied = False
            page_meta: dict[str, Any] = {}
            if not txt and ocr_fn is not None:
                try:
                    ocr_txt = ocr_fn(path, idx)
                    if ocr_txt and str(ocr_txt).strip():
                        txt = str(ocr_txt).strip()
                        ocr_applied = True
                except Exception as exc:
                    page_meta["ocr_error"] = str(exc)

            pages.append(
                DocumentPage(
                    page_num=idx + 1,
                    title=f"Page {idx + 1}",
                    text=txt,
                    metadata=page_meta,
                    ocr_applied=ocr_applied,
                )
            )
        return "pdf", pages, [], meta

    def _read_docx(
        self, path: Path
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        import docx

        doc = docx.Document(str(path))
        cp = doc.core_properties
        meta: dict[str, Any] = {
            "title": cp.title or "",
            "author": cp.author or "",
            "subject": cp.subject or "",
            "comments": cp.comments or "",
            "created": cp.created.isoformat() if cp.created else "",
            "modified": cp.modified.isoformat() if cp.modified else "",
            "paragraph_count": len(doc.paragraphs),
            "table_count": len(doc.tables),
        }

        # Group paragraphs by Heading styles into logical sections
        sections: list[tuple[str, list[str]]] = []
        cur_title = cp.title or path.stem
        cur_lines: list[str] = []

        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading") or style_name.lower() == "title":
                if cur_lines:
                    sections.append((cur_title, cur_lines))
                    cur_lines = []
                cur_title = txt
                cur_lines.append(txt)
            else:
                cur_lines.append(txt)

        if cur_lines or not sections:
            sections.append((cur_title, cur_lines))

        tables: list[dict[str, Any]] = []
        table_texts: list[str] = []
        for t_idx, tbl in enumerate(doc.tables):
            rows: list[list[str]] = []
            for row in tbl.rows:
                rows.append([" ".join(cell.text.split()) for cell in row.cells])
            if rows:
                tables.append({"page": len(sections), "title": f"Table {t_idx + 1}", "rows": rows})
                table_texts.append(_format_table_rows(rows))

        pages: list[DocumentPage] = []
        for idx, (sec_title, lines) in enumerate(sections, start=1):
            sec_text = "\n".join(lines)
            sec_tables: list[list[list[str]]] = []
            if idx == len(sections) and table_texts:
                sec_text = (sec_text + "\n\n" + "\n\n".join(table_texts)).strip()
                sec_tables = [t["rows"] for t in tables]
            pages.append(
                DocumentPage(
                    page_num=idx,
                    title=sec_title,
                    text=sec_text,
                    tables=sec_tables,
                )
            )
        return "docx", pages, tables, meta

    def _read_xlsx(
        self, path: Path
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        import openpyxl

        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        try:
            meta: dict[str, Any] = {
                "sheet_names": list(wb.sheetnames),
                "sheet_count": len(wb.sheetnames),
            }
            pages: list[DocumentPage] = []
            tables: list[dict[str, Any]] = []

            for idx, sheet_name in enumerate(wb.sheetnames, start=1):
                ws = wb[sheet_name]
                rows: list[list[str]] = []
                for row in ws.iter_rows(values_only=True):
                    str_row = ["" if v is None else str(v).strip() for v in row]
                    if any(str_row):
                        # Trim trailing empty cells for cleanliness
                        while str_row and not str_row[-1]:
                            str_row.pop()
                        rows.append(str_row)

                table_txt = _format_table_rows(rows)
                page_txt = f"# {sheet_name}\n{table_txt}".strip() if table_txt else f"# {sheet_name}"
                if rows:
                    tables.append({"page": idx, "title": sheet_name, "rows": rows})
                pages.append(
                    DocumentPage(
                        page_num=idx,
                        title=sheet_name,
                        text=page_txt,
                        tables=[rows] if rows else [],
                        metadata={"row_count": len(rows)},
                    )
                )
        finally:
            wb.close()

        return "xlsx", pages, tables, meta

    def _read_csv(
        self, path: Path, delimiter: str | None = None
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        raw_text, used_enc = _decode_text_bytes(path.read_bytes(), self.encoding)
        fmt = "tsv" if delimiter == "\t" else "csv"

        if delimiter is None:
            sample = raw_text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ";" if sample.count(";") > sample.count(",") else ","

        reader = csv.reader(io.StringIO(raw_text), delimiter=delimiter)
        rows = [[c.strip() for c in row] for row in reader if any(c.strip() for c in row)]

        table_txt = _format_table_rows(rows)
        meta: dict[str, Any] = {
            "encoding": used_enc,
            "delimiter": delimiter,
            "row_count": len(rows),
            "column_count": len(rows[0]) if rows else 0,
        }
        tables = [{"page": 1, "title": path.stem, "rows": rows}] if rows else []
        pages = [
            DocumentPage(
                page_num=1,
                title=path.stem,
                text=table_txt,
                tables=[rows] if rows else [],
            )
        ]
        return fmt, pages, tables, meta

    def _read_markdown(
        self, path: Path
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        raw_text, used_enc = _decode_text_bytes(path.read_bytes(), self.encoding)
        meta: dict[str, Any] = {"encoding": used_enc}

        body = raw_text
        # Extract simple YAML frontmatter if present
        if body.startswith("---\n"):
            end_idx = body.find("\n---\n", 4)
            if end_idx != -1:
                fm_block = body[4:end_idx]
                for ln in fm_block.splitlines():
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        meta[k.strip()] = v.strip().strip("\"'")
                body = body[end_idx + 5 :]

        # Split into sections by Markdown headings (# .. ######)
        heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
        sections: list[tuple[str, list[str]]] = []
        cur_title = meta.get("title", path.stem)
        cur_lines: list[str] = []

        for ln in body.splitlines():
            m = heading_re.match(ln)
            if m:
                if cur_lines and any(x.strip() for x in cur_lines):
                    sections.append((cur_title, cur_lines))
                    cur_lines = []
                cur_title = m.group(2).strip()
                cur_lines.append(ln)
            else:
                cur_lines.append(ln)

        if cur_lines or not sections:
            sections.append((cur_title, cur_lines))

        pages: list[DocumentPage] = []
        all_tables: list[dict[str, Any]] = []
        for idx, (title, lines) in enumerate(sections, start=1):
            sec_text = "\n".join(lines).strip()
            sec_tables = _extract_md_tables(sec_text)
            for t_i, rows in enumerate(sec_tables):
                all_tables.append({"page": idx, "title": f"{title} (Table {t_i + 1})", "rows": rows})
            pages.append(
                DocumentPage(
                    page_num=idx,
                    title=title,
                    text=sec_text,
                    tables=sec_tables,
                )
            )
        return "md", pages, all_tables, meta

    def _read_html(
        self, path: Path
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        raw_text, used_enc = _decode_text_bytes(path.read_bytes(), self.encoding)
        parser = _CleanHTMLParser()
        parser.feed(raw_text)
        parser.close()

        title = " ".join("".join(parser.title_parts).split())
        meta: dict[str, Any] = {"encoding": used_enc, "title": title, **parser.meta}
        clean_text = parser.get_text()
        tables = [
            {"page": 1, "title": f"Table {i + 1}", "rows": rows}
            for i, rows in enumerate(parser.tables)
        ]
        pages = [
            DocumentPage(
                page_num=1,
                title=title or path.stem,
                text=clean_text,
                tables=parser.tables,
            )
        ]
        return "html", pages, tables, meta

    def _read_json(
        self, path: Path
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        raw_text, used_enc = _decode_text_bytes(path.read_bytes(), self.encoding)
        data = json.loads(raw_text)
        meta: dict[str, Any] = {
            "encoding": used_enc,
            "json_type": type(data).__name__,
        }
        if isinstance(data, dict):
            meta["top_level_keys"] = list(data.keys())[:50]
        elif isinstance(data, list):
            meta["item_count"] = len(data)

        flat_text = "\n".join(_flatten_json(data))
        pages = [DocumentPage(page_num=1, title=path.stem, text=flat_text)]
        return "json", pages, [], meta

    def _read_txt(
        self, path: Path
    ) -> tuple[str, list[DocumentPage], list[dict[str, Any]], dict[str, Any]]:
        raw_text, used_enc = _decode_text_bytes(path.read_bytes(), self.encoding)
        meta: dict[str, Any] = {"encoding": used_enc}
        chunks = raw_text.split("\f") if "\f" in raw_text else [raw_text]
        pages = [
            DocumentPage(page_num=i, title=f"Page {i}" if len(chunks) > 1 else path.stem, text=c.strip())
            for i, c in enumerate(chunks, start=1)
        ]
        return "txt", pages, [], meta


__all__ = ["DocumentPage", "DocumentContent", "DocumentReader", "compute_sha256"]
