"""
Safe Offline Document Editor for MorbLM v2.0.

Provides non-destructive editing with automatic backups and unified diffs
(`difflib.unified_diff`) across `.txt`, `.md`, `.docx`, `.xlsx`, and `.pdf`,
plus structured Ukrainian report / рапорт / довідка DOCX generation.
"""

from __future__ import annotations

import difflib
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from morblm.documents.reader import DocumentReader, compute_sha256


class DocumentEditor:
    """
    Safe document editor with automatic backup creation and unified diff reporting.
    """

    def __init__(self, reader: DocumentReader | None = None) -> None:
        self.reader = reader or DocumentReader()

    @staticmethod
    def _create_backup(path: Path) -> str | None:
        """Create a timestamped sibling backup if target file already exists."""
        if not path.exists():
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bak = path.with_name(f"{path.name}.{ts}.bak")
        counter = 1
        while bak.exists():
            bak = path.with_name(f"{path.name}.{ts}_{counter}.bak")
            counter += 1
        shutil.copy2(path, bak)
        return str(bak)

    @staticmethod
    def _unified_diff_stats(
        text_a: str,
        text_b: str,
        *,
        fromfile: str,
        tofile: str,
        context_lines: int = 3,
    ) -> dict[str, Any]:
        lines_a = text_a.splitlines(keepends=True)
        lines_b = text_b.splitlines(keepends=True)
        diff_lines = list(
            difflib.unified_diff(
                lines_a,
                lines_b,
                fromfile=fromfile,
                tofile=tofile,
                n=context_lines,
            )
        )
        added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        hunks = sum(1 for ln in diff_lines if ln.startswith("@@"))
        ratio = difflib.SequenceMatcher(None, text_a, text_b).ratio()
        return {
            "unified_diff": "".join(diff_lines),
            "added_lines": added,
            "removed_lines": removed,
            "hunks": hunks,
            "similarity_ratio": round(ratio, 4),
            "identical": text_a == text_b,
        }

    # ------------------------------------------------------------------
    # 1. Text Replacement (.txt, .md, .docx)
    # ------------------------------------------------------------------

    def replace_text(
        self,
        src: str | Path,
        dst: str | Path,
        replacements: dict[str, str],
        *,
        backup: bool = True,
        regex: bool = False,
    ) -> dict[str, Any]:
        """
        Safely replace text in `.txt`, `.md`, or `.docx` files with automatic backup
        and unified diff output.
        """
        src_p = Path(src).expanduser().resolve()
        dst_p = Path(dst).expanduser().resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"Source file not found: {src_p}")

        ext = src_p.suffix.lower()
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        backup_path = self._create_backup(dst_p) if (backup and dst_p.exists()) else None

        counts: dict[str, int] = {k: 0 for k in replacements}

        if ext in (".txt", ".text", ".md", ".markdown", ".html", ".htm", ".json", ".csv", ".tsv"):
            old_text = src_p.read_text(encoding="utf-8")
            new_text = old_text
            for target, repl in replacements.items():
                if not target:
                    continue
                if regex:
                    new_text, n = re.subn(target, repl, new_text)
                else:
                    n = new_text.count(target)
                    new_text = new_text.replace(target, repl)
                counts[target] = n

            dst_p.write_text(new_text, encoding="utf-8")
            diff_info = self._unified_diff_stats(
                old_text, new_text, fromfile=src_p.name, tofile=dst_p.name
            )
            return {
                "ok": True,
                "src": str(src_p),
                "dst": str(dst_p),
                "format": ext.lstrip("."),
                "backup_path": backup_path,
                "replacements_applied": counts,
                "total_replacements": sum(counts.values()),
                "sha256": compute_sha256(dst_p),
                **diff_info,
            }

        if ext == ".docx":
            import docx

            before_text = self.reader.read(src_p).full_text
            doc = docx.Document(str(src_p))

            def _replace_in_paragraph(para: Any) -> None:
                for target, repl in replacements.items():
                    if not target:
                        continue
                    # Try run-level replacement first to preserve inline bold/italic styles
                    run_hit = False
                    for run in para.runs:
                        if not run.text:
                            continue
                        if regex:
                            updated, n = re.subn(target, repl, run.text)
                        else:
                            n = run.text.count(target)
                            updated = run.text.replace(target, repl)
                        if n > 0:
                            run.text = updated
                            counts[target] += n
                            run_hit = True
                    # Fallback if target spans across run boundaries
                    if not run_hit and para.text:
                        if regex:
                            updated, n = re.subn(target, repl, para.text)
                        else:
                            n = para.text.count(target)
                            updated = para.text.replace(target, repl)
                        if n > 0:
                            if para.runs:
                                para.runs[0].text = updated
                                for r in para.runs[1:]:
                                    r.text = ""
                            else:
                                para.text = updated
                            counts[target] += n

            for para in doc.paragraphs:
                _replace_in_paragraph(para)
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        for para in cell.paragraphs:
                            _replace_in_paragraph(para)

            doc.save(str(dst_p))
            after_text = self.reader.read(dst_p).full_text
            diff_info = self._unified_diff_stats(
                before_text, after_text, fromfile=src_p.name, tofile=dst_p.name
            )
            return {
                "ok": True,
                "src": str(src_p),
                "dst": str(dst_p),
                "format": "docx",
                "backup_path": backup_path,
                "replacements_applied": counts,
                "total_replacements": sum(counts.values()),
                "sha256": compute_sha256(dst_p),
                **diff_info,
            }

        raise ValueError(
            f"replace_text supports .txt, .md, .docx (and plain-text files); got '{ext}'"
        )

    # ------------------------------------------------------------------
    # 2. Structured DOCX Generation (Ukrainian Рапорт / Довідка / Звіт)
    # ------------------------------------------------------------------

    def generate_docx(
        self,
        dst: str | Path,
        title: str,
        sections: list[tuple[str, str]],
        metadata: dict[str, Any] | None = None,
        *,
        backup: bool = True,
    ) -> dict[str, Any]:
        """
        Generate a clean, UTF-8 Ukrainian-ready `.docx` document (supports
        рапорти, довідки, аналітичні звіти, протоколи).

        Args:
            dst: Output `.docx` path.
            title: Document title (e.g. "РАПОРТ" or "ДОВІДКА").
            sections: List of `(heading, body_text)` tuples.
            metadata: Optional dict with keys such as `author`, `recipient` / `кому`,
                      `sender` / `від`, `date` / `дата`, `doc_number` / `номер`,
                      `subject` / `тема`, `classification` / `гриф`, `signature` / `підпис`.
        """
        import docx
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Pt

        dst_p = Path(dst).expanduser().resolve()
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        backup_path = self._create_backup(dst_p) if (backup and dst_p.exists()) else None

        meta = dict(metadata or {})
        doc = docx.Document()

        # Configure clean Cyrillic-compatible default style
        normal_style = doc.styles["Normal"]
        normal_style.font.name = "Times New Roman"
        normal_style.font.size = Pt(12)

        # Populate core document properties
        doc.core_properties.title = title
        if meta.get("author") or meta.get("від"):
            doc.core_properties.author = str(meta.get("author") or meta.get("від"))
        if meta.get("subject") or meta.get("тема"):
            doc.core_properties.subject = str(meta.get("subject") or meta.get("тема"))
        if meta.get("comments"):
            doc.core_properties.comments = str(meta["comments"])

        # Optional classification header (top-right)
        classification = meta.get("classification") or meta.get("гриф")
        if classification:
            p_cls = doc.add_paragraph(str(classification))
            p_cls.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if p_cls.runs:
                p_cls.runs[0].bold = True

        # Optional Ukrainian рапорт header block ("Кому:" right-aligned)
        recipient = meta.get("recipient") or meta.get("кому")
        if recipient:
            p_rec = doc.add_paragraph(str(recipient))
            p_rec.alignment = WD_ALIGN_PARAGRAPH.RIGHT

        # Title
        h_title = doc.add_heading(title, level=0)
        h_title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Metadata summary block (date, number, sender, subject)
        meta_fields = [
            ("Дата", meta.get("date") or meta.get("дата")),
            ("Номер", meta.get("doc_number") or meta.get("номер")),
            ("Від", meta.get("sender") or meta.get("від") or meta.get("author")),
            ("Тема", meta.get("subject") or meta.get("тема")),
        ]
        meta_lines = [f"{label}: {val}" for label, val in meta_fields if val]
        if meta_lines:
            p_meta = doc.add_paragraph("\n".join(meta_lines))
            for run in p_meta.runs:
                run.italic = True

        # Sections
        for heading, body in sections:
            if heading:
                doc.add_heading(str(heading), level=1)
            if body:
                for block in re.split(r"\n\s*\n", str(body).strip()):
                    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
                    if not lines:
                        continue
                    # Render Markdown-style bullet lists cleanly
                    if all(ln.startswith(("- ", "* ", "• ")) for ln in lines):
                        for ln in lines:
                            doc.add_paragraph(ln[2:].strip(), style="List Bullet")
                    else:
                        doc.add_paragraph("\n".join(lines))

        # Optional signature block
        signature = meta.get("signature") or meta.get("підпис")
        if signature:
            p_sig = doc.add_paragraph(f"\n{signature}")
            p_sig.alignment = WD_ALIGN_PARAGRAPH.RIGHT

        doc.save(str(dst_p))
        return {
            "ok": True,
            "dst": str(dst_p),
            "title": title,
            "section_count": len(sections),
            "backup_path": backup_path,
            "sha256": compute_sha256(dst_p),
        }

    # ------------------------------------------------------------------
    # 3. Spreadsheet Cell Updates (.xlsx)
    # ------------------------------------------------------------------

    def update_xlsx_cells(
        self,
        src: str | Path,
        dst: str | Path,
        sheet_name: str,
        updates: dict[str, Any],
        *,
        backup: bool = True,
        create_sheet: bool = False,
    ) -> dict[str, Any]:
        """
        Update specific cells in an `.xlsx` sheet (e.g. `{"B2": 42, "C3": "Готово"}`),
        saving to `dst` with backup and unified diff stats.
        """
        import openpyxl

        src_p = Path(src).expanduser().resolve()
        dst_p = Path(dst).expanduser().resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"Workbook not found: {src_p}")

        dst_p.parent.mkdir(parents=True, exist_ok=True)
        backup_path = self._create_backup(dst_p) if (backup and dst_p.exists()) else None

        before_text = self.reader.read(src_p).full_text
        wb = openpyxl.load_workbook(str(src_p))
        try:
            if sheet_name not in wb.sheetnames:
                if create_sheet:
                    ws = wb.create_sheet(title=sheet_name)
                else:
                    raise KeyError(
                        f"Sheet '{sheet_name}' not found. Available: {wb.sheetnames}"
                    )
            else:
                ws = wb[sheet_name]

            changes: list[dict[str, Any]] = []
            for coord, new_val in updates.items():
                old_val = ws[coord].value
                ws[coord].value = new_val
                changes.append({"cell": coord, "old": old_val, "new": new_val})

            wb.save(str(dst_p))
        finally:
            wb.close()

        after_text = self.reader.read(dst_p).full_text
        diff_info = self._unified_diff_stats(
            before_text, after_text, fromfile=src_p.name, tofile=dst_p.name
        )
        return {
            "ok": True,
            "src": str(src_p),
            "dst": str(dst_p),
            "sheet_name": sheet_name,
            "backup_path": backup_path,
            "changes": changes,
            "updated_count": len(changes),
            "sha256": compute_sha256(dst_p),
            **diff_info,
        }

    # ------------------------------------------------------------------
    # 4. PDF Merge & Page Extraction
    # ------------------------------------------------------------------

    def merge_pdfs(
        self,
        src_paths: list[str | Path],
        dst: str | Path,
        *,
        backup: bool = True,
    ) -> dict[str, Any]:
        """Merge multiple PDF files into `dst` using `pypdf`."""
        import pypdf

        if not src_paths:
            raise ValueError("src_paths must contain at least one PDF file")

        resolved_srcs = [Path(p).expanduser().resolve() for p in src_paths]
        for p in resolved_srcs:
            if not p.exists():
                raise FileNotFoundError(f"PDF not found: {p}")

        dst_p = Path(dst).expanduser().resolve()
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        backup_path = self._create_backup(dst_p) if (backup and dst_p.exists()) else None

        writer = pypdf.PdfWriter()
        total_pages = 0
        for p in resolved_srcs:
            reader = pypdf.PdfReader(str(p))
            for page in reader.pages:
                writer.add_page(page)
                total_pages += 1

        with open(dst_p, "wb") as f:
            writer.write(f)

        return {
            "ok": True,
            "sources": [str(p) for p in resolved_srcs],
            "dst": str(dst_p),
            "total_pages": total_pages,
            "backup_path": backup_path,
            "sha256": compute_sha256(dst_p),
        }

    def extract_pdf_pages(
        self,
        src: str | Path,
        dst: str | Path,
        page_indices: list[int],
        *,
        one_indexed: bool = False,
        backup: bool = True,
    ) -> dict[str, Any]:
        """
        Extract specific pages from `src` PDF into `dst` using `pypdf`.

        Args:
            page_indices: 0-based page indices by default (or 1-based if `one_indexed=True`).
        """
        import pypdf

        src_p = Path(src).expanduser().resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"PDF not found: {src_p}")
        if not page_indices:
            raise ValueError("page_indices must not be empty")

        dst_p = Path(dst).expanduser().resolve()
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        backup_path = self._create_backup(dst_p) if (backup and dst_p.exists()) else None

        reader = pypdf.PdfReader(str(src_p))
        n_pages = len(reader.pages)
        writer = pypdf.PdfWriter()
        extracted: list[int] = []

        for raw_idx in page_indices:
            idx = raw_idx - 1 if one_indexed else raw_idx
            if idx < 0 or idx >= n_pages:
                raise IndexError(
                    f"Page index {raw_idx} out of range for PDF with {n_pages} pages"
                )
            writer.add_page(reader.pages[idx])
            extracted.append(idx)

        with open(dst_p, "wb") as f:
            writer.write(f)

        return {
            "ok": True,
            "src": str(src_p),
            "dst": str(dst_p),
            "extracted_pages": extracted,
            "total_pages": len(extracted),
            "backup_path": backup_path,
            "sha256": compute_sha256(dst_p),
        }

    # ------------------------------------------------------------------
    # 5. Structured Cross-Format File Diff
    # ------------------------------------------------------------------

    def diff_files(
        self,
        path_a: str | Path,
        path_b: str | Path,
        *,
        context_lines: int = 3,
    ) -> dict[str, Any]:
        """
        Compare any two readable documents (`.txt`, `.md`, `.docx`, `.pdf`, `.xlsx`, etc.)
        and return structured unified diff statistics.
        """
        doc_a = self.reader.read(path_a)
        doc_b = self.reader.read(path_b)
        diff_info = self._unified_diff_stats(
            doc_a.full_text,
            doc_b.full_text,
            fromfile=Path(doc_a.path).name,
            tofile=Path(doc_b.path).name,
            context_lines=context_lines,
        )
        return {
            "path_a": doc_a.path,
            "path_b": doc_b.path,
            "format_a": doc_a.format,
            "format_b": doc_b.format,
            "sha256_a": doc_a.sha256,
            "sha256_b": doc_b.sha256,
            "word_count_a": doc_a.word_count,
            "word_count_b": doc_b.word_count,
            **diff_info,
        }


__all__ = ["DocumentEditor"]
