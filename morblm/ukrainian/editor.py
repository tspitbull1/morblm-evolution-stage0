"""
Ukrainian & Bilingual Text Editor for MorbLM v2.0.

Provides deterministic offline proofreading, TF-IDF/position extractive
summarization (for Ukrainian and English), and readable line/word diffs.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from morblm.ukrainian.nlp import (
    _EN_STOPWORDS,
    _UK_STOPWORDS,
    normalize_ukrainian,
    ukrainian_stem,
)

# Abbreviations that should not trigger sentence splitting
_ABBREV_ENDINGS = (
    "ст.", "ч.", "п.", "пп.", "абз.", "розд.", "гл.", "дод.",
    "р.", "рр.", "м.", "с.", "смт.", "обл.", "вул.", "буд.", "кв.",
    "т.д.", "т.ін.", "т.п.", "н.п.", "в.о.", "тис.", "млн.", "млрд.",
    "mr.", "mrs.", "ms.", "dr.", "prof.", "etc.", "e.g.", "i.e.", "vs.", "fig.",
)

_DUP_WORD_RE = re.compile(
    r"\b([А-Яа-яЄєІіЇїҐґA-Za-z][А-Яа-яЄєІіЇїҐґA-Za-z'-]{0,})\s+\1\b",
    re.IGNORECASE,
)
_REPEAT_PUNCT_RE = re.compile(r"([,;:])\1+")
_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_MISSING_SPACE_AFTER_PUNCT_RE = re.compile(
    r"([,;:!?])([А-Яа-яЄєІіЇїҐґA-Za-z])"
)
_SPACE_INSIDE_PARENS_OPEN_RE = re.compile(r"([(\[«])\s+")
_SPACE_INSIDE_PARENS_CLOSE_RE = re.compile(r"\s+([)\]»])")
_INLINE_HYPHEN_DASH_RE = re.compile(r"(?<=\s)-(?=\s)")
_TOKEN_RE = re.compile(r"[А-Яа-яЄєІіЇїҐґA-Za-z]+(?:'[А-Яа-яЄєІіЇїҐґ]+)*")


@dataclass
class ProofreadResult:
    """Structured result of UkrainianTextEditor.proofread()."""

    original: str
    corrected: str
    edits: list[dict[str, Any]] = field(default_factory=list)
    edit_count: int = 0
    changed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "corrected": self.corrected,
            "edits": self.edits,
            "edit_count": self.edit_count,
            "changed": self.changed,
        }

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return ("original", "corrected", "edits", "edit_count", "changed")


class UkrainianTextEditor:
    """Offline proofreading, extractive summarization, and diffing for Ukrainian & English."""

    def proofread(self, text: str) -> ProofreadResult:
        """
        Clean and proofread Ukrainian/English text deterministically.

        Fixes:
          - Apostrophe unification (’ / ʼ / ` -> ')
          - Latin i/I lookalikes inside Cyrillic words
          - Spacing before/after punctuation and inside brackets/quotes
          - Repeated punctuation (,, ;; ..)
          - Duplicate consecutive words ("і і" -> "і")
          - Standalone spaced hyphen (" - " -> " — ")
        """
        if not text:
            return ProofreadResult(original="", corrected="", edits=[], edit_count=0, changed=False)

        edits: list[dict[str, Any]] = []
        current = text

        def _apply_rule(rule_name: str, new_text: str, detail: str = "") -> None:
            nonlocal current
            if new_text != current:
                edits.append({
                    "rule": rule_name,
                    "detail": detail,
                    "before_preview": current[:120],
                    "after_preview": new_text[:120],
                })
                current = new_text

        # 1. Apostrophe, lookalikes, NBSP, zero-width, basic whitespace
        step1 = normalize_ukrainian(current, asr_cleanup=False, fix_lookalikes=True)
        _apply_rule("ukrainian_normalization", step1, "Normalized apostrophes, lookalikes, and spacing")

        # 2. Duplicate consecutive words (iterate up to 3x for triple repeats)
        dup_matches: list[str] = []

        def _dedup_sub(m: re.Match[str]) -> str:
            dup_matches.append(m.group(0))
            return m.group(1)

        step2 = current
        for _ in range(3):
            nxt = _DUP_WORD_RE.sub(_dedup_sub, step2)
            if nxt == step2:
                break
            step2 = nxt
        if dup_matches:
            _apply_rule(
                "duplicate_word",
                step2,
                f"Removed duplicate words: {', '.join(dup_matches[:5])}",
            )

        # 3. Repeated punctuation (,, ;; .. -> single, preserving ellipsis ...)
        step3 = _REPEAT_PUNCT_RE.sub(r"\1", current)
        step3 = _DOUBLE_DOT_RE.sub(".", step3)
        _apply_rule("repeated_punctuation", step3, "Collapsed repeated punctuation marks")

        # 4. Missing space after punctuation (comma, semicolon, colon, !, ?) before letters
        step4 = _MISSING_SPACE_AFTER_PUNCT_RE.sub(r"\1 \2", current)
        _apply_rule("missing_space_after_punctuation", step4, "Inserted missing space after punctuation")

        # 5. Spaces immediately inside brackets / guillemets
        step5 = _SPACE_INSIDE_PARENS_OPEN_RE.sub(r"\1", current)
        step5 = _SPACE_INSIDE_PARENS_CLOSE_RE.sub(r"\1", step5)
        _apply_rule("bracket_spacing", step5, "Removed stray spaces inside brackets/quotes")

        # 6. Spaced hyphen -> typographic em-dash
        step6 = _INLINE_HYPHEN_DASH_RE.sub("—", current)
        _apply_rule("dash_typography", step6, "Replaced spaced hyphen with em-dash")

        return ProofreadResult(
            original=text,
            corrected=current,
            edits=edits,
            edit_count=len(edits),
            changed=(current != text),
        )

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """Split Ukrainian/English text into sentences while respecting abbreviations."""
        if not text or not text.strip():
            return []

        cleaned = normalize_ukrainian(text, asr_cleanup=False, fix_lookalikes=False)
        sentences: list[str] = []
        for para in cleaned.split("\n"):
            para = para.strip()
            if not para:
                continue
            # Split at sentence-ending punctuation followed by whitespace + uppercase/digit/quote
            parts = re.split(r"(?<=[.!?…])\s+(?=[А-ЯЄІЇҐA-Z0-9«\"(\[])", para)
            buf = ""
            for part in parts:
                if buf:
                    buf = f"{buf} {part}"
                else:
                    buf = part
                low_buf = buf.rstrip().lower()
                if any(low_buf.endswith(abbr) for abbr in _ABBREV_ENDINGS):
                    continue
                sentences.append(buf.strip())
                buf = ""
            if buf.strip():
                sentences.append(buf.strip())
        return sentences

    def summarize_extractive(self, text: str, max_sentences: int = 3) -> str:
        """
        Fast, deterministic TF-IDF + position + redundancy-penalized extractive
        summarizer supporting Ukrainian and English text.
        """
        if not text or not text.strip() or max_sentences <= 0:
            return ""

        sentences = self.split_sentences(text)
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        stopwords = _UK_STOPWORDS | _EN_STOPWORDS
        sent_tokens: list[list[str]] = []
        df: Counter[str] = Counter()

        for sent in sentences:
            raw_tokens = [t.lower() for t in _TOKEN_RE.findall(sent)]
            stems = [
                ukrainian_stem(t)
                for t in raw_tokens
                if len(t) > 2 and t not in stopwords
            ]
            sent_tokens.append(stems)
            for st in set(stems):
                df[st] += 1

        n_sents = len(sentences)
        # Compute TF-IDF vectors per sentence
        tfidf_vecs: list[dict[str, float]] = []
        base_scores: list[float] = []

        for idx, stems in enumerate(sent_tokens):
            if not stems:
                tfidf_vecs.append({})
                base_scores.append(0.0)
                continue
            tf = Counter(stems)
            vec: dict[str, float] = {}
            score = 0.0
            for term, count in tf.items():
                idf = math.log((n_sents + 1.0) / (df[term] + 1.0)) + 1.0
                weight = (count / len(stems)) * idf
                vec[term] = weight
                score += weight

            # Position boost: strong lead boost for sentence 0, mild boost for early & final sentences
            if idx == 0:
                pos_boost = 1.25
            elif idx == 1:
                pos_boost = 1.10
            elif idx == n_sents - 1:
                pos_boost = 1.05
            else:
                pos_boost = 1.0

            # Gentle length normalization favoring informative sentences (6..40 words)
            word_len = len(_TOKEN_RE.findall(sentences[idx]))
            len_factor = 0.7 if word_len < 5 else (0.9 if word_len > 55 else 1.0)

            tfidf_vecs.append(vec)
            base_scores.append(score * pos_boost * len_factor)

        def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
            if not a or not b:
                return 0.0
            dot = sum(v * b[k] for k, v in a.items() if k in b)
            if dot == 0.0:
                return 0.0
            na = math.sqrt(sum(v * v for v in a.values()))
            nb = math.sqrt(sum(v * v for v in b.values()))
            return dot / (na * nb) if na > 0 and nb > 0 else 0.0

        # MMR-style greedy selection to avoid near-duplicate sentences
        selected: list[int] = []
        remaining = set(range(n_sents))
        lambda_mmr = 0.75

        while len(selected) < max_sentences and remaining:
            best_idx = -1
            best_val = -1e9
            for idx in sorted(remaining):
                rel = base_scores[idx]
                red = max((_cosine(tfidf_vecs[idx], tfidf_vecs[s]) for s in selected), default=0.0)
                mmr = lambda_mmr * rel - (1.0 - lambda_mmr) * red * (rel + 1.0)
                if mmr > best_val:
                    best_val = mmr
                    best_idx = idx
            if best_idx < 0:
                break
            selected.append(best_idx)
            remaining.remove(best_idx)

        selected.sort()
        return " ".join(sentences[i] for i in selected)

    def diff_texts(
        self,
        old: str,
        new: str,
        *,
        fromfile: str = "before",
        tofile: str = "after",
        context_lines: int = 3,
    ) -> dict[str, Any]:
        """
        Compute a readable unified diff, inline word diff, and structured change stats.
        """
        old_lines = old.splitlines(keepends=True)
        new_lines = new.splitlines(keepends=True)

        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=fromfile,
                tofile=tofile,
                n=context_lines,
            )
        )
        unified_diff = "".join(diff_lines)

        added_lines = sum(
            1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++")
        )
        removed_lines = sum(
            1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---")
        )

        old_words = old.split()
        new_words = new.split()
        word_sm = difflib.SequenceMatcher(None, old_words, new_words)
        inline_parts: list[str] = []
        word_additions = 0
        word_deletions = 0

        for tag, i1, i2, j1, j2 in word_sm.get_opcodes():
            if tag == "equal":
                inline_parts.append(" ".join(old_words[i1:i2]))
            elif tag == "delete":
                word_deletions += i2 - i1
                inline_parts.append(f"[-{' '.join(old_words[i1:i2])}-]")
            elif tag == "insert":
                word_additions += j2 - j1
                inline_parts.append(f"{{+{' '.join(new_words[j1:j2])}+}}")
            elif tag == "replace":
                word_deletions += i2 - i1
                word_additions += j2 - j1
                inline_parts.append(
                    f"[-{' '.join(old_words[i1:i2])}-] {{+{' '.join(new_words[j1:j2])}+}}"
                )

        char_similarity = difflib.SequenceMatcher(None, old, new).ratio()

        return {
            "has_changes": old != new,
            "unified_diff": unified_diff,
            "inline_diff": " ".join(p for p in inline_parts if p),
            "added_lines": added_lines,
            "removed_lines": removed_lines,
            "word_additions": word_additions,
            "word_deletions": word_deletions,
            "similarity_ratio": round(char_similarity, 4),
        }


__all__ = ["ProofreadResult", "UkrainianTextEditor"]
