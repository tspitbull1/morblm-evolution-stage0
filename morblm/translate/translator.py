"""
Offline Glossary-Protected Translator for MorbLM v2.0.

Implements a lazy, crash-proof multi-backend offline translation chain:
  1. CTranslate2 INT8 (`NLLB-200-distilled-600M`) under `CGE_DATA/models/nllb-200-ct2-int8`
     with full FLORES-200 language code mapping
  2. Local-cache-only HuggingFace `transformers` seq2seq (`facebook/nllb-200-distilled-600M`
     or `Helsinki-NLP/opus-mt-{src}-{tgt}`)
  3. Explicitly configured local Ollama HTTP endpoint (`Lapa` / `Qwen`)
  4. Built-in offline phrase/glossary dictionary fallback with clear
     `status="model_not_downloaded"` hint pointing to `scripts/setup_morblm_v2_models.py`

All backends automatically protect military/technical codes (`ЗСУ`, `MorbLM`,
`Entity.attr`, `F-16`, `SHA-256`, and custom user glossary entries) via
placeholder substitution before MT and restoration afterward.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from morblm.documents.editor import DocumentEditor
from morblm.documents.reader import DocumentReader, compute_sha256
from morblm.ukrainian.nlp import detect_language

# ---------------------------------------------------------------------------
# FLORES-200 Language Code Map (NLLB-200)
# ---------------------------------------------------------------------------

FLORES200_LANG_CODES: dict[str, str] = {
    "uk": "ukr_Cyrl",
    "en": "eng_Latn",
    "pl": "pol_Latn",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "cs": "ces_Latn",
    "sk": "slk_Latn",
    "ro": "ron_Latn",
    "hu": "hun_Latn",
    "bg": "bul_Cyrl",
    "hr": "hrv_Latn",
    "sr": "srp_Cyrl",
    "sl": "slv_Latn",
    "lt": "lit_Latn",
    "lv": "lvs_Latn",
    "et": "est_Latn",
    "fi": "fin_Latn",
    "sv": "swe_Latn",
    "no": "nob_Latn",
    "da": "dan_Latn",
    "tr": "tur_Latn",
    "ru": "rus_Cyrl",
    "be": "bel_Cyrl",
    "el": "ell_Grek",
    "ka": "kat_Geor",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "ar": "arb_Arab",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "vi": "vie_Latn",
    "id": "ind_Latn",
}

DEFAULT_PROTECTED_TERMS: tuple[str, ...] = (
    "MorbLM",
    "GuppyLM",
    "CGE-Studio",
    "Fasolka",
    "iWSP",
    "MEM-10",
    "IWS-01",
    "ЗСУ",
    "ГШ ЗСУ",
    "МОУ",
    "НГУ",
    "СБУ",
    "ГУР",
    "ДПСУ",
    "ТрО",
    "ТЦК",
    "БПЛА",
    "БпЛА",
    "РЕБ",
    "РЕР",
    "ППО",
    "ПТРК",
    "ПЗРК",
    "РСЗВ",
    "САУ",
    "НАТО",
    "NATO",
    "SQLite",
    "FTS5",
    "ONNX",
    "INT8",
    "SHA-256",
)

# Automatic code/identifier patterns protected verbatim across MT
_ENTITY_ATTR_PROTECT_RE = re.compile(
    r"(?<![A-Za-z0-9_./])([A-Za-z][A-Za-z0-9_]{1,}\.[A-Za-z_][A-Za-z0-9_]{1,})(?![A-Za-z0-9_])"
)
_ALNUM_CODE_PROTECT_RE = re.compile(
    r"\b(?:[A-Z]{1,4}-\d{1,4}[A-Z]?|[A-Z]{2,5}\d{1,4})\b"
)

SETUP_MODEL_HINT = (
    "Neural offline MT model not downloaded. Run: "
    "python scripts/setup_morblm_v2_models.py --profile standard --download"
)

# Built-in lightweight offline fallback phrase/word glossary (EN <-> UK)
_BUILTIN_EN_TO_UK: dict[str, str] = {
    # Multi-word phrases first
    "good morning": "доброго ранку",
    "good afternoon": "доброго дня",
    "good evening": "доброго вечора",
    "thank you": "дякую",
    "please": "будь ласка",
    "not found": "не знайдено",
    "in progress": "в процесі",
    "status report": "звіт про стан",
    "daily report": "щоденний звіт",
    "analytical report": "аналітичний звіт",
    "field report": "польовий рапорт",
    "security check": "перевірка безпеки",
    "air defense": "протиповітряна оборона",
    "electronic warfare": "радіоелектронна боротьба",
    "unmanned aerial vehicle": "безпілотний літальний апарат",
    "command post": "командний пункт",
    "armed forces of ukraine": "Збройні Сили України",
    "artificial intelligence": "штучний інтелект",
    "machine learning": "машинне навчання",
    "database": "база даних",
    "offline mode": "автономний режим",
    "memory": "пам'ять",
    "document": "документ",
    "documents": "документи",
    "report": "рапорт",
    "summary": "підсумок",
    "section": "розділ",
    "article": "стаття",
    "order": "наказ",
    "unit": "підрозділ",
    "commander": "командир",
    "personnel": "особовий склад",
    "equipment": "обладнання",
    "system": "система",
    "network": "мережа",
    "server": "сервер",
    "parameter": "параметр",
    "value": "значення",
    "error": "помилка",
    "warning": "попередження",
    "verified": "перевірено",
    "completed": "виконано",
    "ready": "готово",
    "active": "активний",
    "status": "статус",
    "date": "дата",
    "time": "час",
    "location": "місцезнаходження",
    "hello": "привіт",
    "yes": "так",
    "no": "ні",
}

_BUILTIN_UK_TO_EN: dict[str, str] = {
    "доброго ранку": "good morning",
    "доброго дня": "good afternoon",
    "доброго вечора": "good evening",
    "дякую": "thank you",
    "будь ласка": "please",
    "не знайдено": "not found",
    "в процесі": "in progress",
    "звіт про стан": "status report",
    "щоденний звіт": "daily report",
    "аналітичний звіт": "analytical report",
    "перевірка безпеки": "security check",
    "протиповітряна оборона": "air defense",
    "радіоелектронна боротьба": "electronic warfare",
    "безпілотний літальний апарат": "unmanned aerial vehicle",
    "командний пункт": "command post",
    "збройні сили україни": "Armed Forces of Ukraine",
    "штучний інтелект": "artificial intelligence",
    "машинне навчання": "machine learning",
    "база даних": "database",
    "автономний режим": "offline mode",
    "особовий склад": "personnel",
    "пам'ять": "memory",
    "документ": "document",
    "документи": "documents",
    "рапорт": "report",
    "довідка": "certificate",
    "звіт": "report",
    "підсумок": "summary",
    "розділ": "section",
    "стаття": "article",
    "наказ": "order",
    "підрозділ": "unit",
    "командир": "commander",
    "обладнання": "equipment",
    "система": "system",
    "мережа": "network",
    "сервер": "server",
    "параметр": "parameter",
    "значення": "value",
    "помилка": "error",
    "попередження": "warning",
    "перевірено": "verified",
    "виконано": "completed",
    "готово": "ready",
    "активний": "active",
    "статус": "status",
    "дата": "date",
    "час": "time",
    "привіт": "hello",
    "так": "yes",
    "ні": "no",
}


def _default_cge_data_dir() -> Path:
    return Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA"))).expanduser()


@dataclass
class TranslationResult:
    """Structured translation output supporting both attribute and dict-style access."""

    text: str
    source_text: str
    src_lang: str
    tgt_lang: str
    backend: str
    status: str
    protected_terms: list[str] = field(default_factory=list)
    setup_hint: str | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source_text": self.source_text,
            "src_lang": self.src_lang,
            "tgt_lang": self.tgt_lang,
            "backend": self.backend,
            "status": self.status,
            "protected_terms": self.protected_terms,
            "setup_hint": self.setup_hint,
            "latency_ms": self.latency_ms,
        }

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return (
            "text", "source_text", "src_lang", "tgt_lang", "backend",
            "status", "protected_terms", "setup_hint", "latency_ms",
        )


class OfflineTranslator:
    """
    Offline glossary-protected translator with lazy backend discovery:
      CTranslate2 INT8 NLLB-200 -> Local HF transformers -> Optional Ollama -> Dictionary fallback.
    """

    def __init__(
        self,
        *,
        data_dir: str | Path | None = None,
        ct2_model_dir: str | Path | None = None,
        hf_model_name: str = "facebook/nllb-200-distilled-600M",
        ollama_url: str | None = None,
        ollama_model: str | None = None,
        default_glossary: dict[str, str] | None = None,
        protected_terms: tuple[str, ...] | list[str] = DEFAULT_PROTECTED_TERMS,
        beam_size: int = 2,
        cpu_threads: int = 4,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser() if data_dir else _default_cge_data_dir()
        self.ct2_model_dir = (
            Path(ct2_model_dir).expanduser()
            if ct2_model_dir
            else (self.data_dir / "models" / "nllb-200-ct2-int8")
        )
        self.hf_model_name = hf_model_name
        self.ollama_url = ollama_url or os.environ.get("MORBLM_OLLAMA_URL")
        self.ollama_model = ollama_model or os.environ.get("MORBLM_OLLAMA_MODEL", "qwen2.5:7b")
        self.default_glossary: dict[str, str] = dict(default_glossary or {})
        self.protected_terms: tuple[str, ...] = tuple(protected_terms)
        self.beam_size = beam_size
        self.cpu_threads = cpu_threads

        self._lock = threading.Lock()
        self._ct2_checked = False
        self._ct2_translator: Any = None
        self._ct2_tokenizer: Any = None

        self._hf_checked = False
        self._hf_models: dict[str, tuple[Any, Any]] = {}

    def unload(self) -> None:
        """Release any loaded translation models from RAM."""
        with self._lock:
            self._ct2_translator = None
            self._ct2_tokenizer = None
            self._ct2_checked = False
            self._hf_models.clear()
            self._hf_checked = False

    def backend_status(self) -> dict[str, Any]:
        """Inspect available local backends without downloading anything."""
        ct2_pkg = False
        try:
            import ctranslate2  # type: ignore  # noqa: F401

            ct2_pkg = True
        except ImportError:
            pass

        ct2_dir_ready = (self.ct2_model_dir / "model.bin").exists()

        hf_pkg = False
        try:
            import transformers  # type: ignore  # noqa: F401

            hf_pkg = True
        except ImportError:
            pass

        return {
            "ctranslate2_installed": ct2_pkg,
            "ct2_model_dir": str(self.ct2_model_dir),
            "ct2_model_ready": ct2_pkg and ct2_dir_ready,
            "transformers_installed": hf_pkg,
            "ollama_configured": bool(self.ollama_url),
            "supported_flores200_langs": sorted(FLORES200_LANG_CODES.keys()),
            "setup_hint": None if (ct2_pkg and ct2_dir_ready) else SETUP_MODEL_HINT,
        }

    # ------------------------------------------------------------------
    # Glossary & Term Protection
    # ------------------------------------------------------------------

    def _protect_terms(
        self,
        text: str,
        glossary: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, str], list[str]]:
        """
        Replace protected codes, Entity.attr identifiers, and glossary terms
        with collision-free alphanumeric placeholders prior to MT.
        """
        combined_glossary: dict[str, str] = dict(self.default_glossary)
        if glossary:
            combined_glossary.update(glossary)

        placeholder_map: dict[str, str] = {}
        protected_found: list[str] = []
        counter = 0

        def _alloc(target_replacement: str, original_display: str) -> str:
            nonlocal counter
            token = f"XGLOSS{counter}X"
            while token in text or token in placeholder_map:
                counter += 1
                token = f"XGLOSS{counter}X"
            counter += 1
            placeholder_map[token] = target_replacement
            if original_display not in protected_found:
                protected_found.append(original_display)
            return token

        masked = text

        # 1. Explicit glossary terms (src -> tgt), longest first
        if combined_glossary:
            keys = sorted(combined_glossary.keys(), key=len, reverse=True)
            pat = re.compile(
                r"(?<![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])("
                + "|".join(re.escape(k) for k in keys if k)
                + r")(?![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])"
            )

            def _g_sub(m: re.Match[str]) -> str:
                src_term = m.group(1)
                return _alloc(combined_glossary[src_term], src_term)

            masked = pat.sub(_g_sub, masked)

        # 2. Automatic Entity.attr protection (e.g. ZephyrRT.ttl_sec)
        def _ea_sub(m: re.Match[str]) -> str:
            term = m.group(1)
            return _alloc(term, term)

        masked = _ENTITY_ATTR_PROTECT_RE.sub(_ea_sub, masked)

        # 3. Default protected military / technical terms (identity preservation)
        if self.protected_terms:
            p_keys = sorted(self.protected_terms, key=len, reverse=True)
            p_pat = re.compile(
                r"(?<![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])("
                + "|".join(re.escape(k) for k in p_keys if k)
                + r")(?![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])"
            )

            def _p_sub(m: re.Match[str]) -> str:
                term = m.group(1)
                return _alloc(term, term)

            masked = p_pat.sub(_p_sub, masked)

        # 4. Alphanumeric military/hardware codes (e.g., F-16, M777, T-64)
        def _code_sub(m: re.Match[str]) -> str:
            term = m.group(0)
            if term.startswith("XGLOSS"):
                return term
            return _alloc(term, term)

        masked = _ALNUM_CODE_PROTECT_RE.sub(_code_sub, masked)

        return masked, placeholder_map, protected_found

    @staticmethod
    def _restore_terms(text: str, placeholder_map: dict[str, str]) -> str:
        """Restore placeholders back to their protected/glossary target strings."""
        restored = text
        for token, replacement in placeholder_map.items():
            # Case-insensitive match in case MT lowercases placeholder
            restored = re.sub(re.escape(token), lambda _m, r=replacement: r, restored, flags=re.IGNORECASE)
        return restored

    # ------------------------------------------------------------------
    # Backend 1: CTranslate2 INT8 NLLB-200
    # ------------------------------------------------------------------

    def _try_ctranslate2(self, text: str, src_lang: str, tgt_lang: str) -> str | None:
        src_code = FLORES200_LANG_CODES.get(src_lang)
        tgt_code = FLORES200_LANG_CODES.get(tgt_lang)
        if not src_code or not tgt_code:
            return None

        with self._lock:
            if not self._ct2_checked:
                self._ct2_checked = True
                if (self.ct2_model_dir / "model.bin").exists():
                    try:
                        import ctranslate2  # type: ignore

                        translator = ctranslate2.Translator(
                            str(self.ct2_model_dir),
                            device="cpu",
                            compute_type="int8",
                            intra_threads=self.cpu_threads,
                        )
                        tokenizer = None
                        spm_files = list(self.ct2_model_dir.glob("*.model"))
                        if spm_files:
                            try:
                                import sentencepiece as spm  # type: ignore

                                sp = spm.SentencePieceProcessor()
                                sp.load(str(spm_files[0]))
                                tokenizer = ("spm", sp)
                            except Exception:
                                tokenizer = None
                        if tokenizer is None:
                            try:
                                from transformers import AutoTokenizer  # type: ignore

                                hf_tok = AutoTokenizer.from_pretrained(
                                    str(self.ct2_model_dir),
                                    local_files_only=True,
                                )
                                tokenizer = ("hf", hf_tok)
                            except Exception:
                                tokenizer = None

                        if tokenizer is not None:
                            self._ct2_translator = translator
                            self._ct2_tokenizer = tokenizer
                    except Exception:
                        self._ct2_translator = None
                        self._ct2_tokenizer = None

            if self._ct2_translator is None or self._ct2_tokenizer is None:
                return None

            tok_kind, tok_obj = self._ct2_tokenizer
            try:
                if tok_kind == "spm":
                    tokens = tok_obj.encode(text, out_type=str) + ["</s>", src_code]
                    res = self._ct2_translator.translate_batch(
                        [tokens],
                        target_prefix=[[tgt_code]],
                        beam_size=self.beam_size,
                    )
                    out_tokens = res[0].hypotheses[0]
                    if out_tokens and out_tokens[0] == tgt_code:
                        out_tokens = out_tokens[1:]
                    return tok_obj.decode(out_tokens).strip()
                else:
                    tok_obj.src_lang = src_code
                    tokens = tok_obj.convert_ids_to_tokens(tok_obj.encode(text))
                    res = self._ct2_translator.translate_batch(
                        [tokens],
                        target_prefix=[[tgt_code]],
                        beam_size=self.beam_size,
                    )
                    out_tokens = res[0].hypotheses[0]
                    if out_tokens and out_tokens[0] == tgt_code:
                        out_tokens = out_tokens[1:]
                    ids = tok_obj.convert_tokens_to_ids(out_tokens)
                    return tok_obj.decode(ids, skip_special_tokens=True).strip()
            except Exception:
                return None

    # ------------------------------------------------------------------
    # Backend 2: Local-Cache-Only HuggingFace Transformers (NLLB / Marian)
    # ------------------------------------------------------------------

    def _try_hf_local(self, text: str, src_lang: str, tgt_lang: str) -> str | None:
        with self._lock:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore
            except Exception:
                return None

            candidates = [
                ("nllb", self.hf_model_name),
                ("marian", f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"),
            ]
            for kind, model_id in candidates:
                if kind == "nllb" and (
                    src_lang not in FLORES200_LANG_CODES or tgt_lang not in FLORES200_LANG_CODES
                ):
                    continue
                if model_id not in self._hf_models:
                    try:
                        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                        mod = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=True)
                        mod.eval()
                        self._hf_models[model_id] = (tok, mod)
                    except Exception:
                        self._hf_models[model_id] = (None, None)

                tok, mod = self._hf_models[model_id]
                if tok is None or mod is None:
                    continue

                try:
                    import torch

                    if kind == "nllb":
                        src_code = FLORES200_LANG_CODES[src_lang]
                        tgt_code = FLORES200_LANG_CODES[tgt_lang]
                        tok.src_lang = src_code
                        inputs = tok(text, return_tensors="pt", truncation=True, max_length=512)
                        forced_bos = tok.convert_tokens_to_ids(tgt_code)
                        with torch.inference_mode():
                            gen = mod.generate(
                                **inputs,
                                forced_bos_token_id=forced_bos,
                                max_new_tokens=512,
                                num_beams=self.beam_size,
                            )
                        return tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
                    else:
                        inputs = tok(text, return_tensors="pt", truncation=True, max_length=512)
                        with torch.inference_mode():
                            gen = mod.generate(
                                **inputs,
                                max_new_tokens=512,
                                num_beams=self.beam_size,
                            )
                        return tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
                except Exception:
                    continue
            return None

    # ------------------------------------------------------------------
    # Backend 3: Optional Local Ollama HTTP Endpoint
    # ------------------------------------------------------------------

    def _try_ollama(self, text: str, src_lang: str, tgt_lang: str) -> str | None:
        if not self.ollama_url:
            return None
        endpoint = self.ollama_url.rstrip("/") + "/api/generate"
        prompt = (
            f"Translate the following text from '{src_lang}' to '{tgt_lang}'. "
            "Preserve all placeholder tokens like XGLOSS0X exactly as written. "
            "Return ONLY the translation with no extra commentary.\n\n"
            f"{text}"
        )
        payload = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                out = str(body.get("response", "")).strip()
                return out if out else None
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None

    # ------------------------------------------------------------------
    # Backend 4: Built-in Offline Dictionary Fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _dictionary_fallback(text: str, src_lang: str, tgt_lang: str) -> str:
        """
        Clean deterministic phrase/word dictionary fallback for EN <-> UK
        when neural MT weights are not yet downloaded. Never crashes.
        """
        if src_lang == "en" and tgt_lang == "uk":
            lexicon = _BUILTIN_EN_TO_UK
        elif src_lang == "uk" and tgt_lang == "en":
            lexicon = _BUILTIN_UK_TO_EN
        else:
            return text

        keys = sorted(lexicon.keys(), key=len, reverse=True)
        pat = re.compile(
            r"(?<![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])("
            + "|".join(re.escape(k) for k in keys)
            + r")(?![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])",
            re.IGNORECASE,
        )

        def _repl(m: re.Match[str]) -> str:
            orig = m.group(1)
            translated = lexicon.get(orig.lower(), orig)
            # Match initial capitalization
            if orig.isupper() and len(orig) > 1:
                return translated.upper()
            if orig[0].isupper() and translated:
                return translated[0].upper() + translated[1:]
            return translated

        return pat.sub(_repl, text)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def translate(
        self,
        text: str,
        src_lang: str = "auto",
        tgt_lang: str = "uk",
        glossary: dict[str, str] | None = None,
    ) -> TranslationResult:
        """
        Translate text offline with automatic glossary/term protection.

        Args:
            text: Source text to translate.
            src_lang: ISO-639-1 language code (`uk`, `en`, `pl`, `de`, ...) or `"auto"`.
            tgt_lang: Target ISO-639-1 language code (default `"uk"`).
            glossary: Optional dict mapping source terms to required target terms.
        """
        t0 = time.perf_counter()
        if not text or not text.strip():
            return TranslationResult(
                text=text or "",
                source_text=text or "",
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                backend="passthrough",
                status="ok",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        resolved_src = src_lang.lower().strip()
        resolved_tgt = tgt_lang.lower().strip()
        if resolved_src == "auto":
            detected = detect_language(text)
            if detected == "mixed":
                # For mixed text, translate from whichever language is NOT target
                resolved_src = "en" if resolved_tgt == "uk" else "uk"
            elif detected == "unknown":
                resolved_src = "en" if resolved_tgt != "en" else "uk"
            else:
                resolved_src = detected

        if resolved_src == resolved_tgt and not glossary:
            return TranslationResult(
                text=text,
                source_text=text,
                src_lang=resolved_src,
                tgt_lang=resolved_tgt,
                backend="passthrough",
                status="same_language",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        masked, placeholder_map, protected_found = self._protect_terms(text, glossary=glossary)

        translated_masked: str | None = None
        backend = "dictionary_fallback"
        status = "ok"
        setup_hint: str | None = None

        # 1. CTranslate2 INT8 NLLB-200
        translated_masked = self._try_ctranslate2(masked, resolved_src, resolved_tgt)
        if translated_masked is not None:
            backend = "ctranslate2_nllb200_int8"
        else:
            # 2. Local HuggingFace transformers cache
            translated_masked = self._try_hf_local(masked, resolved_src, resolved_tgt)
            if translated_masked is not None:
                backend = "transformers_local"
            else:
                # 3. Optional explicitly configured Ollama
                translated_masked = self._try_ollama(masked, resolved_src, resolved_tgt)
                if translated_masked is not None:
                    backend = f"ollama:{self.ollama_model}"
                else:
                    # 4. Built-in offline phrase/glossary fallback
                    translated_masked = self._dictionary_fallback(
                        masked, resolved_src, resolved_tgt
                    )
                    backend = "dictionary_fallback"
                    status = "model_not_downloaded"
                    setup_hint = SETUP_MODEL_HINT

        final_text = self._restore_terms(translated_masked, placeholder_map)

        return TranslationResult(
            text=final_text,
            source_text=text,
            src_lang=resolved_src,
            tgt_lang=resolved_tgt,
            backend=backend,
            status=status,
            protected_terms=protected_found,
            setup_hint=setup_hint,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def translate_document(
        self,
        src_path: str | Path,
        dst_path: str | Path,
        tgt_lang: str = "uk",
        *,
        src_lang: str = "auto",
        glossary: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """
        Translate a full document (`.txt`, `.md`, `.docx`, `.pdf`, `.html`, `.json`, `.csv`)
        while preserving structure, code blocks, and glossary terms.
        """
        src_p = Path(src_path).expanduser().resolve()
        dst_p = Path(dst_path).expanduser().resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"Document not found: {src_p}")
        dst_p.parent.mkdir(parents=True, exist_ok=True)

        src_ext = src_p.suffix.lower()
        dst_ext = dst_p.suffix.lower()

        segments = 0
        last_res: TranslationResult | None = None

        def _tx(segment: str) -> str:
            nonlocal segments, last_res
            if not segment.strip():
                return segment
            res = self.translate(segment, src_lang=src_lang, tgt_lang=tgt_lang, glossary=glossary)
            segments += 1
            last_res = res
            return res.text

        if src_ext == ".docx" and dst_ext == ".docx":
            import docx

            doc = docx.Document(str(src_p))
            for para in doc.paragraphs:
                if para.text.strip():
                    para.text = _tx(para.text)
            for tbl in doc.tables:
                for row in tbl.rows:
                    for cell in row.cells:
                        for para in cell.paragraphs:
                            if para.text.strip():
                                para.text = _tx(para.text)
            doc.save(str(dst_p))
        elif src_ext in (".txt", ".md", ".markdown") and dst_ext in (".txt", ".md", ".markdown"):
            raw = src_p.read_text(encoding="utf-8")
            out_lines: list[str] = []
            in_code_fence = False
            for line in raw.splitlines():
                stripped = line.strip()
                if stripped.startswith("```"):
                    in_code_fence = not in_code_fence
                    out_lines.append(line)
                    continue
                if in_code_fence or not stripped:
                    out_lines.append(line)
                    continue
                # Preserve Markdown heading prefix (# .. ######)
                m = re.match(r"^(\s*#{1,6}\s+)(.*)$", line)
                if m:
                    out_lines.append(m.group(1) + _tx(m.group(2)))
                else:
                    out_lines.append(_tx(line))
            dst_p.write_text("\n".join(out_lines) + ("\n" if raw.endswith("\n") else ""), encoding="utf-8")
        else:
            # General cross-format path using DocumentReader (+ DocumentEditor for .docx output)
            reader = DocumentReader()
            doc_content = reader.read(src_p)
            translated_sections: list[tuple[str, str]] = []
            for page in doc_content.pages:
                t_title = _tx(page.title) if page.title else f"Page {page.page_num}"
                paras = [p for p in re.split(r"\n\s*\n", page.text) if p.strip()]
                t_body = "\n\n".join(_tx(p) for p in paras)
                translated_sections.append((t_title, t_body))

            if dst_ext == ".docx":
                editor = DocumentEditor(reader=reader)
                editor.generate_docx(
                    dst_p,
                    title=_tx(doc_content.metadata.get("title") or src_p.stem),
                    sections=translated_sections,
                    metadata={"subject": f"Translated ({tgt_lang}) from {src_p.name}"},
                    backup=False,
                )
            else:
                rendered = "\n\n".join(
                    f"## {title}\n\n{body}" if dst_ext in (".md", ".markdown") else f"{title}\n{body}"
                    for title, body in translated_sections
                )
                dst_p.write_text(rendered + "\n", encoding="utf-8")

        return {
            "ok": True,
            "src": str(src_p),
            "dst": str(dst_p),
            "src_lang": last_res.src_lang if last_res else src_lang,
            "tgt_lang": tgt_lang,
            "backend": last_res.backend if last_res else "passthrough",
            "status": last_res.status if last_res else "ok",
            "setup_hint": last_res.setup_hint if last_res else None,
            "segments_translated": segments,
            "sha256": compute_sha256(dst_p),
        }


__all__ = [
    "FLORES200_LANG_CODES",
    "DEFAULT_PROTECTED_TERMS",
    "SETUP_MODEL_HINT",
    "TranslationResult",
    "OfflineTranslator",
]
