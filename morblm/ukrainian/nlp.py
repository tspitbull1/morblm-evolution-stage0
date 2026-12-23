"""
Ukrainian NLP utilities for MorbLM v2.0.

Provides fast, offline, zero-dependency (with optional pymorphy3 acceleration)
Ukrainian text normalization, Whisper ASR artifact cleanup (extending Stage 18.3),
inflection stemming, abbreviation expansion, script/trigram language detection,
and structured entity extraction.
"""

from __future__ import annotations

import functools
import re
from typing import Any

# ---------------------------------------------------------------------------
# Character & Regex Constants
# ---------------------------------------------------------------------------

_CYR_LOWER = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
_CYR_UPPER = _CYR_LOWER.upper()
_CYR_ALL = _CYR_LOWER + _CYR_UPPER + "ёъыэЁЪЫЭ"

_UKR_UNIQUE = set("єіїґЄІЇҐ")
_RUS_UNIQUE = set("ёъыэЁЪЫЭ")
_POL_UNIQUE = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")
_DEU_UNIQUE = set("äöüßÄÖÜ")

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_APOSTROPHE_VARIANTS_RE = re.compile(r"[’ʼʻʽˈ′´`‘]")
# Latin i/I accidentally typed or OCR'd inside Cyrillic words
_LATIN_I_IN_CYR_RE = re.compile(
    rf"(?<=[{_CYR_ALL}])i(?=[{_CYR_ALL}])|(?<=[{_CYR_ALL}])i(?=$|\s|[.,;:!?\"'»)])"
)
_LATIN_CAP_I_IN_CYR_RE = re.compile(
    rf"(?<=[{_CYR_ALL}])I(?=[{_CYR_ALL}])|(?<![A-Za-z0-9_])I(?=[{_CYR_LOWER}])"
)
# Stage 18.3 Whisper ASR cleanup: trailing punctuation glued to decimal/standalone numbers
_ASR_NUM_TRAILING_PUNCT_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d+)[,;.:!?]+(?=\s|$)")
_ASR_INT_TRAILING_COMMA_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+)[,;]+(?=\s|$)")
_ASR_SPACED_DECIMAL_RE = re.compile(r"(\d)\s*,\s*(\d{1,4})(?!\d)")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_DASH_SEQUENCE_RE = re.compile(r"(?<!-)-{2,3}(?!-)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?])")

# ---------------------------------------------------------------------------
# Ukrainian Abbreviations (Military / ZSU + Legal + Technical)
# ---------------------------------------------------------------------------

UKRAINIAN_ABBREVIATIONS: dict[str, str] = {
    # Military & Defense (ЗСУ)
    "ЗСУ": "Збройні Сили України",
    "ГШ ЗСУ": "Генеральний штаб Збройних Сил України",
    "ГШ": "Генеральний штаб",
    "МОУ": "Міністерство оборони України",
    "НГУ": "Національна гвардія України",
    "СБУ": "Служба безпеки України",
    "ГУР": "Головне управління розвідки",
    "ДПСУ": "Державна прикордонна служба України",
    "ТрО": "Територіальна оборона",
    "ТЦК та СП": "Територіальний центр комплектування та соціальної підтримки",
    "ТЦК": "Територіальний центр комплектування",
    "БПЛА": "безпілотний літальний апарат",
    "БпЛА": "безпілотний літальний апарат",
    "РЕБ": "радіоелектронна боротьба",
    "РЕР": "радіоелектронна розвідка",
    "ППО": "протиповітряна оборона",
    "КСП": "командно-спостережний пункт",
    "КП": "командний пункт",
    "ОП": "опорний пункт",
    "БМП": "бойова машина піхоти",
    "БТР": "бронетранспортер",
    "ПТРК": "протитанковий ракетний комплекс",
    "ПЗРК": "переносний зенітно-ракетний комплекс",
    "РСЗВ": "реактивна система залпового вогню",
    "САУ": "самохідна артилерійська установка",
    "ВЛК": "військово-лікарська комісія",
    "УБД": "учасник бойових дій",
    "ОШС": "організаційно-штатна структура",
    "ТТХ": "тактико-технічні характеристики",
    "БР": "бойове розпорядження",
    "БЗ": "бойове завдання",
    "ВЧ": "військова частина",
    "в/ч": "військова частина",
    "КМБ": "курс молодого бійця",
    "ЗЗ": "засоби зв'язку",
    "н.п.": "населений пункт",
    # Legal & Administrative
    "ККУ": "Кримінальний кодекс України",
    "КУпАП": "Кодекс України про адміністративні правопорушення",
    "ЗУ": "Закон України",
    "КМУ": "Кабінет Міністрів України",
    "ВРУ": "Верховна Рада України",
    "ст.": "стаття",
    "ч.": "частина",
    "п.": "пункт",
    "пп.": "підпункт",
    "абз.": "абзац",
    "розд.": "розділ",
    "гл.": "глава",
    "дод.": "додаток",
    # Technical & IT
    "ШІ": "штучний інтелект",
    "ПЗ": "програмне забезпечення",
    "БД": "база даних",
    "ОЗП": "оперативна пам'ять",
    "ЦП": "центральний процесор",
    "АСУ": "автоматизована система управління",
    "ТЗ": "технічне завдання",
    "ІТ": "інформаційні технології",
    "ЕОМ": "електронно-обчислювальна машина",
}

# ---------------------------------------------------------------------------
# Ukrainian Stemmer Data (Snowball-inspired suffix stripping)
# ---------------------------------------------------------------------------

_UKR_VOWELS = set("аеєиіїоуюя")

# Ordered longest-first within each group
_UKR_REFLEXIVE = ("ся", "сь")
_UKR_PARTICIPLE = ("уючи", "юючи", "учи", "ючи", "ачи", "ячи", "вши", "ши")
_UKR_ADJECTIVE = (
    "ими", "іми", "ому", "ему", "ого", "ього",
    "ою", "ею", "єю", "ої", "ій", "им", "ім", "их", "іх",
    "ий", "ій", "ая", "яя", "оє", "еє",
)
_UKR_VERB = (
    "увати", "ювати", "ати", "яти", "ити", "іти",
    "емо", "ємо", "имо", "їмо", "ете", "єте", "ите", "їте",
    "уть", "ють", "ать", "ять", "ала", "али", "ало", "ила", "или", "ило",
    "ти", "ть", "ла", "ло", "ли",
)
_UKR_NOUN = (
    "ами", "ями", "ові", "еві", "єві",
    "ою", "ею", "єю", "ів", "їв", "ей",
    "ам", "ям", "ах", "ях", "ом", "ем", "єм",
    "у", "ю", "а", "я", "и", "і", "ї", "о", "е", "є", "ь",
)
_UKR_DERIVATIONAL = ("ість", "ост", "ств", "анн", "енн", "інн")

_EN_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "you", "can", "will", "but", "all", "into",
    "more", "when", "who", "what", "where", "which", "their", "there", "been",
    "would", "could", "should", "about", "after", "before", "between", "through",
})
_UK_STOPWORDS = frozenset({
    "що", "та", "чи", "або", "для", "про", "але", "він", "вона", "воно", "вони",
    "було", "буде", "бути", "був", "була", "були", "наш", "ваш", "того", "його",
    "її", "їх", "може", "треба", "як", "так", "це", "цей", "ця", "ці", "при",
    "від", "до", "на", "по", "за", "із", "зі", "у", "в", "і", "й", "не", "ні",
    "ще", "вже", "який", "яка", "яке", "які", "коли", "де", "щоб", "через",
    "після", "перед", "між", "під", "над", "без", "лише", "тільки", "також",
    "доброго", "дня", "дякую", "будь", "ласка", "наказ", "стаття", "рапорт",
})
_RU_STOPWORDS = frozenset({
    "что", "как", "это", "его", "был", "была", "было", "были", "быть", "привет",
    "спасибо", "пожалуйста", "очень", "только", "если", "тоже", "можно", "нужно",
    "который", "которая", "которые", "здесь", "сейчас", "потому", "чтобы", "или",
    "все", "всё", "ещё", "уже", "нет", "даже", "между", "через", "после",
})
_PL_STOPWORDS = frozenset({
    "nie", "jest", "się", "oraz", "przez", "dla", "czy", "że", "jak", "ale",
    "tego", "tym", "być", "będzie", "może", "tylko", "bardzo", "wszystko",
    "który", "która", "które", "gdzie", "kiedy", "ponieważ", "jednak",
})
_DE_STOPWORDS = frozenset({
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "einer", "einem",
    "mit", "für", "auf", "von", "ich", "den", "dem", "des", "zu", "zum", "zur",
    "auch", "sich", "sind", "war", "werden", "wird", "haben", "hat", "oder",
    "aber", "wenn", "nach", "über", "unter", "durch", "aus", "bei",
})

_LANG_TRIGRAMS: dict[str, frozenset[str]] = {
    "uk": frozenset({
        "ння", "ого", "ост", "пра", "про", "при", "пер", "ста", "від", "для",
        "енн", "анн", "ува", "юва", "ити", "ати", "ськ", "цьк", "ьно", "іст",
    }),
    "ru": frozenset({
        "ени", "ост", "ого", "его", "при", "про", "пер", "что", "как", "это",
        "ать", "ить", "ова", "еск", "ств", "ние", "тель", "тся", "ться",
    }),
    "en": frozenset({
        "the", "and", "ing", "ion", "tio", "ent", "ati", "for", "her", "ter",
        "hat", "tha", "ere", "ate", "his", "con", "res", "ver", "all", "ons",
    }),
    "pl": frozenset({
        "nie", "prz", "rze", "cie", "kie", "sta", "est", "owa", "eni", "ani",
        "czn", "ści", "owy", "ego", "ych", "wie", "tra", "pod", "roz", "jes",
    }),
    "de": frozenset({
        "der", "die", "und", "sch", "ein", "ich", "che", "cht", "den", "ung",
        "gen", "ver", "ber", "ter", "eit", "ste", "auf", "aus", "mit", "für",
    }),
}

# ---------------------------------------------------------------------------
# Optional pymorphy3 Lazy Loader
# ---------------------------------------------------------------------------

_PYMORPHY_CHECKED = False
_PYMORPHY_ANALYZER: Any = None


def _get_pymorphy() -> Any:
    global _PYMORPHY_CHECKED, _PYMORPHY_ANALYZER
    if not _PYMORPHY_CHECKED:
        _PYMORPHY_CHECKED = True
        try:
            import pymorphy3  # type: ignore

            _PYMORPHY_ANALYZER = pymorphy3.MorphAnalyzer(lang="uk")
        except Exception:
            _PYMORPHY_ANALYZER = None
    return _PYMORPHY_ANALYZER


# ---------------------------------------------------------------------------
# 1. Normalization
# ---------------------------------------------------------------------------


def normalize_ukrainian(
    text: str,
    *,
    asr_cleanup: bool = True,
    normalize_quotes: bool = False,
    fix_lookalikes: bool = True,
) -> str:
    """
    Normalize Ukrainian (and mixed UA/EN) text for downstream NLP, indexing, and editing.

    Handles:
      - Zero-width character and NBSP removal
      - Apostrophe unification (’ / ʼ / ʻ / ` -> ')
      - Optional Latin 'i'/'I' lookalike repair inside Cyrillic words
      - Dash and typographic quote normalization
      - Stage 18.3 Whisper ASR numeric punctuation artifact cleanup
      - Per-line whitespace normalization while preserving paragraph breaks
    """
    if not text:
        return ""

    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = out.replace("\u00a0", " ")
    out = _ZERO_WIDTH_RE.sub("", out)

    # Unify apostrophes (always normalize Ukrainian typographic apostrophes)
    out = _APOSTROPHE_VARIANTS_RE.sub("'", out)

    if fix_lookalikes:
        out = _LATIN_I_IN_CYR_RE.sub("і", out)
        out = _LATIN_CAP_I_IN_CYR_RE.sub("І", out)

    # Normalize quotes
    if normalize_quotes:
        out = out.replace("«", '"').replace("»", '"')
    out = out.replace("„", '"').replace("“", '"').replace("”", '"')

    # Normalize dashes (-- or --- -> —)
    out = _DASH_SEQUENCE_RE.sub("—", out)

    if asr_cleanup:
        # Extend Stage 18.3 Whisper cleanup:
        # 1. Collapse spaced decimal commas when clearly numeric like "0 , 50" -> "0.50"
        out = _ASR_SPACED_DECIMAL_RE.sub(r"\1.\2", out)
        # 2. Strip Whisper trailing punctuation glued to decimal numbers (e.g. "0.50," -> "0.50")
        out = _ASR_NUM_TRAILING_PUNCT_RE.sub(r"\1", out)
        # 3. Strip stray trailing commas/semicolons attached to standalone integers at utterance end
        out = _ASR_INT_TRAILING_COMMA_RE.sub(r"\1", out)

    # Normalize whitespace per line while preserving newlines
    lines = []
    for line in out.split("\n"):
        cleaned = _MULTI_SPACE_RE.sub(" ", line).strip()
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        lines.append(cleaned)

    # Collapse 3+ consecutive empty lines into max 2 newlines (paragraph break)
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ---------------------------------------------------------------------------
# 2. Stemmer & Search Normalization
# ---------------------------------------------------------------------------


def _first_vowel_region(word: str) -> int:
    """Return index immediately after the first vowel (Snowball RV region)."""
    for idx, ch in enumerate(word):
        if ch in _UKR_VOWELS:
            return idx + 1
    return len(word)


@functools.lru_cache(maxsize=16384)
def ukrainian_stem(word: str, *, use_pymorphy: bool = True) -> str:
    """
    Lightweight fast Ukrainian inflection stemmer covering noun, adjective,
    participle, reflexive, and verb endings, with optional pymorphy3 lemmatization.
    """
    if not word:
        return ""

    w = _APOSTROPHE_VARIANTS_RE.sub("'", word.strip().lower())
    if len(w) <= 3:
        return w

    # Non-Cyrillic words: lightweight English plural/ing/ed trim only for long words, or return lower
    has_cyr = any("а" <= c <= "я" or c in "єіїґё" for c in w)
    if not has_cyr:
        return w

    if use_pymorphy:
        morph = _get_pymorphy()
        if morph is not None:
            try:
                parsed = morph.parse(w)
                if parsed:
                    return parsed[0].normal_form
            except Exception:
                pass

    rv = _first_vowel_region(w)
    if rv >= len(w):
        return w

    prefix, tail = w[:rv], w[rv:]

    def _strip_first(s: str, suffixes: tuple[str, ...]) -> tuple[str, bool]:
        for suf in suffixes:
            if s.endswith(suf) and (len(prefix) + len(s) - len(suf)) >= 3:
                return s[: -len(suf)], True
        return s, False

    # 1. Strip reflexive (-ся / -сь)
    tail, _ = _strip_first(tail, _UKR_REFLEXIVE)

    # 2. Strip participle or adjective or verb or noun endings
    tail, matched = _strip_first(tail, _UKR_PARTICIPLE)
    if not matched:
        tail, matched = _strip_first(tail, _UKR_ADJECTIVE)
    if not matched:
        tail, matched = _strip_first(tail, _UKR_VERB)
    if not matched:
        tail, _ = _strip_first(tail, _UKR_NOUN)

    # 3. Secondary derivational cleanup on long stems (e.g., безпілотність -> безпілотн)
    stem = prefix + tail
    if len(stem) >= 6:
        for suf in _UKR_DERIVATIONAL:
            if stem.endswith(suf) and len(stem) - len(suf) >= 4:
                stem = stem[: -len(suf)]
                break

    # Strip trailing soft sign or doubled trailing consonant ('статт' -> 'стат')
    if len(stem) > 3 and stem.endswith("ь"):
        stem = stem[:-1]
    if len(stem) > 3 and stem[-1] == stem[-2]:
        stem = stem[:-1]

    return stem


_SEARCH_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+|[А-Яа-яЄєІіЇїҐґЁёЪъЫыЭэ]+(?:'[А-Яа-яЄєІіЇїҐґЁё]+)*|[A-Za-z0-9_]+"
)


def normalize_for_search(text: str, *, include_raw_identifiers: bool = True) -> str:
    """
    Normalize and stem text into space-separated search tokens suitable for
    SQLite FTS5 indexing and querying across Ukrainian inflections and English/code tokens.
    """
    if not text:
        return ""

    norm = normalize_ukrainian(text, asr_cleanup=True, fix_lookalikes=True)
    tokens: list[str] = []
    for match in _SEARCH_TOKEN_RE.finditer(norm):
        tok = match.group(0)
        low = tok.lower()
        if "." in low:
            # Preserve Entity.attr both as underscored token and individual parts
            parts = [p for p in low.split(".") if p]
            if include_raw_identifiers:
                tokens.append("_".join(parts))
            tokens.extend(parts)
        else:
            stemmed = ukrainian_stem(low)
            tokens.append(stemmed)
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 3. Abbreviation Expansion
# ---------------------------------------------------------------------------


def expand_abbreviations(
    text: str,
    *,
    custom_abbreviations: dict[str, str] | None = None,
    keep_original: bool = False,
) -> str:
    """
    Expand Ukrainian military, legal, and technical abbreviations.

    Args:
        text: Input string.
        custom_abbreviations: Optional extra mapping overriding/extending defaults.
        keep_original: If True, formats as "ЗСУ (Збройні Сили України)";
                       otherwise replaces with the expansion.
    """
    if not text:
        return ""

    mapping = dict(UKRAINIAN_ABBREVIATIONS)
    if custom_abbreviations:
        mapping.update(custom_abbreviations)

    # Sort longest keys first so multi-word abbreviations like "ГШ ЗСУ" match before "ГШ"
    keys = sorted(mapping.keys(), key=len, reverse=True)
    if not keys:
        return text

    pattern = re.compile(
        r"(?<![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])("
        + "|".join(re.escape(k) for k in keys)
        + r")(?![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])"
    )

    def _replace(match: re.Match[str]) -> str:
        abbr = match.group(1)
        expanded = mapping[abbr]
        if keep_original:
            return f"{abbr} ({expanded})"
        return expanded

    return pattern.sub(_replace, text)


# ---------------------------------------------------------------------------
# 4. Language Detection
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĄąĆćĘęŁłŃńÓóŚśŹźŻżА-Яа-яЄєІіЇїҐґЁёЪъЫыЭэ']+")


def detect_language_detailed(text: str) -> dict[str, Any]:
    """
    Fast script + stopword + character-trigram language detector.
    Returns detailed scores and primary language label in
    {"uk", "en", "ru", "pl", "de", "mixed", "unknown"}.
    """
    if not text or not text.strip():
        return {"language": "unknown", "scores": {}, "cyrillic_ratio": 0.0, "latin_ratio": 0.0}

    cleaned = normalize_ukrainian(text, asr_cleanup=False, fix_lookalikes=False)
    words = [w.lower() for w in _WORD_RE.findall(cleaned) if len(w) >= 1]
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return {"language": "unknown", "scores": {}, "cyrillic_ratio": 0.0, "latin_ratio": 0.0}

    cyr_chars = [ch for ch in letters if "\u0400" <= ch <= "\u04ff"]
    lat_chars = [ch for ch in letters if ch.isascii() or "\u00c0" <= ch <= "\u024f"]
    total_alpha = len(cyr_chars) + len(lat_chars)
    if total_alpha == 0:
        return {"language": "unknown", "scores": {}, "cyrillic_ratio": 0.0, "latin_ratio": 0.0}

    cyr_ratio = len(cyr_chars) / total_alpha
    lat_ratio = len(lat_chars) / total_alpha

    # Count words per script
    cyr_words = [w for w in words if any("\u0400" <= c <= "\u04ff" for c in w)]
    lat_words = [w for w in words if any(c.isascii() and c.isalpha() or "\u00c0" <= c <= "\u024f" for c in w)]

    # Check mixed script: significant presence of both Cyrillic and Latin words
    if cyr_ratio >= 0.25 and lat_ratio >= 0.25 and len(cyr_words) >= 2 and len(lat_words) >= 2:
        return {
            "language": "mixed",
            "scores": {"cyrillic_ratio": round(cyr_ratio, 3), "latin_ratio": round(lat_ratio, 3)},
            "cyrillic_ratio": round(cyr_ratio, 3),
            "latin_ratio": round(lat_ratio, 3),
        }

    low_text = cleaned.lower()
    trigrams = [low_text[i : i + 3] for i in range(max(0, len(low_text) - 2))]

    scores: dict[str, float] = {"uk": 0.0, "ru": 0.0, "en": 0.0, "pl": 0.0, "de": 0.0}

    if cyr_ratio >= lat_ratio:
        # Cyrillic family: uk vs ru
        ukr_unique_cnt = sum(1 for ch in cleaned if ch in _UKR_UNIQUE)
        rus_unique_cnt = sum(1 for ch in cleaned if ch in _RUS_UNIQUE)
        scores["uk"] += ukr_unique_cnt * 5.0
        scores["ru"] += rus_unique_cnt * 5.0

        # Apostrophe inside Cyrillic word is a strong Ukrainian signal
        if re.search(rf"[{_CYR_ALL}]'[{_CYR_ALL}]", cleaned):
            scores["uk"] += 4.0

        for w in cyr_words:
            if w in _UK_STOPWORDS:
                scores["uk"] += 3.0
            if w in _RU_STOPWORDS:
                scores["ru"] += 3.0

        for tg in trigrams:
            if tg in _LANG_TRIGRAMS["uk"]:
                scores["uk"] += 0.6
            if tg in _LANG_TRIGRAMS["ru"]:
                scores["ru"] += 0.6

        # Slight default bias to Ukrainian on complete tie (MorbLM primary language)
        best = "uk" if scores["uk"] >= scores["ru"] else "ru"
    else:
        # Latin family: en vs pl vs de
        pol_unique_cnt = sum(1 for ch in cleaned if ch in _POL_UNIQUE)
        deu_unique_cnt = sum(1 for ch in cleaned if ch in _DEU_UNIQUE)
        scores["pl"] += pol_unique_cnt * 5.0
        scores["de"] += deu_unique_cnt * 5.0

        for w in lat_words:
            if w in _EN_STOPWORDS:
                scores["en"] += 3.0
            if w in _PL_STOPWORDS:
                scores["pl"] += 3.5
            if w in _DE_STOPWORDS:
                scores["de"] += 3.5

        for tg in trigrams:
            for lang in ("en", "pl", "de"):
                if tg in _LANG_TRIGRAMS[lang]:
                    scores[lang] += 0.6

        best = max(("en", "pl", "de"), key=lambda k: scores[k])
        if scores[best] == 0.0:
            best = "en"

    return {
        "language": best,
        "scores": {k: round(v, 3) for k, v in scores.items()},
        "cyrillic_ratio": round(cyr_ratio, 3),
        "latin_ratio": round(lat_ratio, 3),
    }


def detect_language(text: str) -> str:
    """
    Fast script/trigram language detector.
    Returns one of: 'uk', 'en', 'ru', 'pl', 'de', 'mixed' (or 'unknown' if no letters).
    """
    return str(detect_language_detailed(text)["language"])


# ---------------------------------------------------------------------------
# 5. Structured Entity Extraction
# ---------------------------------------------------------------------------

_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{2,4}|\d{1,2}/\d{1,2}/\d{2,4})\b"
)
_UKR_TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня)\s+(\d{4})(?:\s*р\.?)?\b",
    re.IGNORECASE,
)

_UNITS = (
    r"мс|ms|сек|с|sec|s|хв|min|год|h|hr|дн|days|"
    r"км|km|м|m|см|cm|мм|mm|"
    r"кг|kg|г|g|т|t|"
    r"КБ|МБ|ГБ|ТБ|KB|MB|GB|TB|B|"
    r"Гц|кГц|МГц|ГГц|Hz|kHz|MHz|GHz|"
    r"Вт|кВт|МВт|W|kW|MW|В|V|А|A|"
    r"грн|UAH|USD|EUR|%|°C|°F"
)
_MEASUREMENT_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_.])(-?\d+(?:[.,]\d+)?)\s*({_UNITS})(?![A-Za-zА-Яа-яЄєІіЇїҐґ0-9_])"
)

# Entity.attr pairs (e.g., ZephyrRT.ttl_sec = 120 or MorbLM.version)
_ENTITY_ATTR_RE = re.compile(
    r"(?<![A-Za-z0-9_./])([A-Za-z][A-Za-z0-9_]{1,})\.([A-Za-z_][A-Za-z0-9_]{1,})(?:\s*=\s*([^\s,;]+))?"
)
# Exclude common file extensions from Entity.attr extraction
_FILE_EXT_IGNORE = frozenset({
    "py", "js", "ts", "md", "txt", "pdf", "docx", "xlsx", "csv", "tsv",
    "json", "html", "htm", "xml", "yaml", "yml", "png", "jpg", "jpeg",
    "webp", "mp4", "avi", "wav", "mp3", "sqlite", "db", "pt", "onnx",
    "sh", "com", "org", "net", "ua", "gov", "io",
})

# Ukrainian statute references: e.g. "ч. 2 ст. 15", "п. 3 ч. 1 ст. 24-1", "ст. 402", "статті 17"
_STATUTE_REF_RE = re.compile(
    r"(?:(?:п\.|пп\.|пункт(?:у|і|ом)?)\s*(?P<point>\d+(?:-\d+)?)\s*)?"
    r"(?:(?:ч\.|частин(?:а|и|і|ою)?)\s*(?P<part>\d+(?:-\d+)?)\s*)?"
    r"(?:ст\.|ст\.ст\.|статт(?:я|і|ею|ей|ях))\s*(?P<article>\d+(?:-\d+)?(?:\s*-\s*\d+)?)",
    re.IGNORECASE,
)


def extract_structured_entities(text: str) -> dict[str, list[dict[str, Any]]]:
    """
    Extract structured entities from Ukrainian/English text:
      - iso_timestamps: ISO-8601 timestamps
      - dates: numeric (DD.MM.YYYY, YYYY-MM-DD, DD/MM/YYYY) and Ukrainian textual dates
      - measurements: numbers with units (e.g., 300 ms, 32 ГБ, 15.5 км, 95%)
      - entity_attrs: Entity.attr structured pairs (e.g., ZephyrRT.ttl_sec)
      - statute_refs: Ukrainian statute references (e.g., ст. 15, ч. 2 ст. 402)
    """
    if not text:
        return {
            "iso_timestamps": [],
            "dates": [],
            "measurements": [],
            "entity_attrs": [],
            "statute_refs": [],
        }

    iso_timestamps: list[dict[str, Any]] = []
    iso_spans: list[tuple[int, int]] = []
    for m in _ISO_TS_RE.finditer(text):
        iso_spans.append(m.span())
        iso_timestamps.append({"raw": m.group(0), "span": m.span()})

    def _inside_iso(span: tuple[int, int]) -> bool:
        return any(s <= span[0] and span[1] <= e for s, e in iso_spans)

    dates: list[dict[str, Any]] = []
    for m in _DATE_RE.finditer(text):
        if not _inside_iso(m.span()):
            dates.append({"raw": m.group(0), "format": "numeric", "span": m.span()})
    for m in _UKR_TEXT_DATE_RE.finditer(text):
        dates.append({
            "raw": m.group(0),
            "format": "ukrainian_text",
            "day": int(m.group(1)),
            "month": m.group(2).lower(),
            "year": int(m.group(3)),
            "span": m.span(),
        })

    measurements: list[dict[str, Any]] = []
    for m in _MEASUREMENT_RE.finditer(text):
        val_str = m.group(1).replace(",", ".")
        try:
            val = float(val_str)
        except ValueError:
            continue
        measurements.append({
            "raw": m.group(0),
            "value": val,
            "unit": m.group(2),
            "span": m.span(),
        })

    entity_attrs: list[dict[str, Any]] = []
    for m in _ENTITY_ATTR_RE.finditer(text):
        entity, attr, val = m.group(1), m.group(2), m.group(3)
        if attr.lower() in _FILE_EXT_IGNORE:
            continue
        entity_attrs.append({
            "raw": m.group(0),
            "entity": entity,
            "attr": attr,
            "value": val.rstrip(".") if val else None,
            "span": m.span(),
        })

    statute_refs: list[dict[str, Any]] = []
    for m in _STATUTE_REF_RE.finditer(text):
        statute_refs.append({
            "raw": m.group(0).strip(),
            "article": m.group("article").replace(" ", ""),
            "part": m.group("part"),
            "point": m.group("point"),
            "span": m.span(),
        })

    return {
        "iso_timestamps": iso_timestamps,
        "dates": dates,
        "measurements": measurements,
        "entity_attrs": entity_attrs,
        "statute_refs": statute_refs,
    }


__all__ = [
    "UKRAINIAN_ABBREVIATIONS",
    "normalize_ukrainian",
    "ukrainian_stem",
    "normalize_for_search",
    "expand_abbreviations",
    "detect_language",
    "detect_language_detailed",
    "extract_structured_entities",
]
