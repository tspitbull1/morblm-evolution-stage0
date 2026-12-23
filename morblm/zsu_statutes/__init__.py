"""MorbLM v2.0 Offline ZSU Statutes (Статути Збройних Сил України) Evidence-Preserving Navigation Module."""

from morblm.zsu_statutes.builtin_data import (
    BUILTIN_ARTICLES,
    SS_REPEAL_WARNING,
    STATUTES_METADATA,
    BuiltinArticle,
    StatuteMetadata,
)
from morblm.zsu_statutes.importer import (
    DEFAULT_DB_PATH,
    DEFAULT_MANIFEST_PATH,
    ImportReport,
    ZSUStatutesImporter,
    extract_text_from_html,
    extract_text_from_pdf,
    parse_statute_text,
    read_statute_source,
)
from morblm.zsu_statutes.kb import (
    ABSTAIN_ANSWER,
    MILITARY_ABBREVIATIONS,
    STATUTE_CODE_ALIASES,
    ZSUStatutesKB,
    expand_military_abbreviations,
    normalize_for_index,
    normalize_uk_text,
    resolve_statute_code,
    ukrainian_stem,
)

__all__ = [
    "ABSTAIN_ANSWER",
    "BUILTIN_ARTICLES",
    "DEFAULT_DB_PATH",
    "DEFAULT_MANIFEST_PATH",
    "MILITARY_ABBREVIATIONS",
    "SS_REPEAL_WARNING",
    "STATUTES_METADATA",
    "STATUTE_CODE_ALIASES",
    "BuiltinArticle",
    "ImportReport",
    "StatuteMetadata",
    "ZSUStatutesImporter",
    "ZSUStatutesKB",
    "expand_military_abbreviations",
    "extract_text_from_html",
    "extract_text_from_pdf",
    "normalize_for_index",
    "normalize_uk_text",
    "parse_statute_text",
    "read_statute_source",
    "resolve_statute_code",
    "ukrainian_stem",
]
