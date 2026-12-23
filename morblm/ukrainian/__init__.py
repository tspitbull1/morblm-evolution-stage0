"""Ukrainian NLP & Text Editor package for MorbLM v2.0."""

from morblm.ukrainian.editor import ProofreadResult, UkrainianTextEditor
from morblm.ukrainian.nlp import (
    UKRAINIAN_ABBREVIATIONS,
    detect_language,
    detect_language_detailed,
    expand_abbreviations,
    extract_structured_entities,
    normalize_for_search,
    normalize_ukrainian,
    ukrainian_stem,
)

__all__ = [
    "UKRAINIAN_ABBREVIATIONS",
    "normalize_ukrainian",
    "ukrainian_stem",
    "normalize_for_search",
    "expand_abbreviations",
    "detect_language",
    "detect_language_detailed",
    "extract_structured_entities",
    "ProofreadResult",
    "UkrainianTextEditor",
]
