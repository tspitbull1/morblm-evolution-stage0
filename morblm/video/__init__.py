"""MorbLM v2.0 Offline Video Analysis Package.

Exports:
- ``VideoAnalyzer``: offline video probing, scene keyframe extraction, audio extraction,
  clip trimming (ffmpeg + pure OpenCV fallback), lazy faster-whisper INT8 transcription,
  searchable timeline generation, and TemporalMemoryGraph / AtomicMemoryStore ingestion.
- ``format_timestamp``: format seconds as ``HH:MM:SS.mmm``.
- ``normalize_asr_punctuation``: Stage 18.3 Whisper ASR punctuation normalization.
"""

from morblm.video.analyzer import (
    VideoAnalyzer,
    format_timestamp,
    normalize_asr_punctuation,
)

__all__ = [
    "VideoAnalyzer",
    "format_timestamp",
    "normalize_asr_punctuation",
]
