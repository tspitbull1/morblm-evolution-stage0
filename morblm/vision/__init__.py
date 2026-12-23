"""MorbLM v2.0 Offline Computer Vision Package.

Exports:
- ``ImageAnalyzer``: deterministic photo metrics, EXIF/GPS OPSEC inspection, dHash, image comparison.
- ``ImageEditor``: deterministic non-destructive photo editing, EXIF stripping, deskew, redaction.
- ``OCREngine``: lazy offline RapidOCR / pytesseract adapter with graceful degradation.
- ``VLMEngine``: lazy local CPU VLM (SmolVLM2 / Florence-2) adapter with deterministic fallback.
"""

from morblm.vision.analyzer import ImageAnalyzer
from morblm.vision.editor import ImageEditor
from morblm.vision.ocr_vlm import OCREngine, VLMEngine

__all__ = [
    "ImageAnalyzer",
    "ImageEditor",
    "OCREngine",
    "VLMEngine",
]
