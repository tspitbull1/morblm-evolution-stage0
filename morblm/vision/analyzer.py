"""Offline deterministic computer vision image analysis for MorbLM v2.0.

Provides metadata inspection, quality/blur metrics, dominant colors, edge density,
EXIF/GPS OPSEC inspection, 64-bit perceptual difference hashing (dHash), and
image similarity / near-duplicate comparison using Pillow, OpenCV, and NumPy.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image

# Standard EXIF IFD pointers
_EXIF_IFD_POINTER = 0x8769
_GPS_IFD_POINTER = 0x8825


def _json_safe(value: Any) -> Any:
    """Convert PIL EXIF values (IFDRational, bytes, tuples, etc.) into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, bytes):
        try:
            decoded = value.decode("utf-8", errors="replace").strip("\x00")
            return decoded if decoded else value.hex()
        except Exception:
            return value.hex()
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    # PIL IFDRational or numpy scalar
    try:
        return round(float(value), 6)
    except Exception:
        return str(value)


def _extract_exif(img: Image.Image) -> tuple[dict[str, Any], bool]:
    """Extract EXIF metadata dictionary and OPSEC GPS presence flag."""
    exif_dict: dict[str, Any] = {}
    has_gps = False

    try:
        exif = img.getexif()
    except Exception:
        return exif_dict, False

    if not exif:
        return exif_dict, False

    for tag_id, raw_val in exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
        if tag_id == _GPS_IFD_POINTER or "gps" in str(tag_name).lower():
            if raw_val:
                has_gps = True
        exif_dict[str(tag_name)] = _json_safe(raw_val)

    # Parse Exif SubIFD if present
    try:
        exif_ifd = exif.get_ifd(_EXIF_IFD_POINTER)
        if exif_ifd:
            for tag_id, raw_val in exif_ifd.items():
                tag_name = ExifTags.TAGS.get(tag_id, f"ExifTag_{tag_id}")
                exif_dict[str(tag_name)] = _json_safe(raw_val)
    except Exception:
        pass

    # Parse GPS SubIFD if present (critical OPSEC check)
    try:
        gps_ifd = exif.get_ifd(_GPS_IFD_POINTER)
        if gps_ifd:
            gps_parsed: dict[str, Any] = {}
            for tag_id, raw_val in gps_ifd.items():
                gps_name = ExifTags.GPSTAGS.get(tag_id, f"GPSTag_{tag_id}")
                gps_parsed[str(gps_name)] = _json_safe(raw_val)
            if gps_parsed:
                has_gps = True
                exif_dict["GPSInfo"] = gps_parsed
    except Exception:
        pass

    # Also check raw PIL info dictionary for residual exif/gps markers
    for key in img.info:
        if "gps" in str(key).lower() and img.info[key]:
            has_gps = True

    return exif_dict, has_gps


def _extract_dominant_colors(rgb_img: Image.Image, top_k: int = 5) -> list[dict[str, Any]]:
    """Extract top-k dominant RGB/hex colors deterministically using median-cut quantization."""
    # Downsample for speed while preserving color distribution
    small = rgb_img.copy()
    small.thumbnail((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)
    total_pixels = int(arr.shape[0] * arr.shape[1])
    if total_pixels == 0:
        return []

    # Check if image already has <= top_k unique colors (avoids quantize artifacts on flat images)
    flat = arr.reshape(-1, 3)
    unique_colors, counts = np.unique(flat, axis=0, return_counts=True)
    if len(unique_colors) <= top_k:
        order = np.argsort(-counts)
        results: list[dict[str, Any]] = []
        for idx in order[:top_k]:
            r, g, b = (int(unique_colors[idx][0]), int(unique_colors[idx][1]), int(unique_colors[idx][2]))
            results.append({
                "rgb": [r, g, b],
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "ratio": round(float(counts[idx]) / total_pixels, 4),
            })
        return results

    quantized = small.quantize(colors=top_k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    palette = quantized.getpalette() or []
    color_counts = quantized.getcolors(maxcolors=top_k * 4) or []
    color_counts.sort(key=lambda pair: pair[0], reverse=True)

    results = []
    for count, pal_idx in color_counts[:top_k]:
        base = pal_idx * 3
        if base + 2 < len(palette):
            r, g, b = int(palette[base]), int(palette[base + 1]), int(palette[base + 2])
            results.append({
                "rgb": [r, g, b],
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "ratio": round(float(count) / total_pixels, 4),
            })
    return results


class ImageAnalyzer:
    """Deterministic photo analyzer and perceptual image comparator."""

    def __init__(self, blur_threshold: float = 100.0, near_duplicate_threshold: int = 10):
        self.blur_threshold = float(blur_threshold)
        self.near_duplicate_threshold = int(near_duplicate_threshold)

    @staticmethod
    def compute_sha256(image_path: str | Path) -> str:
        """Compute SHA-256 hex digest of an image file."""
        path = Path(image_path)
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def compute_dhash(image_or_path: str | Path | Image.Image | np.ndarray, hash_size: int = 8) -> str:
        """Compute 64-bit difference hash (dHash) as a 16-character lowercase hex string.

        Accepts a file path, PIL Image, or OpenCV BGR/grayscale NumPy array.
        """
        if isinstance(image_or_path, (str, Path)):
            with Image.open(image_or_path) as im:
                gray_img = im.convert("L")
                resized = gray_img.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
                pixels = np.asarray(resized, dtype=np.int16)
        elif isinstance(image_or_path, Image.Image):
            resized = image_or_path.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = np.asarray(resized, dtype=np.int16)
        elif isinstance(image_or_path, np.ndarray):
            if image_or_path.ndim == 3:
                gray = cv2.cvtColor(image_or_path, cv2.COLOR_BGR2GRAY)
            else:
                gray = image_or_path
            resized_arr = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
            pixels = resized_arr.astype(np.int16)
        else:
            raise TypeError(f"Unsupported image input type: {type(image_or_path)!r}")

        diff = pixels[:, 1:] > pixels[:, :-1]
        bits = 0
        for flag in diff.flatten():
            bits = (bits << 1) | int(bool(flag))
        hex_width = (hash_size * hash_size) // 4
        return f"{bits:0{hex_width}x}"

    @staticmethod
    def dhash_hamming_distance(hash_a: str, hash_b: str) -> int:
        """Return Hamming distance between two hex perceptual hashes."""
        return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()

    @staticmethod
    def _compute_rgb_histogram(rgb_array: np.ndarray) -> np.ndarray:
        """Compute normalized 3D RGB histogram (8x8x8 bins) for correlation comparison."""
        hist = cv2.calcHist([rgb_array], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def analyze(self, image_path: str | Path) -> dict[str, Any]:
        """Analyze an image file and return deterministic visual, statistical, and OPSEC metrics."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        file_size_kb = round(path.stat().st_size / 1024.0, 2)
        sha256 = self.compute_sha256(path)

        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            fmt = img.format or path.suffix.lstrip(".").upper() or "UNKNOWN"
            exif_metadata, has_gps = _extract_exif(img)

            rgb_img = img.convert("RGB")
            rgb_np = np.asarray(rgb_img, dtype=np.uint8)
            gray_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

            brightness_mean = round(float(np.mean(gray_np)), 2)
            contrast_std = round(float(np.std(gray_np)), 2)

            laplacian = cv2.Laplacian(gray_np, cv2.CV_64F)
            sharpness_laplacian = round(float(laplacian.var()), 2)
            is_blurry = bool(sharpness_laplacian < self.blur_threshold)

            edges = cv2.Canny(gray_np, 100, 200)
            edge_density = round(float(np.count_nonzero(edges)) / float(edges.size), 4) if edges.size else 0.0

            dominant_colors = _extract_dominant_colors(rgb_img, top_k=5)
            dhash = self.compute_dhash(rgb_img)

        return {
            "path": str(path),
            "width": int(width),
            "height": int(height),
            "mode": str(mode),
            "format": str(fmt),
            "file_size_kb": file_size_kb,
            "sha256": sha256,
            "brightness_mean": brightness_mean,
            "contrast_std": contrast_std,
            "sharpness_laplacian": sharpness_laplacian,
            "is_blurry": is_blurry,
            "dominant_colors": dominant_colors,
            "edge_density": edge_density,
            "exif_metadata": exif_metadata,
            "has_gps": has_gps,
            "dhash": dhash,
        }

    def compare_images(
        self,
        path_a: str | Path,
        path_b: str | Path,
        near_duplicate_threshold: int | None = None,
    ) -> dict[str, Any]:
        """Compare two images using 64-bit dHash similarity and 3D RGB histogram correlation."""
        pa, pb = Path(path_a), Path(path_b)
        if not pa.is_file():
            raise FileNotFoundError(f"Image file not found: {pa}")
        if not pb.is_file():
            raise FileNotFoundError(f"Image file not found: {pb}")

        thresh = self.near_duplicate_threshold if near_duplicate_threshold is None else int(near_duplicate_threshold)

        with Image.open(pa) as img_a, Image.open(pb) as img_b:
            rgb_a = img_a.convert("RGB")
            rgb_b = img_b.convert("RGB")

            dhash_a = self.compute_dhash(rgb_a)
            dhash_b = self.compute_dhash(rgb_b)
            hamming = self.dhash_hamming_distance(dhash_a, dhash_b)
            phash_similarity = round(max(0.0, 1.0 - hamming / 64.0), 4)

            hist_a = self._compute_rgb_histogram(np.asarray(rgb_a, dtype=np.uint8))
            hist_b = self._compute_rgb_histogram(np.asarray(rgb_b, dtype=np.uint8))
            hist_corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
            hist_corr = round(max(-1.0, min(1.0, hist_corr)), 4)

        # Combining dHash + histogram correlation avoids false positives on flat solid-color images
        is_near_duplicate = bool(hamming <= thresh and hist_corr >= 0.80)

        return {
            "path_a": str(pa),
            "path_b": str(pb),
            "dhash_a": dhash_a,
            "dhash_b": dhash_b,
            "hamming_distance": int(hamming),
            "phash_similarity": phash_similarity,
            "hist_correlation": hist_corr,
            "is_near_duplicate": is_near_duplicate,
        }
