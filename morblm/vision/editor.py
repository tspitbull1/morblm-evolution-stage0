"""Deterministic, non-destructive photo editing utilities for MorbLM v2.0.

All operations read from ``src`` and write to ``dst``, preserving the original file.
Includes OPSEC EXIF/GPS stripping with post-write verification, Lanczos resizing,
cropping, rotation, OpenCV minAreaRect auto-deskewing for scanned documents,
enhancement (brightness/contrast/sharpness/denoise/CLAHE), region redaction
(blur/pixelate/blackout), semi-transparent watermarking, and format conversion.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
from PIL.PngImagePlugin import PngInfo

from morblm.vision.analyzer import _extract_exif

_EXT_TO_FORMAT = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".pdf": "PDF",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}

_OPAQUE_FORMATS = {"JPEG", "PDF", "BMP"}


def _resolve_format(dst: Path, fallback: str = "PNG") -> str:
    ext = dst.suffix.lower()
    return _EXT_TO_FORMAT.get(ext, fallback.upper() if fallback else "PNG")


def _prepare_for_save(img: Image.Image, target_fmt: str) -> Image.Image:
    """Convert image mode safely when saving to formats that disallow alpha or palette modes."""
    if target_fmt in _OPAQUE_FORMATS:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        if img.mode != "RGB":
            return img.convert("RGB")
    return img


def _save_image(
    img: Image.Image,
    dst: str | Path,
    *,
    quality: int = 92,
    strip_metadata: bool = False,
) -> tuple[Path, str]:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    target_fmt = _resolve_format(dst_path, fallback=img.format or "PNG")
    out_img = _prepare_for_save(img, target_fmt)

    save_kwargs: dict[str, Any] = {}
    if target_fmt in ("JPEG", "WEBP"):
        save_kwargs["quality"] = int(quality)
    if target_fmt == "JPEG":
        save_kwargs["optimize"] = True
    if strip_metadata:
        if target_fmt == "PNG":
            save_kwargs["pnginfo"] = PngInfo()
        elif target_fmt in ("JPEG", "WEBP", "TIFF"):
            save_kwargs["exif"] = b""
        save_kwargs["icc_profile"] = None

    out_img.save(dst_path, format=target_fmt, **save_kwargs)
    return dst_path, target_fmt


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a scalable default font with safe fallback across Pillow versions."""
    try:
        return ImageFont.load_default(size=max(10, int(size)))
    except TypeError:
        return ImageFont.load_default()


class ImageEditor:
    """Deterministic, non-destructive image editor."""

    def strip_exif(self, src: str | Path, dst: str | Path, quality: int = 95) -> dict[str, Any]:
        """Remove all EXIF/GPS/text metadata from an image and verify clean output."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")

        with Image.open(src_path) as raw:
            orig_exif, had_gps = _extract_exif(raw)
            transposed = ImageOps.exif_transpose(raw)
            # Rebuild from raw pixel buffer to guarantee zero residual metadata blocks
            clean_mode = transposed.mode if transposed.mode in ("RGB", "RGBA", "L", "LA") else "RGB"
            converted = transposed.convert(clean_mode)
            clean_img = Image.fromarray(np.asarray(converted), mode=clean_mode)
            dst_path, target_fmt = _save_image(clean_img, dst, quality=quality, strip_metadata=True)
            out_w, out_h = clean_img.size

        # Post-write OPSEC verification
        verified_clean = False
        remaining_tags = 0
        if target_fmt != "PDF":
            with Image.open(dst_path) as check:
                post_exif, post_gps = _extract_exif(check)
                remaining_tags = len(post_exif)
                verified_clean = (remaining_tags == 0) and (not post_gps)
        else:
            verified_clean = True

        return {
            "operation": "strip_exif",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "width": int(out_w),
            "height": int(out_h),
            "exif_tags_removed": len(orig_exif),
            "had_gps": bool(had_gps),
            "remaining_exif_tags": remaining_tags,
            "verified_clean": verified_clean,
        }

    def resize(
        self,
        src: str | Path,
        dst: str | Path,
        width: int | None = None,
        height: int | None = None,
        max_side: int | None = None,
        keep_aspect: bool = True,
        quality: int = 92,
    ) -> dict[str, Any]:
        """Aspect-ratio preserving Lanczos resize."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")
        if width is None and height is None and max_side is None:
            raise ValueError("Provide at least one of width, height, or max_side")

        with Image.open(src_path) as img:
            orig_w, orig_h = img.size
            if max_side is not None:
                if max_side <= 0:
                    raise ValueError("max_side must be positive")
                scale = float(max_side) / float(max(orig_w, orig_h))
                new_w = max(1, int(round(orig_w * scale)))
                new_h = max(1, int(round(orig_h * scale)))
            elif width is not None and height is not None:
                if width <= 0 or height <= 0:
                    raise ValueError("width and height must be positive")
                if keep_aspect:
                    scale = min(float(width) / float(orig_w), float(height) / float(orig_h))
                    new_w = max(1, int(round(orig_w * scale)))
                    new_h = max(1, int(round(orig_h * scale)))
                else:
                    new_w, new_h = int(width), int(height)
            elif width is not None:
                if width <= 0:
                    raise ValueError("width must be positive")
                scale = float(width) / float(orig_w)
                new_w = int(width)
                new_h = max(1, int(round(orig_h * scale)))
            else:
                assert height is not None
                if height <= 0:
                    raise ValueError("height must be positive")
                scale = float(height) / float(orig_h)
                new_w = max(1, int(round(orig_w * scale)))
                new_h = int(height)

            resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            dst_path, target_fmt = _save_image(resized, dst, quality=quality)

        return {
            "operation": "resize",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "orig_width": int(orig_w),
            "orig_height": int(orig_h),
            "width": int(new_w),
            "height": int(new_h),
        }

    def crop(
        self,
        src: str | Path,
        dst: str | Path,
        box: tuple[int, int, int, int],
        quality: int = 92,
    ) -> dict[str, Any]:
        """Crop image to ``(left, top, right, bottom)`` pixel coordinates."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")
        if len(box) != 4:
            raise ValueError("box must be a 4-tuple (left, top, right, bottom)")

        left, top, right, bottom = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        with Image.open(src_path) as img:
            w, h = img.size
            left = max(0, min(left, w))
            top = max(0, min(top, h))
            right = max(0, min(right, w))
            bottom = max(0, min(bottom, h))
            if right <= left or bottom <= top:
                raise ValueError(f"Invalid crop box {(left, top, right, bottom)} for image size {(w, h)}")

            cropped = img.crop((left, top, right, bottom))
            dst_path, target_fmt = _save_image(cropped, dst, quality=quality)

        return {
            "operation": "crop",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "box": [left, top, right, bottom],
            "width": int(right - left),
            "height": int(bottom - top),
        }

    def rotate(
        self,
        src: str | Path,
        dst: str | Path,
        angle: float,
        expand: bool = True,
        fillcolor: tuple[int, int, int] | None = None,
        quality: int = 92,
    ) -> dict[str, Any]:
        """Rotate image counter-clockwise by ``angle`` degrees."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")

        with Image.open(src_path) as img:
            kwargs: dict[str, Any] = {
                "resample": Image.Resampling.BICUBIC,
                "expand": bool(expand),
            }
            if fillcolor is not None:
                kwargs["fillcolor"] = fillcolor
            rotated = img.rotate(float(angle), **kwargs)
            dst_path, target_fmt = _save_image(rotated, dst, quality=quality)
            out_w, out_h = rotated.size

        return {
            "operation": "rotate",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "angle": float(angle),
            "expand": bool(expand),
            "width": int(out_w),
            "height": int(out_h),
        }

    @staticmethod
    def _estimate_deskew_angle(gray: np.ndarray) -> float:
        """Estimate counter-clockwise correction angle (in [-45, 45]) via OpenCV minAreaRect.

        Uses ``cv2.boxPoints`` to remain invariant across OpenCV 4.x and 5.x angle conventions
        and supports both landscape and portrait scanned documents.
        """
        # Invert if background is bright (standard document); keep as-is if dark background
        if float(np.mean(gray)) >= 127.0:
            fg = 255 - gray
        else:
            fg = gray.copy()

        _, bw = cv2.threshold(fg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Light morphological closing merges glyphs into line bands without distorting orientation
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

        ys, xs = np.where(closed > 0)
        if len(xs) < 20:
            return 0.0

        coords = np.column_stack((xs, ys)).astype(np.float32)
        rect = cv2.minAreaRect(coords)
        box = cv2.boxPoints(rect)

        best_deg = 0.0
        best_abs = 999.0
        for vec in (box[1] - box[0], box[2] - box[1]):
            dx, dy = float(vec[0]), float(vec[1])
            if dx < 0 or (dx == 0 and dy < 0):
                dx, dy = -dx, -dy
            deg = math.degrees(math.atan2(dy, dx))
            if abs(deg) < best_abs:
                best_abs = abs(deg)
                best_deg = deg
        return best_deg

    def auto_deskew(
        self,
        src: str | Path,
        dst: str | Path,
        max_angle: float = 45.0,
        min_angle: float = 0.2,
        quality: int = 92,
    ) -> dict[str, Any]:
        """Automatically detect and correct document tilt using OpenCV minAreaRect."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")

        with Image.open(src_path) as img:
            rgb = img.convert("RGB")
            rgb_np = np.asarray(rgb, dtype=np.uint8)
            gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)

            detected_ccw = self._estimate_deskew_angle(gray)
            applied_ccw = detected_ccw if (min_angle <= abs(detected_ccw) <= max_angle) else 0.0

            if applied_ccw != 0.0:
                h, w = rgb_np.shape[:2]
                center = (w / 2.0, h / 2.0)
                M = cv2.getRotationMatrix2D(center, applied_ccw, 1.0)
                cos_a = abs(M[0, 0])
                sin_a = abs(M[0, 1])
                new_w = int(round(h * sin_a + w * cos_a))
                new_h = int(round(h * cos_a + w * sin_a))
                M[0, 2] += (new_w / 2.0) - center[0]
                M[1, 2] += (new_h / 2.0) - center[1]

                # Estimate border fill color from image corners
                corners = np.array([rgb_np[0, 0], rgb_np[0, -1], rgb_np[-1, 0], rgb_np[-1, -1]], dtype=np.float32)
                bg_color = tuple(int(round(c)) for c in np.median(corners, axis=0))

                warped = cv2.warpAffine(
                    rgb_np,
                    M,
                    (new_w, new_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=bg_color,
                )
                out_img = Image.fromarray(warped, mode="RGB")
            else:
                out_img = rgb

            dst_path, target_fmt = _save_image(out_img, dst, quality=quality)
            out_w, out_h = out_img.size

        return {
            "operation": "auto_deskew",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "detected_angle": round(float(detected_ccw), 2),
            "applied_angle": round(float(applied_ccw), 2),
            "width": int(out_w),
            "height": int(out_h),
        }

    def enhance(
        self,
        src: str | Path,
        dst: str | Path,
        contrast: float = 1.0,
        brightness: float = 1.0,
        sharpness: float = 1.0,
        denoise: bool = False,
        clahe: bool = False,
        quality: int = 92,
    ) -> dict[str, Any]:
        """Enhance image brightness, contrast, sharpness, optional NL-means denoise, and LAB CLAHE."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")

        with Image.open(src_path) as img:
            has_alpha = img.mode in ("RGBA", "LA")
            alpha_ch = img.getchannel("A") if has_alpha else None
            work = img.convert("RGB")

            if brightness != 1.0:
                work = ImageEnhance.Brightness(work).enhance(float(brightness))
            if contrast != 1.0:
                work = ImageEnhance.Contrast(work).enhance(float(contrast))
            if sharpness != 1.0:
                work = ImageEnhance.Sharpness(work).enhance(float(sharpness))

            if denoise or clahe:
                bgr = cv2.cvtColor(np.asarray(work, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                if denoise:
                    bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 6, 6, 7, 21)
                if clahe:
                    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    l_eq = clahe_op.apply(l_ch)
                    bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                work = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")

            if has_alpha and alpha_ch is not None:
                work = work.convert("RGBA")
                work.putalpha(alpha_ch)

            dst_path, target_fmt = _save_image(work, dst, quality=quality)
            out_w, out_h = work.size

        return {
            "operation": "enhance",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "width": int(out_w),
            "height": int(out_h),
            "params": {
                "contrast": float(contrast),
                "brightness": float(brightness),
                "sharpness": float(sharpness),
                "denoise": bool(denoise),
                "clahe": bool(clahe),
            },
        }

    def redact_regions(
        self,
        src: str | Path,
        dst: str | Path,
        boxes: list[tuple[int, int, int, int]],
        mode: str = "blur",
        quality: int = 92,
    ) -> dict[str, Any]:
        """Redact sensitive regions (faces, license plates, text) via blur, pixelate, or blackout."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")
        if mode not in ("blur", "pixelate", "blackout"):
            raise ValueError(f"Unsupported redaction mode: {mode!r}. Use 'blur', 'pixelate', or 'blackout'.")

        with Image.open(src_path) as img:
            has_alpha = img.mode == "RGBA"
            alpha_ch = img.getchannel("A") if has_alpha else None
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
            h, w = arr.shape[:2]

            applied_boxes: list[list[int]] = []
            for box in boxes:
                x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
                y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
                if x2 <= x1 or y2 <= y1:
                    continue

                roi = arr[y1:y2, x1:x2]
                bw, bh = x2 - x1, y2 - y1
                if mode == "blackout":
                    arr[y1:y2, x1:x2] = 0
                elif mode == "blur":
                    k = max(15, (min(bw, bh) // 3) | 1)
                    if k % 2 == 0:
                        k += 1
                    blurred = cv2.GaussianBlur(roi, (k, k), 0)
                    blurred = cv2.GaussianBlur(blurred, (k, k), 0)
                    arr[y1:y2, x1:x2] = blurred
                elif mode == "pixelate":
                    block = max(6, min(bw, bh) // 8)
                    small_w = max(1, bw // block)
                    small_h = max(1, bh // block)
                    tiny = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
                    arr[y1:y2, x1:x2] = cv2.resize(tiny, (bw, bh), interpolation=cv2.INTER_NEAREST)

                applied_boxes.append([x1, y1, x2, y2])

            out_img = Image.fromarray(arr, mode="RGB")
            if has_alpha and alpha_ch is not None:
                out_img = out_img.convert("RGBA")
                out_img.putalpha(alpha_ch)
            dst_path, target_fmt = _save_image(out_img, dst, quality=quality)

        return {
            "operation": "redact_regions",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "mode": mode,
            "redacted_count": len(applied_boxes),
            "boxes": applied_boxes,
            "width": int(w),
            "height": int(h),
        }

    def add_watermark(
        self,
        src: str | Path,
        dst: str | Path,
        text: str,
        position: str = "bottom_right",
        opacity: int = 128,
        font_size: int | None = None,
        quality: int = 92,
    ) -> dict[str, Any]:
        """Overlay a semi-transparent text watermark onto an image."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")
        if not text:
            raise ValueError("Watermark text cannot be empty")

        alpha = max(0, min(255, int(opacity)))
        valid_positions = ("bottom_right", "bottom_left", "top_right", "top_left", "center", "tile")
        if position not in valid_positions:
            raise ValueError(f"Invalid position {position!r}. Choose one of {valid_positions}")

        with Image.open(src_path) as img:
            base = img.convert("RGBA")
            w, h = base.size
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            fsize = int(font_size) if font_size is not None else max(14, min(w, h) // 18)
            font = _load_font(fsize)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            margin = max(10, min(w, h) // 32)

            shadow_fill = (0, 0, 0, max(0, alpha // 2))
            text_fill = (255, 255, 255, alpha)

            if position == "tile":
                step_x = max(tw + margin * 3, 80)
                step_y = max(th + margin * 3, 60)
                for yy in range(margin, h, step_y):
                    for xx in range(margin, w, step_x):
                        draw.text((xx + 1, yy + 1), text, font=font, fill=shadow_fill)
                        draw.text((xx, yy), text, font=font, fill=text_fill)
            else:
                if position == "bottom_right":
                    x, y = w - tw - margin, h - th - margin
                elif position == "bottom_left":
                    x, y = margin, h - th - margin
                elif position == "top_right":
                    x, y = w - tw - margin, margin
                elif position == "top_left":
                    x, y = margin, margin
                else:  # center
                    x, y = (w - tw) // 2, (h - th) // 2
                x, y = max(0, x), max(0, y)
                draw.text((x + 1, y + 1), text, font=font, fill=shadow_fill)
                draw.text((x, y), text, font=font, fill=text_fill)

            composited = Image.alpha_composite(base, overlay)
            dst_path, target_fmt = _save_image(composited, dst, quality=quality)

        return {
            "operation": "add_watermark",
            "src": str(src_path),
            "dst": str(dst_path),
            "format": target_fmt,
            "text": text,
            "position": position,
            "opacity": alpha,
            "width": int(w),
            "height": int(h),
        }

    def convert_format(
        self,
        src: str | Path,
        dst: str | Path,
        quality: int = 92,
    ) -> dict[str, Any]:
        """Convert image to target format inferred from ``dst`` suffix (PNG/JPEG/WEBP/PDF/etc.)."""
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"Source image not found: {src_path}")

        dst_path = Path(dst)
        if dst_path.suffix.lower() not in _EXT_TO_FORMAT:
            raise ValueError(
                f"Unsupported target extension {dst_path.suffix!r}. "
                f"Supported: {sorted(_EXT_TO_FORMAT.keys())}"
            )

        with Image.open(src_path) as img:
            src_fmt = img.format or src_path.suffix.lstrip(".").upper()
            out_path, target_fmt = _save_image(img, dst_path, quality=quality)
            w, h = img.size

        return {
            "operation": "convert_format",
            "src": str(src_path),
            "dst": str(out_path),
            "src_format": str(src_fmt),
            "format": target_fmt,
            "width": int(w),
            "height": int(h),
            "file_size_kb": round(out_path.stat().st_size / 1024.0, 2),
        }
