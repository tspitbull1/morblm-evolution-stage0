"""Lazy-loaded OCR and compact CPU VLM adapters for MorbLM v2.0.

- ``OCREngine``: lazily loads ``rapidocr_onnxruntime`` (preferred) or ``pytesseract``
  fallback; returns structured ``{text, confidence, bbox}`` detections + ``full_text``,
  or a clean ``available=False`` response with setup instructions when uninstalled.
- ``VLMEngine``: lazily loads a compact local CPU VLM (``SmolVLM2-256M``,
  ``SmolVLM2-500M``, or ``Florence-2-base``) from ``CGE_DATA/models/`` when present,
  supports ``describe()``, ``vqa()``, and ``unload()`` for 32GB CPU RAM hygiene,
  and gracefully falls back to a deterministic ``ImageAnalyzer`` + ``OCREngine``
  summary when local VLM weights are not downloaded.
"""

from __future__ import annotations

import gc
import os
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from morblm.vision.analyzer import ImageAnalyzer

SETUP_SCRIPT_HINT = (
    "Run `python scripts/setup_morblm_v2_models.py --profile standard --download` "
    "to install optional OCR/VLM weights."
)

_DEFAULT_VLM_CANDIDATES = (
    "SmolVLM2-256M",
    "SmolVLM2-256M-Video-Instruct",
    "SmolVLM2-500M",
    "SmolVLM2-500M-Video-Instruct",
    "Florence-2-base",
)


def _default_models_dir() -> Path:
    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))
    return data_dir / "models"


class OCREngine:
    """Lazy offline OCR adapter supporting RapidOCR (ONNX Runtime) and pytesseract."""

    def __init__(self, prefer_backend: str = "rapidocr"):
        self.prefer_backend = prefer_backend
        self._lock = threading.Lock()
        self._backend: str | None = None
        self._engine: Any = None
        self._probed: bool = False

    def _detect_and_load(self) -> str | None:
        if self._probed and self._backend is not None:
            return self._backend

        with self._lock:
            if self._probed:
                return self._backend
            self._probed = True

            order = (
                ("rapidocr", "pytesseract")
                if self.prefer_backend != "pytesseract"
                else ("pytesseract", "rapidocr")
            )
            for candidate in order:
                if candidate == "rapidocr":
                    try:
                        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

                        self._engine = RapidOCR()
                        self._backend = "rapidocr"
                        return self._backend
                    except Exception:
                        continue
                elif candidate == "pytesseract":
                    try:
                        import pytesseract  # type: ignore[import-not-found]

                        # Verify tesseract binary is reachable
                        pytesseract.get_tesseract_version()
                        self._engine = pytesseract
                        self._backend = "pytesseract"
                        return self._backend
                    except Exception:
                        continue

            self._backend = None
            self._engine = None
            return None

    @property
    def backend(self) -> str | None:
        return self._detect_and_load()

    def is_available(self) -> bool:
        return self._detect_and_load() is not None

    def unload(self) -> dict[str, Any]:
        """Release any loaded OCR runtime from RAM."""
        with self._lock:
            was_loaded = self._engine is not None
            self._engine = None
            self._backend = None
            self._probed = False
        gc.collect()
        return {"unloaded": was_loaded}

    def extract_text(self, image_path: str | Path, lang: str = "ukr+eng") -> dict[str, Any]:
        """Run OCR on an image and return structured detections + joined ``full_text``."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        backend = self._detect_and_load()
        if backend is None:
            return {
                "available": False,
                "backend": None,
                "path": str(path),
                "items": [],
                "full_text": "",
                "num_lines": 0,
                "setup_hint": (
                    "No offline OCR engine installed (install `rapidocr-onnxruntime` or `pytesseract`). "
                    + SETUP_SCRIPT_HINT
                ),
            }

        items: list[dict[str, Any]] = []
        if backend == "rapidocr":
            result, _ = self._engine(str(path))
            if result:
                for entry in result:
                    bbox_raw, text, conf = entry[0], str(entry[1]), float(entry[2])
                    bbox = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in bbox_raw]
                    items.append({
                        "text": text.strip(),
                        "confidence": round(conf, 4),
                        "bbox": bbox,
                    })
        elif backend == "pytesseract":
            pytesseract = self._engine
            with Image.open(path) as img:
                data = pytesseract.image_to_data(
                    img, lang=lang, output_type=pytesseract.Output.DICT
                )
            n = len(data.get("text", []))
            for i in range(n):
                txt = str(data["text"][i]).strip()
                if not txt:
                    continue
                conf_raw = float(data["conf"][i])
                conf = round(max(0.0, conf_raw / 100.0), 4) if conf_raw >= 0 else 0.0
                x, y, w, h = (
                    int(data["left"][i]),
                    int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                )
                items.append({
                    "text": txt,
                    "confidence": conf,
                    "bbox": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                })

        full_text = "\n".join(item["text"] for item in items if item["text"])
        return {
            "available": True,
            "backend": backend,
            "path": str(path),
            "items": items,
            "full_text": full_text,
            "num_lines": len(items),
        }

    # Convenience alias
    ocr = extract_text


class VLMEngine:
    """Lazy offline compact CPU VLM adapter (SmolVLM2 / Florence-2) with deterministic fallback."""

    def __init__(
        self,
        model_name: str | None = None,
        models_dir: str | Path | None = None,
        analyzer: ImageAnalyzer | None = None,
        ocr_engine: OCREngine | None = None,
    ):
        self.model_name = model_name
        self.models_dir = Path(models_dir) if models_dir is not None else _default_models_dir()
        self.analyzer = analyzer or ImageAnalyzer()
        self.ocr_engine = ocr_engine or OCREngine()

        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._loaded_name: str | None = None
        self._loaded_family: str | None = None  # "smolvlm" | "florence2"
        self._loaded_path: Path | None = None

    def _find_local_model_dir(self) -> tuple[str, Path] | None:
        """Locate an already-downloaded VLM model folder inside ``models_dir``."""
        candidates = (self.model_name,) if self.model_name else _DEFAULT_VLM_CANDIDATES
        for name in candidates:
            if not name:
                continue
            cand_path = Path(name)
            if cand_path.is_dir() and (cand_path / "config.json").is_file():
                return cand_path.name, cand_path
            local_dir = self.models_dir / name
            if local_dir.is_dir() and (local_dir / "config.json").is_file():
                return name, local_dir
        return None

    def is_available(self) -> bool:
        """Return True if local VLM weights exist and transformers/torch are importable."""
        if self._find_local_model_dir() is None:
            return False
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure_loaded(self) -> bool:
        if self._model is not None and self._processor is not None:
            return True

        with self._lock:
            if self._model is not None and self._processor is not None:
                return True

            found = self._find_local_model_dir()
            if found is None:
                return False

            name, model_path = found
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoProcessor

                low = name.lower()
                if "florence" in low:
                    processor = AutoProcessor.from_pretrained(
                        str(model_path), local_files_only=True, trust_remote_code=True
                    )
                    model = AutoModelForCausalLM.from_pretrained(
                        str(model_path),
                        local_files_only=True,
                        trust_remote_code=True,
                        torch_dtype=torch.float32,
                    )
                    family = "florence2"
                else:
                    from transformers import AutoModelForImageTextToText

                    processor = AutoProcessor.from_pretrained(
                        str(model_path), local_files_only=True
                    )
                    model = AutoModelForImageTextToText.from_pretrained(
                        str(model_path),
                        local_files_only=True,
                        torch_dtype=torch.float32,
                    )
                    family = "smolvlm"

                model.eval()
                self._model = model
                self._processor = processor
                self._loaded_name = name
                self._loaded_family = family
                self._loaded_path = model_path
                return True
            except Exception:
                self._model = None
                self._processor = None
                self._loaded_name = None
                self._loaded_family = None
                self._loaded_path = None
                return False

    def unload(self) -> dict[str, Any]:
        """Unload VLM weights from RAM to preserve CPU memory headroom."""
        with self._lock:
            was_loaded = self._model is not None
            prev_name = self._loaded_name
            self._model = None
            self._processor = None
            self._loaded_name = None
            self._loaded_family = None
            self._loaded_path = None
        gc.collect()
        return {"unloaded": was_loaded, "previous_model": prev_name}

    def _run_vlm_inference(self, image_path: Path, prompt: str, max_new_tokens: int = 128) -> str:
        import torch

        with Image.open(image_path) as raw_img:
            img = raw_img.convert("RGB")

        with torch.inference_mode():
            if self._loaded_family == "florence2":
                task_prompt = prompt if prompt.startswith("<") else "<MORE_DETAILED_CAPTION>"
                inputs = self._processor(text=task_prompt, images=img, return_tensors="pt")
                gen_ids = self._model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                )
                text = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                return text.strip()

            # SmolVLM2 chat template path
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            if hasattr(self._processor, "apply_chat_template"):
                prompt_text = self._processor.apply_chat_template(
                    messages, add_generation_prompt=True
                )
            else:
                prompt_text = f"<image>\n{prompt}"

            inputs = self._processor(text=prompt_text, images=[img], return_tensors="pt")
            gen_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
            in_len = inputs["input_ids"].shape[-1]
            decoded = self._processor.batch_decode(
                gen_ids[:, in_len:], skip_special_tokens=True
            )[0]
            return decoded.strip()

    @staticmethod
    def _build_deterministic_summary(analysis: dict[str, Any], ocr_res: dict[str, Any]) -> str:
        """Build a concise human-readable summary from ImageAnalyzer + OCREngine outputs."""
        w, h = analysis["width"], analysis["height"]
        fmt = analysis["format"]
        bright = analysis["brightness_mean"]
        if bright < 60:
            lighting = "dark"
        elif bright > 195:
            lighting = "bright"
        else:
            lighting = "balanced-brightness"

        sharpness_desc = "blurry" if analysis["is_blurry"] else "sharp"
        colors = ", ".join(c["hex"] for c in analysis.get("dominant_colors", [])[:3]) or "n/a"
        parts = [
            f"{w}x{h} {fmt} image ({lighting}, {sharpness_desc}, "
            f"edge_density={analysis['edge_density']:.2f}, top_colors=[{colors}])"
        ]
        if analysis.get("has_gps"):
            parts.append("OPSEC warning: GPS EXIF metadata present")
        elif analysis.get("exif_metadata"):
            parts.append(f"EXIF tags={len(analysis['exif_metadata'])}")

        ocr_txt = (ocr_res.get("full_text") or "").strip()
        if ocr_txt:
            snippet = ocr_txt.replace("\n", " ")[:180]
            parts.append(f'OCR text: "{snippet}"')
        return "; ".join(parts) + "."

    def describe(
        self,
        image_path: str | Path,
        prompt: str = "Describe this image concisely.",
        max_new_tokens: int = 128,
    ) -> dict[str, Any]:
        """Describe an image with the local VLM, or gracefully fall back to deterministic analysis."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        if self._ensure_loaded():
            text = self._run_vlm_inference(path, prompt=prompt, max_new_tokens=max_new_tokens)
            return {
                "available": True,
                "backend": self._loaded_name,
                "fallback_used": False,
                "path": str(path),
                "description": text,
            }

        analysis = self.analyzer.analyze(path)
        ocr_res = self.ocr_engine.extract_text(path)
        summary = self._build_deterministic_summary(analysis, ocr_res)
        return {
            "available": False,
            "backend": "deterministic_fallback",
            "fallback_used": True,
            "path": str(path),
            "description": summary,
            "analysis": analysis,
            "ocr": ocr_res,
            "setup_hint": (
                f"No local VLM weights found in {self.models_dir} "
                f"(expected one of {list(_DEFAULT_VLM_CANDIDATES[:3])}). " + SETUP_SCRIPT_HINT
            ),
        }

    def vqa(
        self,
        image_path: str | Path,
        question: str,
        max_new_tokens: int = 128,
    ) -> dict[str, Any]:
        """Answer a visual question about an image, with deterministic fallback if VLM is absent."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if not question.strip():
            raise ValueError("question cannot be empty")

        if self._ensure_loaded():
            ans = self._run_vlm_inference(path, prompt=question, max_new_tokens=max_new_tokens)
            return {
                "available": True,
                "backend": self._loaded_name,
                "fallback_used": False,
                "path": str(path),
                "question": question,
                "answer": ans,
            }

        analysis = self.analyzer.analyze(path)
        ocr_res = self.ocr_engine.extract_text(path)
        q_low = question.lower()

        # Answer common deterministic inspection queries directly from image/OCR metrics
        if any(tok in q_low for tok in ("gps", "exif", "metadata", "location", "opsec")):
            answer = (
                f"has_gps={analysis['has_gps']}, "
                f"exif_tags={len(analysis['exif_metadata'])}."
            )
        elif any(tok in q_low for tok in ("blur", "sharp", "focus")):
            answer = (
                f"is_blurry={analysis['is_blurry']} "
                f"(sharpness_laplacian={analysis['sharpness_laplacian']})."
            )
        elif any(tok in q_low for tok in ("size", "resolution", "width", "height", "dimension")):
            answer = (
                f"Resolution is {analysis['width']}x{analysis['height']} "
                f"({analysis['format']}, {analysis['file_size_kb']} KB)."
            )
        elif any(tok in q_low for tok in ("color", "colour", "palette")):
            cols = ", ".join(f"{c['hex']} ({c['ratio']*100:.1f}%)" for c in analysis["dominant_colors"])
            answer = f"Dominant colors: {cols}."
        elif any(tok in q_low for tok in ("text", "read", "ocr", "written", "say")):
            txt = (ocr_res.get("full_text") or "").strip()
            answer = f'OCR extracted text: "{txt}"' if txt else "No OCR text available (OCR engine unavailable or no text detected)."
        else:
            summary = self._build_deterministic_summary(analysis, ocr_res)
            answer = (
                f"VLM weights are not downloaded; deterministic visual summary: {summary}"
            )

        return {
            "available": False,
            "backend": "deterministic_fallback",
            "fallback_used": True,
            "path": str(path),
            "question": question,
            "answer": answer,
            "analysis": analysis,
            "ocr": ocr_res,
            "setup_hint": (
                f"No local VLM weights found in {self.models_dir}. " + SETUP_SCRIPT_HINT
            ),
        }
