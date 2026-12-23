"""Offline video analysis, keyframe extraction, trimming, ASR, and timeline indexing for MorbLM v2.0.

Supports BOTH ``ffmpeg``/``ffprobe`` (when installed on the host, e.g. Fasolka)
AND a pure OpenCV (``cv2.VideoCapture`` / ``cv2.VideoWriter``) fallback so all
core visual video workflows operate 100% offline even when ``ffmpeg`` is absent.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from morblm.vision.analyzer import ImageAnalyzer
from morblm.vision.ocr_vlm import OCREngine, SETUP_SCRIPT_HINT, VLMEngine

_FOURCC_BY_EXT = {
    ".mp4": ("mp4v", "avc1"),
    ".m4v": ("mp4v",),
    ".mov": ("mp4v",),
    ".avi": ("MJPG", "XVID"),
    ".mkv": ("mp4v", "XVID"),
}


def format_timestamp(seconds: float) -> str:
    """Format seconds into ``HH:MM:SS.mmm``."""
    sec = max(0.0, float(seconds))
    total_ms = int(round(sec * 1000.0))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def normalize_asr_punctuation(text: str) -> str:
    """Stage 18.3 Whisper ASR punctuation normalization.

    Strips Whisper trailing punctuation artifacts around numbers (e.g. ``"0.50,"`` -> ``"0.50"``),
    normalizes repeated ellipses/whitespace, and preserves Ukrainian/English alphanumeric tokens.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    # Collapse repeated whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Exact Stage 18.3 rule: strip Whisper trailing punctuation attached to numbers
    cleaned = re.sub(r"(\d)[,;.:!?]+(?=\s|$)", r"\1", cleaned)
    # Remove stray trailing ellipsis artifacts often appended by Whisper on short segments
    cleaned = re.sub(r"\.{3,}\s*$", "", cleaned).strip()
    return cleaned


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str:
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _frame_features(bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized 3D HSV/RGB color histogram and downscaled grayscale thumbnail."""
    small = cv2.resize(bgr_frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return hist.flatten(), gray


def _compute_scene_score(
    feat_a: tuple[np.ndarray, np.ndarray],
    feat_b: tuple[np.ndarray, np.ndarray],
) -> tuple[float, float]:
    """Return ``(scene_score in [0, 1], hist_correlation in [-1, 1])``."""
    hist_a, gray_a = feat_a
    hist_b, gray_b = feat_b
    bhatt = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))
    bhatt = max(0.0, min(1.0, bhatt))
    corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    corr = max(-1.0, min(1.0, corr))
    mad = float(np.mean(np.abs(gray_a - gray_b)) / 255.0)
    score = min(1.0, max(bhatt, 0.55 * bhatt + 0.45 * mad))
    return score, corr


def _default_models_dir() -> Path:
    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))
    return data_dir / "models"


class VideoAnalyzer:
    """Offline video probe, keyframe extraction, trimming, ASR, and timeline analyzer."""

    def __init__(
        self,
        image_analyzer: ImageAnalyzer | None = None,
        ocr_engine: OCREngine | None = None,
        vlm_engine: VLMEngine | None = None,
        models_dir: str | Path | None = None,
        prefer_ffmpeg: bool = True,
    ):
        self.image_analyzer = image_analyzer or ImageAnalyzer()
        self.ocr_engine = ocr_engine or OCREngine()
        self.vlm_engine = vlm_engine or VLMEngine(
            models_dir=models_dir, analyzer=self.image_analyzer, ocr_engine=self.ocr_engine
        )
        self.models_dir = Path(models_dir) if models_dir is not None else _default_models_dir()
        self.prefer_ffmpeg = bool(prefer_ffmpeg)

        self._asr_lock = threading.Lock()
        self._asr_model: Any = None
        self._asr_model_key: tuple[str, str] | None = None

    def _ffmpeg_bin(self) -> str | None:
        return shutil.which("ffmpeg") if self.prefer_ffmpeg else None

    def _ffprobe_bin(self) -> str | None:
        return shutil.which("ffprobe") if self.prefer_ffmpeg else None

    def probe(self, video_path: str | Path) -> dict[str, Any]:
        """Probe video metadata using ``ffprobe`` when available, else OpenCV fallback."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        file_size_kb = round(path.stat().st_size / 1024.0, 2)
        ffprobe = self._ffprobe_bin()
        if ffprobe:
            try:
                cmd = [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
                data = json.loads(proc.stdout or "{}")
                streams = data.get("streams", [])
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
                if v_stream is not None:
                    width = int(v_stream.get("width", 0))
                    height = int(v_stream.get("height", 0))
                    fps = _parse_rate(v_stream.get("avg_frame_rate")) or _parse_rate(
                        v_stream.get("r_frame_rate")
                    )
                    fmt = data.get("format", {})
                    duration = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
                    nb_frames = v_stream.get("nb_frames")
                    if nb_frames and str(nb_frames).isdigit():
                        frame_count = int(nb_frames)
                    elif duration > 0 and fps > 0:
                        frame_count = int(round(duration * fps))
                    else:
                        frame_count = 0
                    if duration <= 0 and fps > 0 and frame_count > 0:
                        duration = frame_count / fps

                    return {
                        "path": str(path),
                        "duration_sec": round(duration, 3),
                        "fps": round(fps, 3),
                        "frame_count": int(frame_count),
                        "width": width,
                        "height": height,
                        "has_audio": a_stream is not None,
                        "codec": str(v_stream.get("codec_name", "")),
                        "file_size_kb": file_size_kb,
                        "backend": "ffprobe",
                    }
            except Exception:
                # Fall through cleanly to OpenCV backend
                pass

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video with OpenCV: {path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0))
            width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0))
            height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0))

            if frame_count <= 0:
                counted = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if width == 0 or height == 0:
                        height, width = frame.shape[:2]
                    counted += 1
                frame_count = counted

            duration = (frame_count / fps) if fps > 0 else 0.0
        finally:
            cap.release()

        return {
            "path": str(path),
            "duration_sec": round(duration, 3),
            "fps": round(fps, 3),
            "frame_count": int(frame_count),
            "width": width,
            "height": height,
            "has_audio": None,  # OpenCV VideoCapture does not inspect audio streams
            "codec": "",
            "file_size_kb": file_size_kb,
            "backend": "opencv",
        }

    def _extract_keyframes_ffmpeg(
        self,
        video_path: Path,
        out_dir: Path,
        scene_threshold: float,
        max_frames: int,
        min_interval_sec: float,
        dedup_hamming: int,
    ) -> list[dict[str, Any]] | None:
        ffmpeg = self._ffmpeg_bin()
        if not ffmpeg:
            return None

        probe_info = self.probe(video_path)
        fps = probe_info["fps"] if probe_info["fps"] > 0 else 25.0

        tmp_pattern = str(out_dir / "_ff_scene_%05d.jpg")
        # Include frame 0 plus scene-cut frames above threshold
        vf = f"select='eq(n,0)+gt(scene,{scene_threshold:.3f})',showinfo"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-vsync",
            "vfr",
            "-q:v",
            "3",
            tmp_pattern,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except Exception:
            return None

        raw_files = sorted(out_dir.glob("_ff_scene_*.jpg"))
        if proc.returncode != 0 or not raw_files:
            for f in raw_files:
                f.unlink(missing_ok=True)
            return None

        # Parse pts_time from showinfo stderr lines
        pts_matches = re.findall(r"pts_time:([0-9.]+)", proc.stderr or "")
        keyframes: list[dict[str, Any]] = []
        last_saved_ts = -1e9
        last_saved_dhash: str | None = None
        last_saved_feat: tuple[np.ndarray, np.ndarray] | None = None

        for idx, raw_file in enumerate(raw_files):
            ts = float(pts_matches[idx]) if idx < len(pts_matches) else (idx / fps)
            frame_bgr = cv2.imread(str(raw_file))
            if frame_bgr is None:
                raw_file.unlink(missing_ok=True)
                continue

            feat = _frame_features(frame_bgr)
            dhash = self.image_analyzer.compute_dhash(frame_bgr)
            scene_score = 1.0
            is_dup = False

            if last_saved_feat is not None and last_saved_dhash is not None:
                scene_score, hist_corr = _compute_scene_score(last_saved_feat, feat)
                ham = self.image_analyzer.dhash_hamming_distance(last_saved_dhash, dhash)
                if (ts - last_saved_ts) < min_interval_sec:
                    is_dup = True
                elif ham <= dedup_hamming and hist_corr >= 0.92:
                    is_dup = True

            if is_dup or len(keyframes) >= max_frames:
                raw_file.unlink(missing_ok=True)
                continue

            ts_str = format_timestamp(ts)
            final_path = out_dir / f"keyframe_{len(keyframes) + 1:04d}_{ts_str.replace(':', '-')}.jpg"
            raw_file.replace(final_path)

            keyframes.append({
                "timestamp_sec": round(ts, 3),
                "timestamp_str": ts_str,
                "frame_idx": int(round(ts * fps)),
                "path": str(final_path),
                "scene_score": round(scene_score, 4),
                "dhash": dhash,
                "backend": "ffmpeg",
            })
            last_saved_ts = ts
            last_saved_dhash = dhash
            last_saved_feat = feat

        return keyframes

    def extract_keyframes(
        self,
        video_path: str | Path,
        out_dir: str | Path,
        scene_threshold: float = 0.30,
        max_frames: int = 20,
        min_interval_sec: float = 1.0,
        dedup_hamming: int = 6,
    ) -> list[dict[str, Any]]:
        """Extract deduplicated scene keyframes using ``ffmpeg`` if available, else OpenCV."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        ff_res = self._extract_keyframes_ffmpeg(
            path,
            out_path,
            scene_threshold=float(scene_threshold),
            max_frames=int(max_frames),
            min_interval_sec=float(min_interval_sec),
            dedup_hamming=int(dedup_hamming),
        )
        if ff_res is not None:
            return ff_res

        # Pure OpenCV scene-change detection + dHash deduplication
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video with OpenCV: {path}")

        keyframes: list[dict[str, Any]] = []
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 25.0

            frame_idx = 0
            prev_feat: tuple[np.ndarray, np.ndarray] | None = None
            last_saved_feat: tuple[np.ndarray, np.ndarray] | None = None
            last_saved_dhash: str | None = None
            last_saved_ts = -1e9

            while len(keyframes) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break

                ts = frame_idx / fps
                feat = _frame_features(frame)

                save_this = False
                scene_score = 0.0

                if not keyframes:
                    # Always capture opening frame
                    save_this = True
                    scene_score = 1.0
                else:
                    assert prev_feat is not None and last_saved_feat is not None
                    step_score, _ = _compute_scene_score(prev_feat, feat)
                    anchor_score, anchor_corr = _compute_scene_score(last_saved_feat, feat)
                    scene_score = max(step_score, anchor_score)

                    if scene_score >= scene_threshold and (ts - last_saved_ts) >= min_interval_sec:
                        dhash = self.image_analyzer.compute_dhash(frame)
                        assert last_saved_dhash is not None
                        ham = self.image_analyzer.dhash_hamming_distance(last_saved_dhash, dhash)
                        # Deduplicate only when both perceptual hash and color distribution match
                        if not (ham <= dedup_hamming and anchor_corr >= 0.92):
                            save_this = True

                if save_this:
                    dhash = self.image_analyzer.compute_dhash(frame)
                    ts_str = format_timestamp(ts)
                    fname = f"keyframe_{len(keyframes) + 1:04d}_{ts_str.replace(':', '-')}.jpg"
                    kf_path = out_path / fname
                    cv2.imwrite(str(kf_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                    keyframes.append({
                        "timestamp_sec": round(ts, 3),
                        "timestamp_str": ts_str,
                        "frame_idx": int(frame_idx),
                        "path": str(kf_path),
                        "scene_score": round(float(scene_score), 4),
                        "dhash": dhash,
                        "backend": "opencv",
                    })
                    last_saved_feat = feat
                    last_saved_dhash = dhash
                    last_saved_ts = ts

                prev_feat = feat
                frame_idx += 1
        finally:
            cap.release()

        return keyframes

    def extract_audio(
        self,
        video_path: str | Path,
        out_wav: str | Path,
        sample_rate: int = 16000,
        mono: bool = True,
    ) -> dict[str, Any]:
        """Extract PCM WAV audio track via ``ffmpeg`` when installed; return clear status otherwise."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        wav_path = Path(out_wav)
        ffmpeg = self._ffmpeg_bin()
        if not ffmpeg:
            return {
                "available": False,
                "extracted": False,
                "backend": None,
                "video_path": str(path),
                "audio_path": None,
                "reason": "ffmpeg binary is not installed in PATH; audio extraction requires ffmpeg.",
                "setup_hint": "Install ffmpeg (`sudo apt-get install -y ffmpeg`) to enable audio extraction.",
            }

        wav_path.parent.mkdir(parents=True, exist_ok=True)
        channels = "1" if mono else "2"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(int(sample_rate)),
            "-ac",
            channels,
            str(wav_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except Exception as exc:
            return {
                "available": True,
                "extracted": False,
                "backend": "ffmpeg",
                "video_path": str(path),
                "audio_path": None,
                "reason": f"ffmpeg execution failed: {exc}",
            }

        if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size == 0:
            wav_path.unlink(missing_ok=True)
            stderr_tail = (proc.stderr or "").strip().splitlines()[-3:]
            return {
                "available": True,
                "extracted": False,
                "backend": "ffmpeg",
                "video_path": str(path),
                "audio_path": None,
                "reason": "Video has no audio stream or ffmpeg extraction failed: "
                + " | ".join(stderr_tail),
            }

        return {
            "available": True,
            "extracted": True,
            "backend": "ffmpeg",
            "video_path": str(path),
            "audio_path": str(wav_path),
            "sample_rate": int(sample_rate),
            "channels": int(channels),
            "file_size_kb": round(wav_path.stat().st_size / 1024.0, 2),
        }

    def trim_clip(
        self,
        video_path: str | Path,
        dst_path: str | Path,
        start_sec: float,
        end_sec: float,
    ) -> dict[str, Any]:
        """Trim a video segment ``[start_sec, end_sec]`` via ``ffmpeg`` or OpenCV ``VideoWriter``."""
        src = Path(video_path)
        if not src.is_file():
            raise FileNotFoundError(f"Video file not found: {src}")
        start_f, end_f = float(start_sec), float(end_sec)
        if start_f < 0 or end_f <= start_f:
            raise ValueError(f"Invalid trim range: start_sec={start_f}, end_sec={end_f}")

        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        ffmpeg = self._ffmpeg_bin()
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-ss",
                f"{start_f:.3f}",
                "-to",
                f"{end_f:.3f}",
                "-i",
                str(src),
                "-c",
                "copy",
                str(dst),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                if proc.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
                    meta = self.probe(dst)
                    return {
                        "src": str(src),
                        "dst": str(dst),
                        "start_sec": start_f,
                        "end_sec": end_f,
                        "duration_sec": meta["duration_sec"],
                        "frames_written": meta["frame_count"],
                        "fps": meta["fps"],
                        "width": meta["width"],
                        "height": meta["height"],
                        "backend": "ffmpeg",
                    }
            except Exception:
                pass

        # Pure OpenCV VideoCapture -> VideoWriter fallback
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video with OpenCV: {src}")

        frames_written = 0
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 25.0
            width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0))
            height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0))

            start_frame = int(round(start_f * fps))
            end_frame = int(round(end_f * fps))

            ext = dst.suffix.lower()
            fourcc_candidates = _FOURCC_BY_EXT.get(ext, ("mp4v", "MJPG"))

            writer = None
            chosen_fourcc = None
            if width > 0 and height > 0:
                for cc in fourcc_candidates:
                    w_try = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*cc), fps, (width, height))
                    if w_try.isOpened():
                        writer = w_try
                        chosen_fourcc = cc
                        break
                    w_try.release()

            if writer is None:
                raise RuntimeError(
                    f"Could not initialize cv2.VideoWriter for {dst} (tried {fourcc_candidates})"
                )

            try:
                idx = 0
                while idx < end_frame:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx >= start_frame:
                        writer.write(frame)
                        frames_written += 1
                    idx += 1
            finally:
                writer.release()
        finally:
            cap.release()

        return {
            "src": str(src),
            "dst": str(dst),
            "start_sec": start_f,
            "end_sec": end_f,
            "duration_sec": round(frames_written / fps, 3) if fps > 0 else 0.0,
            "frames_written": int(frames_written),
            "fps": round(fps, 3),
            "width": int(width),
            "height": int(height),
            "codec": chosen_fourcc,
            "backend": "opencv",
        }

    def _get_whisper_model(self, model_size: str, compute_type: str) -> Any | None:
        key = (model_size, compute_type)
        if self._asr_model is not None and self._asr_model_key == key:
            return self._asr_model

        with self._asr_lock:
            if self._asr_model is not None and self._asr_model_key == key:
                return self._asr_model
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError:
                return None

            # Prefer local CGE_DATA/models/faster-whisper-<size> directory if present
            local_cand = self.models_dir / f"faster-whisper-{model_size}"
            model_ref = str(local_cand) if local_cand.is_dir() else model_size
            self._asr_model = WhisperModel(model_ref, device="cpu", compute_type=compute_type)
            self._asr_model_key = key
            return self._asr_model

    def unload_asr(self) -> dict[str, Any]:
        """Unload faster-whisper model from CPU RAM."""
        with self._asr_lock:
            was_loaded = self._asr_model is not None
            self._asr_model = None
            self._asr_model_key = None
        gc.collect()
        return {"unloaded": was_loaded}

    def transcribe_audio(
        self,
        audio_path: str | Path,
        language: str = "uk",
        model_size: str = "small",
        compute_type: str = "int8",
    ) -> dict[str, Any]:
        """Transcribe audio via lazy ``faster_whisper`` INT8 with Stage 18.3 punctuation normalization."""
        model = self._get_whisper_model(model_size=model_size, compute_type=compute_type)
        if model is None:
            return {
                "available": False,
                "backend": None,
                "language": language,
                "audio_path": str(audio_path),
                "segments": [],
                "full_text": "",
                "normalized_text": "",
                "setup_hint": (
                    "Optional package `faster-whisper` is not installed. " + SETUP_SCRIPT_HINT
                ),
            }

        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        segments_iter, info = model.transcribe(
            str(path),
            language=language or None,
            vad_filter=True,
        )
        segments: list[dict[str, Any]] = []
        raw_parts: list[str] = []
        norm_parts: list[str] = []

        for seg in segments_iter:
            raw_txt = (seg.text or "").strip()
            norm_txt = normalize_asr_punctuation(raw_txt)
            segments.append({
                "start_sec": round(float(seg.start), 3),
                "end_sec": round(float(seg.end), 3),
                "start_str": format_timestamp(float(seg.start)),
                "end_str": format_timestamp(float(seg.end)),
                "raw_text": raw_txt,
                "text": norm_txt,
            })
            if raw_txt:
                raw_parts.append(raw_txt)
            if norm_txt:
                norm_parts.append(norm_txt)

        detected_lang = getattr(info, "language", language)
        full_raw = " ".join(raw_parts).strip()
        full_norm = normalize_asr_punctuation(" ".join(norm_parts))

        return {
            "available": True,
            "backend": "faster_whisper",
            "model_size": model_size,
            "compute_type": compute_type,
            "language": detected_lang,
            "audio_path": str(path),
            "segments": segments,
            "full_text": full_raw,
            "normalized_text": full_norm,
        }

    @staticmethod
    def _ingest_timeline_to_memory(
        video_path: Path,
        timeline: list[dict[str, Any]],
        memory_graph: Any,
        base_time: datetime | None = None,
    ) -> tuple[list[str], list[str]]:
        """Ingest timestamped video timeline events into TemporalMemoryGraph or AtomicMemoryStore."""
        tgraph = None
        store = None
        if hasattr(memory_graph, "store") and hasattr(memory_graph, "add_edge"):
            tgraph = memory_graph
            store = memory_graph.store
        elif hasattr(memory_graph, "record_claim"):
            store = memory_graph
        else:
            raise TypeError(
                "memory_graph must be a TemporalMemoryGraph or AtomicMemoryStore instance"
            )

        origin = base_time or datetime.now(timezone.utc)
        video_entity = f"video:{video_path.stem}"
        ingested_fact_ids: list[str] = []
        ingested_edge_ids: list[str] = []
        prev_event_node: str | None = None

        for idx, entry in enumerate(timeline):
            ts = float(entry["timestamp_sec"])
            ts_str = str(entry["timestamp_str"])
            valid_from = (origin + timedelta(seconds=ts)).isoformat()
            source_id = f"video:{video_path.name}#t={ts:.2f}s"

            parts = [entry.get("visual_summary", "").strip()]
            if entry.get("ocr_text"):
                parts.append(f"OCR: {entry['ocr_text'].strip()}")
            if entry.get("asr_text"):
                parts.append(f"ASR: {entry['asr_text'].strip()}")
            combined = " | ".join(p for p in parts if p) or f"Keyframe at {ts_str}"

            fact = store.record_claim(
                entity=video_entity,
                attribute=f"event@{ts_str}",
                value=combined,
                epistemic_type="fact",
                source_id=source_id,
                evidence_quote=combined,
                valid_from=valid_from,
                confidence=1.0,
                supersede_existing=False,
            )
            ingested_fact_ids.append(fact.fact_id)

            if tgraph is not None:
                event_node = f"{video_entity}@{ts_str}"
                e1 = tgraph.add_edge(
                    video_entity, "has_event", event_node, source_id=source_id, valid_from=valid_from
                )
                ingested_edge_ids.append(e1.edge_id)
                if prev_event_node is not None:
                    e2 = tgraph.add_edge(
                        prev_event_node,
                        "followed_by",
                        event_node,
                        source_id=source_id,
                        valid_from=valid_from,
                    )
                    ingested_edge_ids.append(e2.edge_id)
                prev_event_node = event_node

        return ingested_fact_ids, ingested_edge_ids

    @staticmethod
    def search_timeline(
        timeline_or_report: list[dict[str, Any]] | dict[str, Any],
        query: str = "",
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        """Search an analyzed video timeline by keyword substring and/or timestamp range."""
        timeline = (
            timeline_or_report["timeline"]
            if isinstance(timeline_or_report, dict)
            else timeline_or_report
        )
        q_low = (query or "").strip().lower()
        matches: list[dict[str, Any]] = []
        for entry in timeline:
            ts = float(entry.get("timestamp_sec", 0.0))
            if start_sec is not None and ts < float(start_sec):
                continue
            if end_sec is not None and ts > float(end_sec):
                continue
            if q_low:
                haystack = " ".join(
                    str(entry.get(k, "") or "")
                    for k in ("timestamp_str", "visual_summary", "ocr_text", "asr_text")
                ).lower()
                if q_low not in haystack:
                    continue
            matches.append(entry)
        return matches

    def analyze_video(
        self,
        video_path: str | Path,
        out_dir: str | Path | None = None,
        run_ocr: bool = True,
        run_vlm: bool = False,
        run_asr: bool = True,
        memory_graph: Any = None,
        scene_threshold: float = 0.30,
        max_frames: int = 20,
        min_interval_sec: float = 1.0,
        language: str = "uk",
    ) -> dict[str, Any]:
        """Run end-to-end offline video analysis and build a unified searchable timeline.

        Optionally ingests timestamped events into ``TemporalMemoryGraph`` or
        ``AtomicMemoryStore`` when ``memory_graph`` is provided.
        """
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        work_dir = (
            Path(out_dir)
            if out_dir is not None
            else Path(tempfile.mkdtemp(prefix=f"morblm_video_{path.stem}_"))
        )
        frames_dir = work_dir / "keyframes"
        frames_dir.mkdir(parents=True, exist_ok=True)

        probe_info = self.probe(path)
        keyframes = self.extract_keyframes(
            path,
            out_dir=frames_dir,
            scene_threshold=scene_threshold,
            max_frames=max_frames,
            min_interval_sec=min_interval_sec,
        )

        audio_info: dict[str, Any] | None = None
        asr_info: dict[str, Any] | None = None
        asr_segments: list[dict[str, Any]] = []

        if run_asr:
            wav_path = work_dir / f"{path.stem}.wav"
            audio_info = self.extract_audio(path, wav_path)
            if audio_info.get("extracted") and audio_info.get("audio_path"):
                asr_info = self.transcribe_audio(audio_info["audio_path"], language=language)
                asr_segments = asr_info.get("segments", [])
            else:
                asr_info = {
                    "available": False,
                    "backend": None,
                    "language": language,
                    "segments": [],
                    "full_text": "",
                    "normalized_text": "",
                    "reason": audio_info.get("reason", "Audio extraction unavailable"),
                }

        timeline: list[dict[str, Any]] = []
        for idx, kf in enumerate(keyframes):
            frame_path = kf["path"]
            ts = float(kf["timestamp_sec"])
            next_ts = (
                float(keyframes[idx + 1]["timestamp_sec"])
                if idx + 1 < len(keyframes)
                else max(float(probe_info.get("duration_sec", ts)), ts + 1.0) + 1e-3
            )

            ocr_text = ""
            ocr_res: dict[str, Any] = {"available": False, "full_text": ""}
            if run_ocr:
                ocr_res = self.ocr_engine.extract_text(frame_path)
                ocr_text = (ocr_res.get("full_text") or "").strip()

            if run_vlm:
                vlm_res = self.vlm_engine.describe(frame_path)
                visual_summary = str(vlm_res.get("description", "")).strip()
            else:
                analysis = self.image_analyzer.analyze(frame_path)
                top_hex = ", ".join(c["hex"] for c in analysis["dominant_colors"][:3]) or "n/a"
                blur_lbl = "blurry" if analysis["is_blurry"] else "sharp"
                visual_summary = (
                    f"{analysis['width']}x{analysis['height']} frame "
                    f"(brightness={analysis['brightness_mean']:.1f}, {blur_lbl}, "
                    f"edges={analysis['edge_density']:.2f}, colors=[{top_hex}])"
                )

            # Align ASR segments overlapping [ts, next_ts)
            overlapping_asr = [
                seg["text"]
                for seg in asr_segments
                if seg.get("text") and float(seg["end_sec"]) > ts and float(seg["start_sec"]) < next_ts
            ]
            asr_text = normalize_asr_punctuation(" ".join(overlapping_asr))

            timeline.append({
                "timestamp_sec": kf["timestamp_sec"],
                "timestamp_str": kf["timestamp_str"],
                "frame_idx": kf["frame_idx"],
                "frame_path": frame_path,
                "scene_score": kf["scene_score"],
                "visual_summary": visual_summary,
                "ocr_text": ocr_text,
                "asr_text": asr_text,
            })

        memory_facts: list[str] = []
        memory_edges: list[str] = []
        if memory_graph is not None and timeline:
            memory_facts, memory_edges = self._ingest_timeline_to_memory(
                path, timeline, memory_graph
            )

        return {
            "video_path": str(path),
            "out_dir": str(work_dir),
            "probe": probe_info,
            "keyframes_count": len(timeline),
            "audio": audio_info,
            "asr": asr_info,
            "timeline": timeline,
            "memory_facts_ingested": memory_facts,
            "memory_edges_ingested": memory_edges,
        }
