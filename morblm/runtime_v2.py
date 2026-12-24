"""MorbLM Runtime v2.0 — Unified Modular CPU-First Workstation built on frozen MorbLM v0.4b + CGE Studio.

Integrates:
  - Frozen MorbLM Runtime v1.0 core (0% base-weight drift, iWSP 32 params, Ed25519 manifest, KV-cache)
  - ZSU Statutes Evidence-Preserving KB (all 4 statutes, SQLite FTS5, TemporalMemoryGraph, 0% hallucination)
  - Document Engine (PDF/DOCX/XLSX/CSV/MD/HTML/JSON reading, editing, diff, FTS5+RRF evidence indexing)
  - Computer Vision & Photo Editor (EXIF/OPSEC strip, deskew, enhance, redact, OCR, SmolVLM2/Florence-2)
  - Offline Video Analyzer (FFmpeg/OpenCV scene keyframes, clip trim, faster-whisper ASR, timeline memory)
  - Ukrainian NLP & Offline Translation (normalization, stemming, proofreading, NLLB-200 CT2 INT8 + glossary)
  - CGE Evidence-Preserving Memory (AutonomousMemoryEngine + TemporalMemoryGraph)
  - UltraFast Embodied CPU primitives (PrefixKVCache, FrameReuseCache, SharedWeightAsyncObserver)
  - Tier-1 Local LLM Fusion Bridge (Lapa LLM / MamayLM / Gemma 3 / Qwen2.5 via Ollama/llama.cpp with grounding check)
"""

from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path
from typing import Any

from morblm.core.llm_bridge import LLMBridgeConfig, LocalLLMFusionBridge
from morblm.core.plugins import PluginRegistry, _process_current_rss_mb
from morblm.core.ultrafast_engine import (
    FrameReuseCache,
    PrefixKVCache,
    SharedWeightAsyncObserver,
)

try:
    from morblm.core.organ_bus import SinglePassOrganBus
except ImportError:
    SinglePassOrganBus = None  # type: ignore[assignment,misc]


class _PurePythonV1Fallback:
    """Lightweight torch-free v1 fallback for Termux/Android ARM64 environments without PyTorch.

    Preserves deterministic Tier-0 arithmetic & comparison routing while letting `MorbLMv2Runtime`
    run ZSU Statutes KB, documents, vision/EXIF, video/FFmpeg, Ukrainian NLP, memory, and Tier-1 LLM
    (llama-server / Ollama / Fasolka) with zero PyTorch dependency.
    """

    _STRICT_ARITH_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-])\s*(-?\d+(?:\.\d+)?)\s*=?\s*$")
    _STRICT_CMP_RE = re.compile(
        r"^\s*(?:max|delta|порівняй)\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*$",
        re.IGNORECASE,
    )

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else Path("MorbLM_v0.4b_sft.pt")

    @staticmethod
    def is_valid_mem10_schema(text: str) -> bool:
        return False

    @staticmethod
    def _fmt_num(val: float) -> str:
        return str(int(val)) if float(val).is_integer() else f"{val:g}"

    def route_and_answer(
        self,
        query: str,
        with_abstain_audit: bool = False,
        max_new_tokens: int = 24,
        abstain_threshold: float = 0.75,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = (query or "").strip()

        m_arith = self._STRICT_ARITH_RE.match(q)
        if m_arith:
            a, op, b = float(m_arith.group(1)), m_arith.group(2), float(m_arith.group(3))
            res = a + b if op == "+" else a - b
            return {
                "route": "iws03_pure_python",
                "answer": self._fmt_num(res),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        m_cmp = self._STRICT_CMP_RE.match(q)
        if m_cmp:
            a, b = float(m_cmp.group(1)), float(m_cmp.group(2))
            q_low = q.lower()
            if q_low.startswith("delta"):
                ans = self._fmt_num(abs(a - b))
            elif q_low.startswith("max"):
                ans = self._fmt_num(max(a, b))
            else:
                ans = f"max={self._fmt_num(max(a, b))}, delta={self._fmt_num(abs(a - b))}"
            return {
                "route": "iws02_pure_python",
                "answer": ans,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        raise FileNotFoundError(
            "PyTorch не встановлено (режим Termux pure-Python): для вільного діалогу підключіть "
            "локальний llama-server (Gemma 3 / Lapa) або перемкніть сервер на Fasolka."
        )

    def info(self, run_verify: bool = True) -> dict[str, Any]:
        return {
            "runtime_version": "pure-python-mobile",
            "torch_available": False,
            "backbone_loaded": False,
            "integrity_verified": None,
        }


class MorbLMv2Runtime:
    """Unified lazy-loading MorbLM Runtime v2.0 orchestrating Tier-0 organs and optional Tier-1 Lapa/Qwen fusion."""

    # Heavyweight organs evicted immediately after turns in mobile_12gb mode
    HEAVY_PLUGINS: tuple[str, ...] = ("vlm", "video", "ocr", "translator")

    # Strict trigger for auto-routing ZSU Statutes queries (never hijacks casual Ukrainian chat!)
    _ZSU_INTENT_RE = re.compile(
        r"(?:"
        r"\b(?:статут[уіомів]*|свс|сгвс)\b|"
        r"(?:\bст\.|\bстатт[яією])\s*\d+\s*(?:свс|дс|сгвс|сс|статут)|"
        r"\b(?:чатов(?:ий|ого|ому|им)|начальник[ау]?\s+варти|розвідн(?:ий|ого)|добовий\s+наряд|"
        r"чергов(?:ий|ого)\s+(?:частини|роти)|днювальн(?:ий|ого)|бойов(?:ий|ого)\s+прапор|"
        r"дисциплінарн(?:е|ого|і|их)\s+стягненн|службов(?:е|ого)\s+розслідуванн|"
        r"явно\s+злочинн(?:ий|ого)\s+наказ|військов(?:е|ого)\s+вітанн|стройов(?:ий|ого)\s+статут)"
        r")",
        re.IGNORECASE,
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        bundle_path: str | Path | None = None,
        onnx_l5_path: str | Path | None = None,
        zsu_db_path: str | Path | None = None,
        doc_index_path: str | Path | None = None,
        lazy_backbone: bool = True,
        verify_integrity: bool = True,
        llm_bridge_config: LLMBridgeConfig | None = None,
        mobile_12gb: bool = False,
    ):
        self.mobile_12gb = bool(mobile_12gb)
        try:
            from morblm_unified_cli import MorbLMv1Runtime

            self.v1: Any = MorbLMv1Runtime(
                model_path=model_path,
                bundle_path=bundle_path,
                onnx_l5_path=onnx_l5_path,
                lazy_backbone=lazy_backbone,
                verify_integrity=verify_integrity,
            )
            self.torch_available = True
        except ImportError:
            self.v1 = _PurePythonV1Fallback(model_path=model_path)
            self.torch_available = False

        self.zsu_db_path = Path(zsu_db_path) if zsu_db_path else None
        self.doc_index_path = Path(doc_index_path) if doc_index_path else None

        # UltraFast Embodied CPU primitives (RUA / VLA patterns)
        if self.mobile_12gb:
            self.prefix_kv_cache = PrefixKVCache(max_entries=4)
            self.frame_reuse_cache = FrameReuseCache(max_entries=32, hamming_threshold=4)
        else:
            self.prefix_kv_cache = PrefixKVCache(max_entries=16)
            self.frame_reuse_cache = FrameReuseCache(max_entries=128, hamming_threshold=4)
        self.async_observer = SharedWeightAsyncObserver(max_workers=1)

        # Tier-1 Lapa LLM / MamayLM / Qwen fusion bridge (lazy discovery)
        if llm_bridge_config is None and self.mobile_12gb and not os.environ.get("MORBLM_TIER1_CTX"):
            llm_bridge_config = LLMBridgeConfig(context_length=4096)
        self.llm_bridge = LocalLLMFusionBridge(llm_bridge_config)

        # 1-pass L5 multi-organ bus (32B protocol; optional when PyTorch is absent on mobile)
        self.organ_bus = SinglePassOrganBus(d_model=384, message_bytes=32) if SinglePassOrganBus is not None else None

        # Thread-safe lazy plugin registry (3 GB plugin ceiling on 12 GB Android vs 24 GB on 32 GB desktop)
        mem_budget_mb = 3072.0 if self.mobile_12gb else 24576.0
        self.plugins = PluginRegistry(memory_budget_mb=mem_budget_mb)
        self._register_plugins()

    def _register_plugins(self) -> None:
        def _load_zsu():
            from morblm.zsu_statutes import ZSUStatutesKB
            return ZSUStatutesKB(db_path=self.zsu_db_path)

        def _load_doc_reader():
            from morblm.documents import DocumentReader
            return DocumentReader()

        def _load_doc_editor():
            from morblm.documents import DocumentEditor
            return DocumentEditor()

        def _load_doc_index():
            from morblm.documents import DocumentEvidenceIndex
            return DocumentEvidenceIndex(db_path=self.doc_index_path or ":memory:")

        def _load_img_analyzer():
            from morblm.vision import ImageAnalyzer
            return ImageAnalyzer()

        def _load_img_editor():
            from morblm.vision import ImageEditor
            return ImageEditor()

        def _load_ocr():
            from morblm.vision import OCREngine
            return OCREngine()

        def _load_vlm():
            from morblm.vision import VLMEngine
            return VLMEngine()

        def _load_video():
            from morblm.video import VideoAnalyzer
            return VideoAnalyzer()

        def _load_ukr_editor():
            from morblm.ukrainian import UkrainianTextEditor
            return UkrainianTextEditor()

        def _load_translator():
            from morblm.translate import OfflineTranslator
            return OfflineTranslator()

        def _load_memory():
            from memory.autonomous_engine import AutonomousMemoryEngine
            return AutonomousMemoryEngine(db_path=":memory:")

        self.plugins.register("zsu_statutes", _load_zsu, description="Offline ZSU Statutes FTS5 + TemporalGraph KB")
        self.plugins.register("doc_reader", _load_doc_reader, description="PDF/DOCX/XLSX/MD/HTML/JSON Document Reader")
        self.plugins.register("doc_editor", _load_doc_editor, description="Safe Document Editor with Backups & Diff")
        self.plugins.register("doc_index", _load_doc_index, description="SQLite FTS5 + RRF Document Evidence Index")
        self.plugins.register("image_analyzer", _load_img_analyzer, description="Image Quality, EXIF/GPS OPSEC & dHash")
        self.plugins.register("image_editor", _load_img_editor, description="Deterministic Photo Editor & Redactor")
        self.plugins.register("ocr", _load_ocr, description="RapidOCR / Tesseract Lazy OCR Engine")
        self.plugins.register("vlm", _load_vlm, description="Compact CPU VLM (SmolVLM2 / Florence-2)")
        self.plugins.register("video", _load_video, description="Offline Video Keyframe, ASR & Timeline Analyzer")
        self.plugins.register("ukrainian_editor", _load_ukr_editor, description="Ukrainian Proofreader & Summarizer")
        self.plugins.register("translator", _load_translator, description="Glossary-Protected NLLB-200 CT2 INT8 Translator")
        self.plugins.register("memory", _load_memory, description="CGE Evidence-Preserving Memory Engine")

    # ------------------------------------------------------------------
    # 1. ZSU Statutes (Статути ЗСУ)
    # ------------------------------------------------------------------
    @classmethod
    def is_zsu_statute_query(cls, text: str) -> bool:
        return bool(cls._ZSU_INTENT_RE.search((text or "").strip()))

    def query_zsu_statutes(
        self,
        query: str,
        statute: str | None = None,
        top_k: int = 5,
        use_tier1_llm: bool = False,
    ) -> dict[str, Any]:
        kb = self.plugins.get("zsu_statutes")
        if statute:
            hits = kb.search(query, statute=statute, top_k=top_k)
            if not hits:
                res = {
                    "found": False,
                    "answer": "ABSTAIN: NOT_FOUND_IN_STATUTES",
                    "citations": [],
                    "legal_warnings": [],
                }
            else:
                warnings = sorted({h["legal_status_warning"] for h in hits if h.get("legal_status_warning")})
                res = {
                    "found": True,
                    "answer": "\n\n".join(f"[{h['citation']}] {h['title']}: {h['text']}" for h in hits[:3]),
                    "citations": hits,
                    "legal_warnings": warnings,
                }
        else:
            res = kb.answer(query, top_k=top_k)

        if use_tier1_llm and res.get("found") and res.get("citations"):
            evidence = [
                {
                    "source": c.get("citation") or f"{c.get('statute_code')} ст. {c.get('article_num')}",
                    "text": c.get("text", ""),
                    "warning": c.get("legal_status_warning"),
                }
                for c in res["citations"][:3]
            ]
            llm_out = self.llm_bridge.generate(query, evidence_blocks=evidence)
            res["tier1_llm"] = llm_out
            if llm_out.get("ok") and llm_out.get("grounding_check", {}).get("grounded"):
                res["synthesized_answer"] = llm_out["answer"]
        return res

    def lookup_zsu_article(self, statute_code: str, article_num: str | int) -> dict[str, Any] | None:
        kb = self.plugins.get("zsu_statutes")
        return kb.lookup_article(statute_code, str(article_num))

    # ------------------------------------------------------------------
    # 2. Documents (Read / Index / Search / Edit)
    # ------------------------------------------------------------------
    def read_document(self, path: str | Path, use_ocr_for_empty_pdf: bool = False) -> dict[str, Any]:
        reader = self.plugins.get("doc_reader")
        ocr_fn = None
        if use_ocr_for_empty_pdf:
            ocr_eng = self.plugins.get("ocr")
            if ocr_eng.is_available():
                ocr_fn = lambda img: ocr_eng.extract_text(img).get("full_text", "")
        doc = reader.read(path, ocr_fn=ocr_fn)
        return doc.to_dict()

    def index_documents(self, path: str | Path) -> dict[str, Any]:
        idx = self.plugins.get("doc_index")
        p = Path(path)
        if p.is_dir():
            return idx.index_directory(p)
        return idx.index_file(p)

    def search_documents(self, query: str, top_k: int = 5) -> dict[str, Any]:
        idx = self.plugins.get("doc_index")
        res = idx.answer(query, top_k=top_k)
        res["found"] = not bool(res.get("abstained", False))
        return res

    def edit_document_replace(self, src: str | Path, dst: str | Path, replacements: dict[str, str]) -> dict[str, Any]:
        return self.plugins.get("doc_editor").replace_text(src, dst, replacements)

    def generate_docx(self, dst: str | Path, title: str, sections: list[tuple[str, str]], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.plugins.get("doc_editor").generate_docx(dst, title, sections, metadata=metadata)

    # ------------------------------------------------------------------
    # 3. Computer Vision & Photo Editing (with RUA FrameReuseCache!)
    # ------------------------------------------------------------------
    def analyze_image(self, image_path: str | Path, use_frame_cache: bool = True) -> dict[str, Any]:
        analyzer = self.plugins.get("image_analyzer")
        dhash = analyzer.compute_dhash(image_path)
        if use_frame_cache:
            cached = self.frame_reuse_cache.lookup(dhash)
            if cached is not None:
                cached["frame_reused"] = True
                return cached
        res = analyzer.analyze(image_path)
        res["frame_reused"] = False
        if use_frame_cache:
            self.frame_reuse_cache.put(dhash, res)
        return res

    def strip_image_exif(self, src: str | Path, dst: str | Path) -> dict[str, Any]:
        return self.plugins.get("image_editor").strip_exif(src, dst)

    def redact_image(self, src: str | Path, dst: str | Path, boxes: list[tuple[int, int, int, int]], mode: str = "blur") -> dict[str, Any]:
        return self.plugins.get("image_editor").redact_regions(src, dst, boxes, mode=mode)

    def edit_image(self, operation: str, src: str | Path, dst: str | Path, **kwargs: Any) -> dict[str, Any]:
        editor = self.plugins.get("image_editor")
        fn = getattr(editor, operation, None)
        if fn is None or operation.startswith("_"):
            raise ValueError(f"Unknown image edit operation: {operation}")
        return fn(src, dst, **kwargs)

    def ocr_image(self, image_path: str | Path) -> dict[str, Any]:
        return self.plugins.get("ocr").extract_text(image_path)

    def describe_image(self, image_path: str | Path, question: str | None = None) -> dict[str, Any]:
        vlm = self.plugins.get("vlm")
        if question:
            return vlm.vqa(image_path, question)
        return vlm.describe(image_path)

    # ------------------------------------------------------------------
    # 4. Offline Video Analysis
    # ------------------------------------------------------------------
    def analyze_video(
        self,
        video_path: str | Path,
        out_dir: str | Path | None = None,
        run_ocr: bool = True,
        run_vlm: bool = False,
        run_asr: bool = True,
        ingest_to_memory: bool = True,
    ) -> dict[str, Any]:
        va = self.plugins.get("video")
        mem_graph = self.plugins.get("memory").tgraph if ingest_to_memory else None
        return va.analyze_video(
            video_path,
            out_dir=out_dir,
            run_ocr=run_ocr,
            run_vlm=run_vlm,
            run_asr=run_asr,
            memory_graph=mem_graph,
        )

    def trim_video(self, src: str | Path, dst: str | Path, start_sec: float, end_sec: float) -> dict[str, Any]:
        return self.plugins.get("video").trim_clip(src, dst, start_sec, end_sec)

    # ------------------------------------------------------------------
    # 5. Ukrainian NLP, Editing & Offline Translation
    # ------------------------------------------------------------------
    def proofread_ukrainian(self, text: str) -> dict[str, Any]:
        res = self.plugins.get("ukrainian_editor").proofread(text)
        return res.to_dict() if hasattr(res, "to_dict") else res.__dict__

    def summarize_ukrainian(self, text: str, max_sentences: int = 3) -> str:
        return self.plugins.get("ukrainian_editor").summarize_extractive(text, max_sentences=max_sentences)

    def translate(
        self,
        text: str,
        src_lang: str = "auto",
        tgt_lang: str = "uk",
        glossary: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        tr = self.plugins.get("translator")
        res = tr.translate(text, src_lang=src_lang, tgt_lang=tgt_lang, glossary=glossary)
        return res.to_dict() if hasattr(res, "to_dict") else res.__dict__

    def translate_document(self, src: str | Path, dst: str | Path, tgt_lang: str = "uk") -> dict[str, Any]:
        return self.plugins.get("translator").translate_document(src, dst, tgt_lang=tgt_lang)

    # ------------------------------------------------------------------
    # 6. CGE Evidence-Preserving Memory + RUA Async Observer
    # ------------------------------------------------------------------
    def observe_fact(self, text: str, source_id: str = "user_session", timestamp: str | None = None) -> Any:
        mem = self.plugins.get("memory")
        return mem.observe(text, source_id=source_id, timestamp=timestamp)

    def submit_async_observation(self, task_name: str, fn, *args: Any, **kwargs: Any):
        return self.async_observer.submit(task_name, fn, *args, **kwargs)

    # ------------------------------------------------------------------
    # 7. Unified Smart Router (Tier-0 Fast Paths -> ZSU -> Tier-1 / v1)
    # ------------------------------------------------------------------
    def route_and_answer(
        self,
        query: str,
        with_abstain_audit: bool = False,
        max_new_tokens: int = 24,
        abstain_threshold: float = 0.75,
        use_tier1_llm: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = (query or "").strip()

        # 1. Strict Tier-0 iWSP paths (0.04–0.2 ms, 0% backbone overhead)
        if self.v1.is_valid_mem10_schema(q) or self.v1._STRICT_ARITH_RE.match(q) or self.v1._STRICT_CMP_RE.match(q):
            return self.v1.route_and_answer(
                q,
                with_abstain_audit=with_abstain_audit,
                max_new_tokens=max_new_tokens,
                abstain_threshold=abstain_threshold,
            )

        # 2. Fast Tier-0 ZSU Statutes KB (<5 ms, 0% hallucination)
        if self.is_zsu_statute_query(q):
            zsu_res = self.query_zsu_statutes(q, use_tier1_llm=use_tier1_llm)
            ans = zsu_res.get("synthesized_answer") or zsu_res.get("answer")
            return {
                "route": "zsu_statutes_kb",
                "found": zsu_res.get("found", False),
                "answer": ans,
                "citations": zsu_res.get("citations", []),
                "legal_warnings": zsu_res.get("legal_warnings", []),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 3. Optional Tier-1 Lapa LLM / MamayLM / Qwen fusion (when explicitly requested & available)
        if use_tier1_llm:
            llm_res = self.llm_bridge.generate(q)
            if llm_res.get("ok"):
                return {
                    "route": f"tier1_llm:{llm_res['model']}",
                    "answer": llm_res["answer"],
                    "grounding_check": llm_res.get("grounding_check"),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 4. Fallback to v1.0 Stage 14.4 ABSTAIN gate + frozen MorbLM_v0.4b_sft KV-cached generation
        return self.v1.route_and_answer(
            q,
            with_abstain_audit=with_abstain_audit,
            max_new_tokens=max_new_tokens,
            abstain_threshold=abstain_threshold,
        )

    def unload_idle_plugins(self, max_idle_sec: float = 300.0) -> list[str]:
        return self.plugins.unload_idle(max_idle_sec=max_idle_sec)

    def enforce_memory_budget(
        self,
        keep_plugins: set[str] | tuple[str, ...] | None = None,
        max_idle_sec: float | None = None,
    ) -> dict[str, Any]:
        """Enforce RAM hygiene (especially strict in ``mobile_12gb`` mode on 12 GB Android devices).

        - In ``mobile_12gb`` mode: immediately evicts heavyweight multimodal/MT plugins
          (``vlm``, ``video``, ``ocr``, ``translator``) after use, evicts idle organs
          past ``max_idle_sec`` (default 45 s), and trims caches/remaining organs if RSS
          still exceeds ``plugins.memory_budget_mb``.
        - In desktop mode: evicts idle organs (default 300 s) and evicts heavy plugins
          only if process RSS exceeds ``plugins.memory_budget_mb``.
        """
        keep = set(keep_plugins or ())
        idle_limit = (45.0 if self.mobile_12gb else 300.0) if max_idle_sec is None else float(max_idle_sec)
        ram_before = _process_current_rss_mb()
        unloaded: list[str] = []

        if self.mobile_12gb:
            for name in self.HEAVY_PLUGINS:
                if name not in keep and self.plugins.is_loaded(name):
                    if self.plugins.unload(name, run_gc=False):
                        unloaded.append(name)

        # Idle eviction
        if idle_limit >= 0:
            for name in self.plugins.list_plugins():
                if name in keep or not self.plugins.is_loaded(name):
                    continue
                st = self.plugins.status(name)
                if st.last_used is not None and (time.time() - st.last_used) >= idle_limit:
                    if self.plugins.unload(name, run_gc=False):
                        unloaded.append(name)

        if unloaded:
            gc.collect()

        # Hard budget check: if still above budget, evict remaining non-kept loaded plugins
        cur_rss = _process_current_rss_mb()
        if cur_rss > self.plugins.memory_budget_mb:
            # First evict heavy plugins even in non-mobile mode
            for name in self.HEAVY_PLUGINS:
                if name not in keep and self.plugins.is_loaded(name):
                    if self.plugins.unload(name, run_gc=False):
                        unloaded.append(name)
            gc.collect()
            cur_rss = _process_current_rss_mb()

        if cur_rss > self.plugins.memory_budget_mb:
            for name in self.plugins.list_plugins():
                if name not in keep and self.plugins.is_loaded(name):
                    if self.plugins.unload(name, run_gc=False):
                        unloaded.append(name)
            if hasattr(self.frame_reuse_cache, "clear"):
                self.frame_reuse_cache.clear()
            if hasattr(self.prefix_kv_cache, "clear"):
                self.prefix_kv_cache.clear()
            gc.collect()

        ram_after = _process_current_rss_mb()
        return {
            "mobile_12gb": self.mobile_12gb,
            "unloaded": unloaded,
            "ram_before_mb": round(ram_before, 2),
            "ram_after_mb": round(ram_after, 2),
            "memory_budget_mb": self.plugins.memory_budget_mb,
            "within_budget": ram_after <= self.plugins.memory_budget_mb,
        }

    def info(self, run_verify: bool = True) -> dict[str, Any]:
        base = self.v1.info(run_verify=run_verify)
        base.update({
            "runtime_v2_version": "MorbLM Runtime v2.0",
            "mobile_12gb": self.mobile_12gb,
            "plugins": self.plugins.summary(),
            "tier1_llm_bridge": self.llm_bridge.status(),
            "ultrafast_caches": {
                "prefix_kv_cache": {
                    "hits": self.prefix_kv_cache.stats.hits,
                    "misses": self.prefix_kv_cache.stats.misses,
                    "hit_rate": self.prefix_kv_cache.stats.hit_rate,
                },
                "frame_reuse_cache": self.frame_reuse_cache.stats(),
            },
        })
        return base

    def shutdown(self) -> None:
        self.async_observer.shutdown(wait=False)
        self.plugins.unload_all()
