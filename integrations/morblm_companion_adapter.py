#!/usr/bin/env python3
"""
MorbLM Runtime v1.0 Adapter for GuppyLM Desktop Companion (pokemon_companion_app.py).
Acts as a thread-safe Tier-0 fast router before heavy local LLMs (Qwen / Lapa):
  - iWSP Fast Path (0.1–0.8 ms): exact arithmetic, comparisons, structured MEM-10
  - Stage 17.3 Hybrid Fact Conflict Check: IWS-01 numeric gate (<0.2 ms) + AdversarialPairAdapter
  - Escalation: returns handled=False for open-ended chat so Qwen/Lapa takes over
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any
import torch


def _ensure_cge_path(cge_studio_dir: str | Path | None = None) -> Path:
    if cge_studio_dir:
        root = Path(cge_studio_dir).expanduser().resolve()
    elif os.environ.get("CGE_STUDIO_DIR"):
        root = Path(os.environ["CGE_STUDIO_DIR"]).expanduser().resolve()
    else:
        repo_root = Path(__file__).resolve().parent.parent
        root = repo_root if (repo_root / "morblm_unified_cli.py").exists() else (Path.home() / "CGE-Studio").resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class MorbLMCompanionAdapter:
    """Drop-in Tier-0 adapter connecting MorbLMv1Runtime to pokemon_companion_app.py."""

    _NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")

    def __init__(
        self,
        cge_studio_dir: str | Path | None = None,
        escalate_open_ended: bool = True,
        lazy_backbone: bool = True,
        abstain_threshold: float = 0.75,
        verify_integrity: bool = True,
        enable_zsu_statutes: bool = True,
    ):
        self.cge_root = _ensure_cge_path(cge_studio_dir)
        self.escalate_open_ended = escalate_open_ended
        self.abstain_threshold = abstain_threshold
        self.enable_zsu_statutes = enable_zsu_statutes
        self._lock = threading.Lock()
        self._adv_adapter = None
        self._adv_checked = False
        self._zsu_kb = None

        from morblm_unified_cli import MorbLMv1Runtime
        from scripts.run_iws08_mem10_hybrid import iws01_equal

        self._iws01_equal = iws01_equal
        self.rt = MorbLMv1Runtime(lazy_backbone=lazy_backbone, verify_integrity=verify_integrity)

    def _get_zsu_kb(self):
        if self._zsu_kb is None:
            from morblm.zsu_statutes import ZSUStatutesKB
            self._zsu_kb = ZSUStatutesKB()
        return self._zsu_kb

    def _get_adv_adapter(self):
        if not self._adv_checked:
            self._adv_checked = True
            adv_p = self.rt.adv_adapter_path
            if adv_p.exists():
                try:
                    # Verify Ed25519-signed external manifest SHA-256 BEFORE torch.load deserialization
                    if self.rt.verify_integrity:
                        self.rt.verify_artifact_sha256("stage17_3_adv_adapter", adv_p)
                    from scripts.run_stage16_5b_adversarial_fix import AdversarialPairAdapter
                    ckpt = torch.load(str(adv_p), map_location="cpu", weights_only=False)
                    model = AdversarialPairAdapter(d_in=ckpt.get("d_in", 384), d_hid=ckpt.get("d_hid", 48))
                    model.load_state_dict(ckpt["state_dict"])
                    model.eval()
                    self._adv_adapter = model
                except Exception:
                    self._adv_adapter = None
        return self._adv_adapter

    @staticmethod
    def _normalize_asr_text(text: str) -> str:
        # Strip Whisper trailing punctuation artifacts around numbers (e.g. "0.50," -> "0.50")
        return re.sub(r"(\d)[,;.:!?]+(?=\s|$)", r"\1", (text or "").strip())

    def _iws01_numeric_consistent(self, text_a: str, text_b: str) -> tuple[bool, tuple[float, float] | None]:
        """Fast <0.2 ms numeric consistency check via 9-param IWS-01 equality organ (adaptive float scaling)."""
        nums_a = self._NUM_RE.findall(self._normalize_asr_text(text_a))
        nums_b = self._NUM_RE.findall(self._normalize_asr_text(text_b))
        if len(nums_a) == 1 and len(nums_b) == 1:
            va, vb = float(nums_a[0]), float(nums_b[0])
            return self._iws01_equal(self.rt.eq_net, va, vb), (va, vb)
        return True, None

    def check_fact_conflict(self, fact_a: str, fact_b: str) -> dict[str, Any]:
        """Stage 17.3 hybrid conflict check: IWS-01 numeric gate + AdversarialPairAdapter (or Stage 15b fallback)."""
        with self._lock:
            return self._check_fact_conflict_unlocked(fact_a, fact_b)

    def _check_fact_conflict_unlocked(self, fact_a: str, fact_b: str) -> dict[str, Any]:
        num_ok, nums = self._iws01_numeric_consistent(fact_a, fact_b)
        if not num_ok:
            return {
                "consistent": False,
                "method": "stage17_3_iws01_numeric",
                "score": 0.0,
                "numbers": nums,
                "verdict": "CONFLICT (Numeric Mismatch via IWS-01)",
            }

        adv = self._get_adv_adapter()
        if adv is not None:
            ha = self.rt._extract_l5(fact_a)
            hb = self.rt._extract_l5(fact_b)
            with torch.inference_mode():
                prob = float(torch.sigmoid(adv(ha, hb)).item())
            return {
                "consistent": prob >= 0.5,
                "method": "stage17_3_hybrid_iws01_adversarial",
                "score": round(prob, 4),
                "verdict": "CONSISTENT" if prob >= 0.5 else "CONFLICT (Adversarial Semantic Mismatch)",
            }

        # Graceful fallback to Stage 15b view adapter if adversarial weights are absent
        cmp = self.rt.compare_views(fact_a, fact_b)
        score = cmp.get("stage15b_adapter_cosine", 1.0)
        return {
            "consistent": score >= 0.5,
            "method": "stage15b_fallback",
            "score": score,
            "verdict": cmp.get("verdict", "UNKNOWN"),
        }

    def handle_message(
        self,
        user_text: str,
        memory_fact: str | None = None,
        audit_before_escalate: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = (user_text or "").strip()
        if not q:
            return self._pack(False, "empty", None, "neutral", t0)

        with self._lock:
            # 1. Fast iWSP paths (0% backbone overhead, <1 ms)
            if self.rt.is_valid_mem10_schema(q):
                res = self.rt.route_and_answer(q, with_abstain_audit=False)
                emo = "confused" if str(res.get("answer", "")).upper().startswith("ABSTAIN") else "happy"
                return self._pack(True, res["route"], res["answer"], emo, t0, meta=res)

            if self.rt._STRICT_ARITH_RE.match(q) or self.rt._STRICT_CMP_RE.match(q):
                res = self.rt.route_and_answer(q, with_abstain_audit=False)
                return self._pack(True, res["route"], res["answer"], "happy", t0, meta=res)

            # 1b. Fast Tier-0 ZSU Statutes KB (<5 ms, 0% hallucination)
            if self.enable_zsu_statutes and not memory_fact:
                from morblm.runtime_v2 import MorbLMv2Runtime
                if MorbLMv2Runtime.is_zsu_statute_query(q):
                    zsu = self._get_zsu_kb().answer(q)
                    emo = "confused" if not zsu.get("found") else "happy"
                    return self._pack(True, "zsu_statutes_kb", zsu["answer"], emo, t0, meta=zsu)

            # 2. Stage 17.3 Hybrid conflict check against a pinned memory fact
            if memory_fact:
                chk = self._check_fact_conflict_unlocked(memory_fact, q)
                if not chk["consistent"]:
                    return self._pack(
                        True,
                        chk["method"],
                        f"Увага: це суперечить збереженому факту ({memory_fact}).",
                        "alert",
                        t0,
                        meta=chk,
                    )

            # 3. Open-ended Ukrainian query -> escalate to Qwen / Lapa LLM
            if self.escalate_open_ended:
                meta: dict[str, Any] = {}
                if audit_before_escalate:
                    prob = self.rt.abstain_probability(q)
                    meta["stage14_4_abstain_prob"] = prob
                    if prob >= self.abstain_threshold:
                        return self._pack(
                            True,
                            "stage14_4_abstain_gate",
                            "Недостатньо перевірених даних для точної відповіді.",
                            "confused",
                            t0,
                            meta=meta,
                        )
                return self._pack(False, "escalate_to_llm", None, "thinking", t0, meta=meta)

            # 4. Offline micro-mode fallback
            res = self.rt.route_and_answer(
                q,
                with_abstain_audit=True,
                max_new_tokens=24,
                abstain_threshold=self.abstain_threshold,
            )
            emo = "confused" if res["route"] == "stage14_4_abstain_gate" else "neutral"
            return self._pack(True, res["route"], res["answer"], emo, t0, meta=res)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self.rt.info()

    @staticmethod
    def _pack(
        handled: bool,
        route: str,
        answer: str | None,
        emotion: str,
        t0: float,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "handled": handled,
            "route": route,
            "answer": answer,
            "emotion": emotion,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "meta": meta or {},
        }


if __name__ == "__main__":
    import json

    adapter = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
    tests = [
        ("347 + 589", None),
        ("Параметр ZephyrRT.ttl_sec дорівнює 300.", "Факт: ZephyrRT.ttl_sec = 120."),
        ("Система А керує системою Б.", "Система Б керує системою А."),
        ("Привіт, розкажи щось про Пікачу!", None),
    ]
    for msg, mem in tests:
        out = adapter.handle_message(msg, memory_fact=mem)
        print(json.dumps({"input": msg[:48], **out}, ensure_ascii=False))
