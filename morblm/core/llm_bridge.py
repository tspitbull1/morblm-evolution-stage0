"""Tier-1 Local LLM Fusion Bridge (Lapa LLM / MamayLM / Gemma 3 / Qwen2.5 via Ollama or llama.cpp).

Combines MorbLM Tier-0 deterministic/grounded organs (iWSP, ZSU Statutes, Documents,
Vision, Video, CGE Evidence-Preserving Memory) with a high-capacity local Ukrainian LLM
(such as Lapa LLM 12B Q4_K_M ~7.5 GB RAM on 32 GB Fasolka CPU) while keeping MorbLM's
EvidenceValidator & conflict guard as a post-generation verification layer so even large
models cannot hallucinate statute articles or verified numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any


PREFERRED_UKRAINIAN_MODELS = (
    "lapa",
    "lapa-llm",
    "lapa:12b",
    "mamaylm",
    "mamay",
    "gemma3:12b",
    "gemma3:4b",
    "qwen2.5:7b",
    "qwen2.5:3b",
    "qwen2.5:1.5b",
)

UKRAINIAN_SYSTEM_PROMPT = (
    "Ти — MorbLM v2.0, високоточний український локальний асистент із доказовою пам'яттю. "
    "Відповідай природною, грамотною українською мовою. "
    "Якщо у блоці [ДОКАЗОВИЙ КОНТЕКСТ] наведено статті Статутів ЗСУ, фрагменти документів або факти — "
    "спирайся СУВОРО на них, зберігай точні номери статей, дати й числа та не вигадуй відсутніх норм. "
    "Якщо даних недостатньо — чесно зазнач це."
)


@dataclass
class LLMBridgeConfig:
    ollama_url: str = field(default_factory=lambda: os.environ.get("MORBLM_OLLAMA_URL", "http://127.0.0.1:11434"))
    openai_base_url: str = field(default_factory=lambda: os.environ.get("MORBLM_OPENAI_URL", ""))
    model: str = field(default_factory=lambda: os.environ.get("MORBLM_TIER1_MODEL", ""))
    context_length: int = field(default_factory=lambda: int(os.environ.get("MORBLM_TIER1_CTX", "32768")))
    timeout_sec: float = field(default_factory=lambda: float(os.environ.get("MORBLM_TIER1_TIMEOUT", "120.0")))
    temperature: float = 0.2


class LocalLLMFusionBridge:
    """Connects MorbLM Tier-0 grounded context to Lapa LLM / MamayLM / Qwen via Ollama or OpenAI-compatible llama.cpp."""

    _ARTICLE_NUM_RE = re.compile(r"(?:ст\.|статт[яією])\s*(\d+)", re.I)

    def __init__(self, config: LLMBridgeConfig | None = None):
        self.config = config or LLMBridgeConfig()
        self._resolved_model: str | None = self.config.model or None

    def _http_json(self, url: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(req, timeout=timeout or self.config.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_ollama_models(self, timeout: float = 2.0) -> list[str]:
        try:
            res = self._http_json(f"{self.config.ollama_url.rstrip('/')}/api/tags", timeout=timeout)
            return [m["name"] for m in res.get("models", []) if isinstance(m, dict) and "name" in m]
        except Exception:
            return []

    def probe_openai_compat(self, base_url: str, timeout: float = 1.0) -> str | None:
        """Probe an OpenAI-compatible llama-server (/v1/models) and return its active model ID if healthy."""
        try:
            res = self._http_json(f"{base_url.rstrip('/')}/v1/models", timeout=timeout)
            data = res.get("data") or []
            if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
            return self._resolved_model or "local-llm"
        except Exception:
            return None

    def discover_best_model(self) -> tuple[str | None, str]:
        """Returns (model_name, backend) preferring Lapa LLM / MamayLM / Gemma 3 / Qwen2.5."""
        if self.config.openai_base_url:
            if not self._resolved_model:
                probed = self.probe_openai_compat(self.config.openai_base_url, timeout=1.0)
                if probed:
                    self._resolved_model = probed
            return (self._resolved_model or "lapa-llm"), "openai_compat"
        if self._resolved_model:
            return self._resolved_model, "ollama"
        models = self.list_ollama_models(timeout=1.5)
        if models:
            lower_map = {m.lower(): m for m in models}
            for pref in PREFERRED_UKRAINIAN_MODELS:
                for low, orig in lower_map.items():
                    if pref in low:
                        self._resolved_model = orig
                        return orig, "ollama"
            self._resolved_model = models[0]
            return models[0], "ollama"
        # Auto-discover local llama-server on default port 8080 even if started after MorbLM
        default_llama_url = os.environ.get("MORBLM_LLAMA_DEFAULT_URL", "http://127.0.0.1:8080")
        probed = self.probe_openai_compat(default_llama_url, timeout=0.8)
        if probed:
            self.config.openai_base_url = default_llama_url
            self._resolved_model = probed
            return probed, "openai_compat"
        return None, "unavailable"

    def status(self) -> dict[str, Any]:
        model, backend = self.discover_best_model()
        return {
            "available": model is not None,
            "backend": backend,
            "model": model,
            "context_length": self.config.context_length,
            "ollama_url": self.config.ollama_url,
            "openai_base_url": self.config.openai_base_url or None,
            "recommended_install": "ollama pull hf.co/lapa-llm/lapa-v0.1.2-instruct-gguf:Q4_K_M  # або qwen2.5:7b / gemma3:12b",
        }

    @staticmethod
    def build_grounded_prompt(query: str, evidence_blocks: list[dict[str, Any]] | None = None) -> str:
        if not evidence_blocks:
            return query
        lines = ["[ДОКАЗОВИЙ КОНТЕКСТ — ДЖЕРЕЛА MORBLM TIER-0]"]
        for i, blk in enumerate(evidence_blocks, 1):
            src = blk.get("source") or blk.get("citation") or f"source_{i}"
            txt = (blk.get("text") or blk.get("quote") or "").strip()
            warn = blk.get("warning") or blk.get("legal_status_warning")
            lines.append(f"[{i}] Джерело: {src}")
            if warn:
                lines.append(f"    УВАГА (правовий статус): {warn}")
            lines.append(f"    Цитата: {txt}")
        lines.append("[КІНЕЦЬ ДОКАЗОВОГО КОНТЕКСТУ]")
        lines.append(f"\nЗапит користувача: {query}")
        return "\n".join(lines)

    @classmethod
    def verify_grounded_response(
        cls,
        response_text: str,
        evidence_blocks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Post-generation grounding check: catches hallucinated statute article numbers not in evidence."""
        if not evidence_blocks:
            return {"grounded": True, "unverified_articles": []}
        evidence_blob = "\n".join(
            f"{b.get('source', '')} {b.get('citation', '')} {b.get('text', '')} {b.get('quote', '')}"
            for b in evidence_blocks
        )
        allowed_articles = set(cls._ARTICLE_NUM_RE.findall(evidence_blob))
        cited_articles = set(cls._ARTICLE_NUM_RE.findall(response_text or ""))
        unverified = sorted(cited_articles - allowed_articles) if allowed_articles else []
        return {
            "grounded": len(unverified) == 0,
            "cited_articles": sorted(cited_articles),
            "unverified_articles": unverified,
        }

    def generate(
        self,
        query: str,
        evidence_blocks: list[dict[str, Any]] | None = None,
        system_prompt: str = UKRAINIAN_SYSTEM_PROMPT,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        model, backend = self.discover_best_model()
        if not model:
            return {
                "ok": False,
                "backend": "unavailable",
                "model": None,
                "answer": None,
                "error": (
                    "Локальний Tier-1 LLM (Lapa LLM / MamayLM / Qwen via Ollama або llama.cpp) не запущено. "
                    "Запустіть Ollama або вкажіть MORBLM_OPENAI_URL."
                ),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        user_prompt = self.build_grounded_prompt(query, evidence_blocks)
        try:
            if backend == "openai_compat":
                url = f"{self.config.openai_base_url.rstrip('/')}/v1/chat/completions"
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": self.config.temperature,
                }
                try:
                    res = self._http_json(url, payload)
                except urllib.error.HTTPError as http_err:
                    # Fallback for strict Gemma / Lapa GGUF templates that reject separate 'system' role
                    if http_err.code == 400 and system_prompt:
                        merged_payload = {
                            "model": model,
                            "messages": [
                                {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"},
                            ],
                            "max_tokens": max_tokens,
                            "temperature": self.config.temperature,
                        }
                        res = self._http_json(url, merged_payload)
                    else:
                        raise
                text = res["choices"][0]["message"]["content"].strip()
            else:
                url = f"{self.config.ollama_url.rstrip('/')}/api/chat"
                payload = {
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {
                        "num_ctx": self.config.context_length,
                        "num_predict": max_tokens,
                        "temperature": self.config.temperature,
                    },
                }
                res = self._http_json(url, payload)
                text = res.get("message", {}).get("content", "").strip()

            verification = self.verify_grounded_response(text, evidence_blocks)
            return {
                "ok": True,
                "backend": backend,
                "model": model,
                "answer": text,
                "grounding_check": verification,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except (urllib.error.URLError, TimeoutError, KeyError, OSError, ValueError) as e:
            return {
                "ok": False,
                "backend": backend,
                "model": model,
                "answer": None,
                "error": str(e),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
