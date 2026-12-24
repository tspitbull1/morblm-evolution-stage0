"""MorbLM v2.0 — Modular CPU-First Multimodal, Document, Ukrainian, ZSU Statutes & Evidence-Preserving AI Runtime."""

from typing import Any

__all__ = ["MorbLMv2Runtime"]


def __getattr__(name: str) -> Any:
    if name == "MorbLMv2Runtime":
        from morblm.runtime_v2 import MorbLMv2Runtime

        return MorbLMv2Runtime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
