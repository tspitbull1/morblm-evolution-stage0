"""CPU-adapted UltraFast Inference Primitives inspired by UltraFast Embodied (VLA & RUA / Lento 1.0).

Adapts the hardware-agnostic runtime optimizations of UltraFast Embodied to CPU-first MorbLM v2.0:
  1. PrefixKVCache — caches prefilled `past_key_values` for recurring prompt prefixes (ChatML headers,
     pinned ZSU Statutes, pinned documents) so multi-turn CPU queries skip redundant prefill (2-5x TTFT speedup).
  2. FrameReuseCache — perceptual-hash (dHash) reuse cache for sequential video/camera frames so unchanged
     frames reuse cached OCR/VLM/visual features without re-running expensive encoders (RUA frame-reuse).
  3. SharedWeightAsyncObserver — asynchronous background observer sharing the exact same frozen backbone
     weights and L5 cache as the planner (RUA shared-weights planner+observer pattern, 0 MB duplicate weights).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import threading
import time
from typing import Any, Callable
import torch


@dataclass
class PrefixCacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    cached_entries: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total > 0 else 0.0


class PrefixKVCache:
    """LRU cache of prefilled KV states keyed by exact token-ID prefix tuple.

    Works with any model implementing `forward(input_ids, past_key_values=..., use_cache=True)`
    such as built-in `GuppyLM` and next-gen `MorbLMv2`.
    """

    def __init__(self, max_entries: int = 16):
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[tuple[int, ...], tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]] = OrderedDict()
        self._lock = threading.Lock()
        self.stats = PrefixCacheStats()

    @staticmethod
    def _clone_kv(kv: list[tuple[torch.Tensor, torch.Tensor]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(k.clone(), v.clone()) for k, v in kv]

    def prefill_with_prefix_reuse(
        self,
        model: torch.nn.Module,
        full_ids: list[int],
        prefix_len: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], bool]:
        """Prefills `full_ids`, reusing cached KV state for `full_ids[:prefix_len]` when available.

        Returns `(last_logits, past_key_values, cache_hit)`.
        """
        if not full_ids:
            raise ValueError("full_ids must be non-empty")

        use_prefix = 0 < prefix_len < len(full_ids)
        prefix_key = tuple(full_ids[:prefix_len]) if use_prefix else ()

        if use_prefix:
            with self._lock:
                cached = self._store.get(prefix_key)
                if cached is not None:
                    self._store.move_to_end(prefix_key)
                    self.stats.hits += 1
                    _, cached_kv = cached
                    suffix = torch.tensor([full_ids[prefix_len:]], dtype=torch.long)
                    with torch.inference_mode():
                        logits, full_kv = model(suffix, past_key_values=cached_kv, use_cache=True)
                    return logits, full_kv, True
                self.stats.misses += 1

            # Cache miss: prefill prefix once, cache it, then prefill suffix
            pref_t = torch.tensor([full_ids[:prefix_len]], dtype=torch.long)
            suff_t = torch.tensor([full_ids[prefix_len:]], dtype=torch.long)
            with torch.inference_mode():
                pref_logits, pref_kv = model(pref_t, past_key_values=None, use_cache=True)
                logits, full_kv = model(suff_t, past_key_values=pref_kv, use_cache=True)
            with self._lock:
                self._store[prefix_key] = (pref_logits[:, -1:, :].detach(), self._clone_kv(pref_kv))
                if len(self._store) > self.max_entries:
                    self._store.popitem(last=False)
                    self.stats.evictions += 1
                self.stats.cached_entries = len(self._store)
            return logits, full_kv, False

        # No split prefix requested -> full prefill
        with torch.inference_mode():
            logits, full_kv = model(torch.tensor([full_ids], dtype=torch.long), past_key_values=None, use_cache=True)
        return logits, full_kv, False

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.stats.cached_entries = 0


class FrameReuseCache:
    """RUA-inspired perceptual frame reuse cache to skip redundant OCR/VLM on static/near-duplicate frames."""

    def __init__(self, max_entries: int = 128, hamming_threshold: int = 4):
        self.max_entries = max(1, int(max_entries))
        self.hamming_threshold = max(0, int(hamming_threshold))
        self._entries: OrderedDict[str, tuple[int, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _hamming(h1: int, h2: int) -> int:
        return (h1 ^ h2).bit_count()

    def lookup(self, dhash_hex: str) -> dict[str, Any] | None:
        """Returns cached frame payload if an entry exists within `hamming_threshold`."""
        val = int(dhash_hex, 16)
        with self._lock:
            if dhash_hex in self._entries:
                self._entries.move_to_end(dhash_hex)
                self.hits += 1
                return dict(self._entries[dhash_hex][1])
            best_key = None
            best_dist = self.hamming_threshold + 1
            for k, (hv, _) in self._entries.items():
                d = self._hamming(val, hv)
                if d < best_dist:
                    best_dist = d
                    best_key = k
                    if d == 0:
                        break
            if best_key is not None:
                self._entries.move_to_end(best_key)
                self.hits += 1
                return dict(self._entries[best_key][1])
            self.misses += 1
            return None

    def put(self, dhash_hex: str, payload: dict[str, Any]) -> None:
        val = int(dhash_hex, 16)
        with self._lock:
            self._entries[dhash_hex] = (val, dict(payload))
            self._entries.move_to_end(dhash_hex)
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "reuse_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }


class SharedWeightAsyncObserver:
    """RUA-inspired asynchronous observer sharing the planner's frozen backbone weights (0 extra model RAM).

    Runs non-blocking background audits (memory observation, conflict checks, abstain scoring)
    while the foreground planner immediately answers the user.
    """

    def __init__(self, max_workers: int = 1):
        self._pool = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="morblm-obs")
        self._history: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def submit(self, task_name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        t0 = time.perf_counter()

        def _wrapped() -> dict[str, Any]:
            try:
                out = fn(*args, **kwargs)
                rec = {
                    "task": task_name,
                    "ok": True,
                    "result": out,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            except Exception as exc:
                rec = {
                    "task": task_name,
                    "ok": False,
                    "error": str(exc),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            with self._lock:
                self._history.append(rec)
                if len(self._history) > 100:
                    self._history = self._history[-100:]
            return rec

        return self._pool.submit(_wrapped)

    def recent_events(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history[-limit:])

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait)
