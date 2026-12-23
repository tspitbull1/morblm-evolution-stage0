"""Thread-Safe Lazy-Loading Plugin Registry for MorbLM v2.0 Organs.

Designed for 32GB CPU-only ``Fasolka`` RAM hygiene:
  - Lazy-loads heavyweight organs (``zsu_statutes``, ``documents``, ``vision``,
    ``video``, ``ukrainian``, ``translate``, etc.) only on first access.
  - Thread-safe via ``threading.RLock`` with deterministic load accounting.
  - Tracks load state, RAM delta via ``resource.getrusage``, load latency,
    usage count, and ``last_used`` timestamp.
  - Supports explicit ``unload(name)`` and automatic ``unload_idle(max_idle_sec)``
    with optional custom unloader callbacks and ``gc.collect()``.
"""

from __future__ import annotations

import gc
import importlib
import resource
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


def _process_maxrss_mb() -> float:
    """Returns process peak RSS in MiB via ``resource.getrusage``."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    # On Linux ru_maxrss is reported in KiB
    return float(rss) / 1024.0


def _process_current_rss_mb() -> float:
    """Reads live ``VmRSS`` in MiB on Linux, falling back to ``ru_maxrss``."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    return _process_maxrss_mb()


@dataclass
class PluginStatus:
    """Lifecycle and resource telemetry for a registered MorbLM v2.0 organ plugin."""

    name: str
    state: str = "unloaded"  # "unloaded" | "loaded" | "error"
    category: str = "organ"
    description: str = ""
    loaded_at: float | None = None
    last_used: float | None = None
    load_time_ms: float = 0.0
    ram_delta_mb: float = 0.0
    use_count: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _PluginRecord:
    status: PluginStatus
    loader: Callable[[], Any]
    unloader: Callable[[Any], None] | None = None
    instance: Any = None


class PluginRegistry:
    """Thread-safe lazy-loading organ registry with idle eviction for 32GB CPU hosts."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        memory_budget_mb: float = 24576.0,
    ):
        self._lock = threading.RLock()
        self._clock = clock if clock is not None else time.time
        self.memory_budget_mb = float(memory_budget_mb)
        self._records: dict[str, _PluginRecord] = {}

    def register(
        self,
        name: str,
        loader: Callable[[], Any],
        *,
        unloader: Callable[[Any], None] | None = None,
        description: str = "",
        category: str = "organ",
        replace: bool = False,
    ) -> PluginStatus:
        """Registers a lazy plugin factory without loading it."""
        if not name or not isinstance(name, str):
            raise ValueError("Plugin name must be a non-empty string")
        if not callable(loader):
            raise TypeError(f"Plugin loader for '{name}' must be callable")

        with self._lock:
            if name in self._records and not replace:
                raise ValueError(f"Plugin '{name}' is already registered (pass replace=True to overwrite)")
            if name in self._records and self._records[name].instance is not None:
                self.unload(name)
            st = PluginStatus(name=name, state="unloaded", category=category, description=description)
            self._records[name] = _PluginRecord(status=st, loader=loader, unloader=unloader, instance=None)
            return PluginStatus(**asdict(st))

    def unregister(self, name: str) -> bool:
        """Unloads (if active) and removes a plugin from the registry."""
        with self._lock:
            if name not in self._records:
                return False
            self.unload(name)
            del self._records[name]
            return True

    def list_plugins(self) -> list[str]:
        with self._lock:
            return list(self._records.keys())

    def is_loaded(self, name: str) -> bool:
        with self._lock:
            rec = self._records.get(name)
            return rec is not None and rec.status.state == "loaded" and rec.instance is not None

    def get(self, name: str) -> Any:
        """Returns the plugin instance, lazily loading it on first use (thread-safe)."""
        with self._lock:
            if name not in self._records:
                raise KeyError(f"Unknown plugin '{name}'. Registered: {sorted(self._records.keys())}")
            rec = self._records[name]
            now = float(self._clock())

            if rec.status.state == "loaded" and rec.instance is not None:
                rec.status.last_used = now
                rec.status.use_count += 1
                return rec.instance

            # Lazy load while measuring rusage peak RSS & current RSS delta
            maxrss_before = _process_maxrss_mb()
            cur_rss_before = _process_current_rss_mb()
            t0 = time.perf_counter()
            try:
                instance = rec.loader()
            except Exception as exc:
                rec.instance = None
                rec.status.state = "error"
                rec.status.error = f"{type(exc).__name__}: {exc}"
                rec.status.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                raise

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            maxrss_after = _process_maxrss_mb()
            cur_rss_after = _process_current_rss_mb()

            # Prefer non-negative rusage delta; fall back to live VmRSS delta if peak already exceeded
            rusage_delta = max(0.0, maxrss_after - maxrss_before)
            live_delta = max(0.0, cur_rss_after - cur_rss_before)
            ram_delta = max(rusage_delta, live_delta)

            rec.instance = instance
            rec.status.state = "loaded"
            rec.status.loaded_at = now
            rec.status.last_used = now
            rec.status.load_time_ms = round(elapsed_ms, 3)
            rec.status.ram_delta_mb = round(ram_delta, 3)
            rec.status.use_count += 1
            rec.status.error = None
            return instance

    def unload(self, name: str, *, run_gc: bool = True) -> bool:
        """Unloads a loaded plugin, releases references, and runs garbage collection."""
        with self._lock:
            rec = self._records.get(name)
            if rec is None or rec.instance is None:
                return False

            inst = rec.instance
            rec.instance = None
            try:
                if rec.unloader is not None:
                    rec.unloader(inst)
                elif hasattr(inst, "unload") and callable(inst.unload):
                    inst.unload()
                elif hasattr(inst, "close") and callable(inst.close):
                    inst.close()
            finally:
                del inst
                rec.status.state = "unloaded"
                rec.status.loaded_at = None
                rec.status.ram_delta_mb = 0.0
                if run_gc:
                    gc.collect()
            return True

    def unload_idle(self, max_idle_sec: float = 300.0) -> list[str]:
        """Unloads all loaded plugins that have been idle for at least ``max_idle_sec`` seconds."""
        if max_idle_sec < 0:
            raise ValueError(f"max_idle_sec must be >= 0, got {max_idle_sec}")
        unloaded: list[str] = []
        with self._lock:
            now = float(self._clock())
            candidates = [
                name
                for name, rec in self._records.items()
                if rec.status.state == "loaded"
                and rec.instance is not None
                and rec.status.last_used is not None
                and (now - rec.status.last_used) >= max_idle_sec
            ]
            for name in candidates:
                if self.unload(name, run_gc=False):
                    unloaded.append(name)
            if unloaded:
                gc.collect()
        return unloaded

    def unload_all(self) -> list[str]:
        """Unloads every currently loaded plugin."""
        unloaded: list[str] = []
        with self._lock:
            for name in list(self._records.keys()):
                if self.unload(name, run_gc=False):
                    unloaded.append(name)
            if unloaded:
                gc.collect()
        return unloaded

    def status(self, name: str | None = None) -> PluginStatus | dict[str, PluginStatus]:
        """Returns a snapshot of one plugin's ``PluginStatus`` or all plugins."""
        with self._lock:
            if name is not None:
                if name not in self._records:
                    raise KeyError(f"Unknown plugin '{name}'")
                return PluginStatus(**asdict(self._records[name].status))
            return {k: PluginStatus(**asdict(v.status)) for k, v in self._records.items()}

    def summary(self) -> dict[str, Any]:
        """Returns a JSON-serializable overview of registry state and process RAM hygiene."""
        with self._lock:
            states = {"loaded": 0, "unloaded": 0, "error": 0}
            plugins_dict: dict[str, dict[str, Any]] = {}
            for name, rec in self._records.items():
                states[rec.status.state] = states.get(rec.status.state, 0) + 1
                plugins_dict[name] = rec.status.to_dict()
            cur_rss = round(_process_current_rss_mb(), 2)
            peak_rss = round(_process_maxrss_mb(), 2)
            return {
                "total_plugins": len(self._records),
                "counts": states,
                "process_rss_mb": cur_rss,
                "process_peak_rss_mb": peak_rss,
                "memory_budget_mb": self.memory_budget_mb,
                "within_budget": cur_rss <= self.memory_budget_mb,
                "plugins": plugins_dict,
            }


def _lazy_module_loader(module_path: str, attr_name: str | None = None) -> Callable[[], Any]:
    def _load() -> Any:
        mod = importlib.import_module(module_path)
        if attr_name is None:
            return mod
        obj = getattr(mod, attr_name)
        return obj() if callable(obj) else obj

    return _load


def register_morblm_v2_defaults(registry: PluginRegistry | None = None) -> PluginRegistry:
    """Populates a ``PluginRegistry`` with standard lazy MorbLM v2.0 organ factories."""
    reg = registry if registry is not None else PluginRegistry()
    defaults = [
        (
            "zsu_statutes",
            "morblm.statutes",
            None,
            "ZSU Statutes exact-citation FTS5 + legal organ",
            "knowledge",
        ),
        (
            "documents",
            "morblm.documents",
            None,
            "Offline PDF/DOCX/XLSX/TXT document parser & RAG organ",
            "documents",
        ),
        (
            "vision",
            "morblm.vision",
            None,
            "Photo analysis, OPSEC EXIF editing, OCR & VLM organ",
            "multimodal",
        ),
        (
            "video",
            "morblm.video",
            None,
            "Offline keyframe, scene detection, audio ASR & timeline organ",
            "multimodal",
        ),
        (
            "ukrainian",
            "morblm.ukrainian",
            None,
            "Ukrainian morphology, orthography & punctuation normalization organ",
            "language",
        ),
        (
            "translate",
            "morblm.translate",
            None,
            "Offline NLLB-200 INT8 translation organ (uk/en/etc.)",
            "language",
        ),
    ]
    for name, mod_path, attr_name, desc, cat in defaults:
        if name not in reg.list_plugins():
            reg.register(
                name,
                _lazy_module_loader(mod_path, attr_name),
                description=desc,
                category=cat,
            )
    return reg


__all__ = [
    "PluginStatus",
    "PluginRegistry",
    "register_morblm_v2_defaults",
]
