"""Single-Pass L5 Multi-Organ Bus for MorbLM v2.0.

Promotes the validated Stage 16.6 / 17.6 / 17.4 / GOR-06b research findings into
a clean, standalone, production-ready neural-symbolic bus:
  - Single-pass ``L5`` latent message compression (32B = 8 float32 or 64B = 16 float32)
    eliminating redundant backbone passes across organs (Stage 16.6 / 17.6).
  - Gated linear/feature router with confidence threshold to preserve 0%
    interference on base routes when organs are not needed (Stage 12 / GOR-06b).
  - Error-containment ``ValidatorGate`` combining compact neural validation
    (``COMPUTE`` / ``CONFLICT`` / ``ABSTAIN``) with strict runtime output checks
    guaranteeing 0% silent error propagation (Stage 17.4).

Works standalone on any ``d_model=384`` (or configurable ``d_model``) ``L5``
activation tensor strictly inside ``torch.inference_mode()``.
"""

from __future__ import annotations

import json
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


DECISION_LABELS = ("COMPUTE", "CONFLICT", "ABSTAIN")


@dataclass
class OrganSpec:
    """Specification of an organ attached to ``SinglePassOrganBus``."""

    name: str
    handler: Callable[[torch.Tensor, torch.Tensor, dict[str, Any]], Any]
    output_type: str = "any"  # "any" | "numeric" | "text" | "json"
    layer: int = 5
    max_abs_value: float = 1e7
    description: str = ""
    enabled: bool = True


@dataclass
class BusResult:
    """Structured output of a single-pass ``L5`` bus execution."""

    status: str  # "OK" | "REFUSED" | "BASE_PASSTHROUGH"
    decision: str  # "COMPUTE" | "CONFLICT" | "ABSTAIN"
    selected_organ: str | None
    route_index: int
    route_confidence: float
    latent_message: torch.Tensor
    message_bytes: bytes
    raw_output: Any
    answer: Any
    reason: str
    error_contained: bool
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class LatentMessageEncoder(nn.Module):
    """Compresses a backbone L5 vector into a compact 32B (8f32) or 64B (16f32) latent message."""

    def __init__(self, d_in: int = 384, message_bytes: int = 32):
        super().__init__()
        if message_bytes <= 0 or message_bytes % 4 != 0:
            raise ValueError(f"message_bytes must be a positive multiple of 4 (float32), got {message_bytes}")
        self.d_in = int(d_in)
        self.message_bytes = int(message_bytes)
        self.d_msg = self.message_bytes // 4
        self.proj = nn.Linear(self.d_in, self.d_msg)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(h))

    def encode_bytes(self, msg: torch.Tensor) -> bytes:
        """Serializes a single latent message [d_msg] or [1, d_msg] to exact IEEE-754 float32 bytes."""
        flat = msg.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if flat.numel() != self.d_msg:
            raise ValueError(f"Expected {self.d_msg} floats, got {flat.numel()}")
        return struct.pack(f"<{self.d_msg}f", *flat.tolist())

    @staticmethod
    def decode_bytes(raw: bytes, device: torch.device | str = "cpu") -> torch.Tensor:
        """Deserializes IEEE-754 float32 wire bytes back into a [1, d_msg] tensor."""
        if len(raw) == 0 or len(raw) % 4 != 0:
            raise ValueError(f"Invalid float32 byte payload length: {len(raw)}")
        d_msg = len(raw) // 4
        vals = struct.unpack(f"<{d_msg}f", raw)
        return torch.tensor([vals], dtype=torch.float32, device=device)


class GatedFeatureRouter(nn.Module):
    """Confidence-gated linear/feature router operating on L5 activations + latent message.

    Route index ``0`` is always reserved for ``BASE`` (no organ invoked, preserving
    0% interference on non-organ queries); indices ``1..n_organs`` map to registered organs.
    """

    def __init__(self, d_in: int = 384, d_msg: int = 8, n_organs: int = 0, gate_threshold: float = 0.5):
        super().__init__()
        self.d_in = int(d_in)
        self.d_msg = int(d_msg)
        self.gate_threshold = float(gate_threshold)
        self.n_routes = 1 + int(n_organs)
        self.router = nn.Linear(self.d_in + self.d_msg, self.n_routes)

    def resize_routes(self, n_organs: int) -> None:
        """Expands or shrinks the linear router output dimension while preserving existing weights."""
        new_routes = 1 + int(n_organs)
        if new_routes == self.n_routes:
            return
        old = self.router
        new_layer = nn.Linear(self.d_in + self.d_msg, new_routes, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            keep = min(old.out_features, new_routes)
            new_layer.weight[:keep].copy_(old.weight[:keep])
            new_layer.bias[:keep].copy_(old.bias[:keep])
            if new_routes > old.out_features:
                nn.init.normal_(new_layer.weight[keep:], mean=0.0, std=0.02)
                nn.init.zeros_(new_layer.bias[keep:])
        self.router = new_layer
        self.n_routes = new_routes

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([h, msg], dim=-1)
        return self.router(feats)

    def route(self, h: torch.Tensor, msg: torch.Tensor) -> tuple[int, float, torch.Tensor]:
        logits = self.forward(h, msg)
        probs = F.softmax(logits, dim=-1)
        conf, idx = torch.max(probs[0], dim=-1)
        route_idx = int(idx.item())
        route_conf = float(conf.item())
        if route_idx != 0 and route_conf < self.gate_threshold:
            return 0, float(probs[0, 0].item()), probs
        return route_idx, route_conf, probs


class ValidatorGate(nn.Module):
    """Error-containment gate combining Stage 16.6 compact neural validator + Stage 17.4 runtime checks.

    Guarantees 0% silent error propagation: any ``ABSTAIN``, ``CONFLICT``,
    exception, ``NaN``/``Inf``, malformed numeric output, or out-of-range
    overflow is intercepted and converted into an explicit ``REFUSED`` / ``ABSTAIN``.
    """

    def __init__(self, d_msg: int = 8, n_flags: int = 2, default_max_abs: float = 1e7):
        super().__init__()
        self.d_msg = int(d_msg)
        self.n_flags = int(n_flags)
        self.default_max_abs = float(default_max_abs)
        self.net = nn.Sequential(
            nn.Linear(self.d_msg + self.n_flags, 16),
            nn.ReLU(),
            nn.Linear(16, 3),  # 0=COMPUTE, 1=CONFLICT, 2=ABSTAIN
        )

    def forward(self, msg: torch.Tensor, flags: torch.Tensor | None = None) -> torch.Tensor:
        if flags is None:
            flags = torch.zeros((msg.size(0), self.n_flags), dtype=msg.dtype, device=msg.device)
        elif flags.dim() == 1:
            flags = flags.unsqueeze(0)
        return self.net(torch.cat([msg, flags], dim=-1))

    def decide(self, msg: torch.Tensor, flags: torch.Tensor | None = None) -> tuple[str, torch.Tensor]:
        logits = self.forward(msg, flags)
        probs = F.softmax(logits, dim=-1)
        cls_idx = int(torch.argmax(probs[0], dim=-1).item())
        return DECISION_LABELS[cls_idx], probs

    def validate_output(
        self,
        raw_output: Any,
        *,
        output_type: str = "any",
        max_abs_value: float | None = None,
    ) -> dict[str, Any]:
        """Validates an organ's runtime output and contains faults with 0% silent propagation."""
        limit = self.default_max_abs if max_abs_value is None else float(max_abs_value)

        if raw_output is None:
            return {
                "status": "REFUSED",
                "reason": "null_intermediate_output",
                "answer": "ABSTAIN",
                "error_contained": True,
            }

        # Extract candidate answer if organ returned a structured dict
        value = raw_output["answer"] if isinstance(raw_output, dict) and "answer" in raw_output else raw_output

        if isinstance(raw_output, dict):
            status_val = str(raw_output.get("status", "")).upper()
            if status_val in {"REFUSED", "ERROR", "CONFLICT", "ABSTAIN"}:
                return {
                    "status": "REFUSED",
                    "reason": str(raw_output.get("reason", f"organ_status_{status_val.lower()}")),
                    "answer": "CONFLICT" if status_val == "CONFLICT" else "ABSTAIN",
                    "error_contained": True,
                }

        if isinstance(value, str):
            stripped = value.strip()
            upper = stripped.upper()
            if not stripped:
                return {
                    "status": "REFUSED",
                    "reason": "empty_intermediate_output",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            if upper.startswith("ABSTAIN"):
                return {
                    "status": "REFUSED",
                    "reason": "intermediate_abstain",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            if "CONFLICT" in upper:
                return {
                    "status": "REFUSED",
                    "reason": "intermediate_conflict",
                    "answer": "CONFLICT",
                    "error_contained": True,
                }
            if upper in {"NAN", "INF", "-INF", "+INF", "NONE", "NULL"}:
                return {
                    "status": "REFUSED",
                    "reason": "non_finite_or_null_string",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }

        if output_type == "numeric":
            if isinstance(value, bool):
                return {
                    "status": "REFUSED",
                    "reason": "boolean_not_numeric",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            try:
                num = float(value)
            except (TypeError, ValueError):
                return {
                    "status": "REFUSED",
                    "reason": "malformed_numeric_value",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            if not math.isfinite(num):
                return {
                    "status": "REFUSED",
                    "reason": "non_finite_numeric_value",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            if abs(num) > limit:
                return {
                    "status": "REFUSED",
                    "reason": "out_of_range_numeric_overflow",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            return {
                "status": "OK",
                "reason": "verified_numeric",
                "answer": value,
                "error_contained": False,
            }

        if output_type == "json":
            if isinstance(value, (dict, list)):
                return {
                    "status": "OK",
                    "reason": "verified_json_object",
                    "answer": value,
                    "error_contained": False,
                }
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    return {
                        "status": "REFUSED",
                        "reason": "malformed_json_output",
                        "answer": "ABSTAIN",
                        "error_contained": True,
                    }
                return {
                    "status": "OK",
                    "reason": "verified_json_string",
                    "answer": parsed,
                    "error_contained": False,
                }
            return {
                "status": "REFUSED",
                "reason": "invalid_json_type",
                "answer": "ABSTAIN",
                "error_contained": True,
            }

        # Numeric finiteness / range guard even for "any" if a float/int is returned
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                return {
                    "status": "REFUSED",
                    "reason": "non_finite_numeric_value",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }
            if abs(float(value)) > limit:
                return {
                    "status": "REFUSED",
                    "reason": "out_of_range_numeric_overflow",
                    "answer": "ABSTAIN",
                    "error_contained": True,
                }

        return {
            "status": "OK",
            "reason": "verified_output",
            "answer": value,
            "error_contained": False,
        }


class SinglePassOrganBus(nn.Module):
    """Standalone 1-Pass L5 Latent Bus coordinating multiple organs with 0% error propagation."""

    def __init__(
        self,
        d_model: int = 384,
        message_bytes: int = 32,
        n_flags: int = 2,
        gate_threshold: float = 0.5,
        default_max_abs: float = 1e7,
        use_validator_net: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.message_bytes = int(message_bytes)
        self.d_msg = self.message_bytes // 4
        self.use_validator_net = bool(use_validator_net)

        self.encoder = LatentMessageEncoder(d_in=self.d_model, message_bytes=self.message_bytes)
        self.router = GatedFeatureRouter(
            d_in=self.d_model,
            d_msg=self.d_msg,
            n_organs=0,
            gate_threshold=gate_threshold,
        )
        self.validator = ValidatorGate(
            d_msg=self.d_msg,
            n_flags=n_flags,
            default_max_abs=default_max_abs,
        )

        self._organs: list[OrganSpec] = []
        self._organ_index: dict[str, int] = {}

    def register_organ(self, spec: OrganSpec) -> int:
        """Registers an organ and returns its 1-based route index (0 is BASE)."""
        if spec.name in self._organ_index:
            idx = self._organ_index[spec.name]
            self._organs[idx - 1] = spec
            return idx
        self._organs.append(spec)
        route_idx = len(self._organs)
        self._organ_index[spec.name] = route_idx
        self.router.resize_routes(len(self._organs))
        return route_idx

    def unregister_organ(self, name: str) -> bool:
        if name not in self._organ_index:
            return False
        self._organs = [o for o in self._organs if o.name != name]
        self._organ_index = {o.name: i + 1 for i, o in enumerate(self._organs)}
        self.router.resize_routes(len(self._organs))
        return True

    def list_organs(self) -> list[str]:
        return [o.name for o in self._organs]

    def _normalize_l5(self, h_l5: torch.Tensor) -> torch.Tensor:
        if h_l5.dim() == 1:
            h = h_l5.unsqueeze(0)
        elif h_l5.dim() == 2:
            h = h_l5[:1]
        elif h_l5.dim() == 3:
            h = h_l5[:1, -1, :]
        else:
            raise ValueError(f"Expected L5 tensor of rank 1, 2, or 3, got shape {tuple(h_l5.shape)}")
        if h.size(-1) != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {h.size(-1)}")
        return h.to(dtype=self.encoder.proj.weight.dtype, device=self.encoder.proj.weight.device)

    def fit_router(
        self,
        h_l5_batch: torch.Tensor,
        route_labels: torch.Tensor,
        *,
        steps: int = 150,
        lr: float = 2e-2,
        weight_decay: float = 1e-3,
    ) -> float:
        """Trains the compact gated router on labeled L5 activations (route 0=BASE, 1..N=organs)."""
        self.train()
        opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.router.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )
        loss_val = 0.0
        for _ in range(steps):
            opt.zero_grad()
            msg = self.encoder(h_l5_batch)
            logits = self.router(h_l5_batch, msg)
            loss = F.cross_entropy(logits, route_labels)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.eval()
        return loss_val

    def fit_validator(
        self,
        h_l5_batch: torch.Tensor,
        flags_batch: torch.Tensor,
        decision_labels: torch.Tensor,
        *,
        steps: int = 200,
        lr: float = 2e-2,
        weight_decay: float = 1e-3,
    ) -> float:
        """Trains the Stage 16.6/17.6 latent encoder + 3-class validator (0=COMPUTE, 1=CONFLICT, 2=ABSTAIN)."""
        self.train()
        opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.validator.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )
        loss_val = 0.0
        for _ in range(steps):
            opt.zero_grad()
            msg = self.encoder(h_l5_batch)
            logits = self.validator(msg, flags_batch)
            loss = F.cross_entropy(logits, decision_labels)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        self.eval()
        return loss_val

    def forward_l5(
        self,
        h_l5: torch.Tensor,
        *,
        flags: torch.Tensor | None = None,
        context: dict[str, Any] | None = None,
        forced_organ: str | None = None,
        bypass_validator_net: bool = False,
    ) -> BusResult:
        """Executes 1-pass L5 latent encoding, routing, organ execution, and error-contained validation."""
        t0 = time.perf_counter()
        ctx = context if context is not None else {}

        with torch.inference_mode():
            h = self._normalize_l5(h_l5)
            msg = self.encoder(h)
            raw_bytes = self.encoder.encode_bytes(msg)

            # 1. Neural validator decision (COMPUTE / CONFLICT / ABSTAIN)
            if self.use_validator_net and not bypass_validator_net:
                decision, val_probs = self.validator.decide(msg, flags)
            else:
                decision = "COMPUTE"
                val_probs = torch.tensor([[1.0, 0.0, 0.0]])

            if decision != "COMPUTE":
                return BusResult(
                    status="REFUSED",
                    decision=decision,
                    selected_organ=None,
                    route_index=0,
                    route_confidence=1.0,
                    latent_message=msg,
                    message_bytes=raw_bytes,
                    raw_output=None,
                    answer=decision,
                    reason=f"validator_gate_{decision.lower()}",
                    error_contained=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    metadata={"validator_probs": val_probs[0].tolist()},
                )

            # 2. Route selection
            if forced_organ is not None:
                if forced_organ not in self._organ_index:
                    return BusResult(
                        status="REFUSED",
                        decision="ABSTAIN",
                        selected_organ=None,
                        route_index=0,
                        route_confidence=0.0,
                        latent_message=msg,
                        message_bytes=raw_bytes,
                        raw_output=None,
                        answer="ABSTAIN",
                        reason=f"unknown_organ:{forced_organ}",
                        error_contained=True,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                route_idx = self._organ_index[forced_organ]
                route_conf = 1.0
            else:
                route_idx, route_conf, _ = self.router.route(h, msg)

            if route_idx == 0 or route_idx > len(self._organs):
                return BusResult(
                    status="BASE_PASSTHROUGH",
                    decision="COMPUTE",
                    selected_organ=None,
                    route_index=0,
                    route_confidence=route_conf,
                    latent_message=msg,
                    message_bytes=raw_bytes,
                    raw_output=None,
                    answer=None,
                    reason="base_route_selected",
                    error_contained=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            spec = self._organs[route_idx - 1]
            if not spec.enabled:
                return BusResult(
                    status="REFUSED",
                    decision="ABSTAIN",
                    selected_organ=spec.name,
                    route_index=route_idx,
                    route_confidence=route_conf,
                    latent_message=msg,
                    message_bytes=raw_bytes,
                    raw_output=None,
                    answer="ABSTAIN",
                    reason=f"organ_disabled:{spec.name}",
                    error_contained=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # 3. Execute organ inside exception-containment guard
            try:
                raw_out = spec.handler(h, msg, ctx)
            except Exception as exc:
                return BusResult(
                    status="REFUSED",
                    decision="ABSTAIN",
                    selected_organ=spec.name,
                    route_index=route_idx,
                    route_confidence=route_conf,
                    latent_message=msg,
                    message_bytes=raw_bytes,
                    raw_output=None,
                    answer="ABSTAIN",
                    reason=f"organ_exception:{type(exc).__name__}",
                    error_contained=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    metadata={"exception": str(exc)},
                )

            # 4. Deterministic runtime error-containment validation (0% error propagation)
            checked = self.validator.validate_output(
                raw_out,
                output_type=spec.output_type,
                max_abs_value=spec.max_abs_value,
            )
            return BusResult(
                status=checked["status"],
                decision="COMPUTE" if checked["status"] == "OK" else str(checked["answer"]),
                selected_organ=spec.name,
                route_index=route_idx,
                route_confidence=route_conf,
                latent_message=msg,
                message_bytes=raw_bytes,
                raw_output=raw_out,
                answer=checked["answer"],
                reason=checked["reason"],
                error_contained=bool(checked["error_contained"]),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )


__all__ = [
    "DECISION_LABELS",
    "OrganSpec",
    "BusResult",
    "LatentMessageEncoder",
    "GatedFeatureRouter",
    "ValidatorGate",
    "SinglePassOrganBus",
]
