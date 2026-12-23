"""MorbLM-B v1.0 — Next-Generation Transformer Architecture (2025-2026).

Completely separate from the frozen 10.35M ``GuppyLM`` / ``MorbLM-A`` backbone
in ``models/guppy/model.py`` (0% shared weights; frozen baseline untouched).

Architectural features:
  - RMSNorm + per-head QK-Norm (training stability at scale)
  - Hybrid Local Sliding-Window + Global Attention (Gemma-3 / Lapa style:
    ``sliding_window=4096``, ``global_attn_every=4``)
  - RoPE + YaRN context length scaling (default ``32768`` / 32K, scalable to
    ``131072`` / 128K via ``yarn_scale``)
  - Grouped-Query Attention (GQA: ``n_heads``, ``n_kv_heads``) with exact
    KV-cache supporting both single-token decoding and multi-token chunked
    verification (for speculative decoding)
  - SwiGLU FFN with MatFormer configurable sub-width slicing
    (``active_ffn_ratio`` in ``(0, 1]`` at inference without reloading weights)
  - Multi-Token Prediction (MTP) lightweight auxiliary heads (``mtp_heads=2``)
  - Optional BitLinear QAT (``use_bitlinear_qat=True``) implementing BitNet
    b1.58 absmean ternary STE ``{-1, 0, +1}`` strictly for QAT training
    (per GEO-10 negative finding: post-training ternary quantization destroys
    frozen FP32 decision boundaries and Procrustes geometry)
  - ``extend_learned_pos_emb(model, new_max_seq_len)`` helper for smooth
    in-memory linear interpolation of learned positional embeddings without
    mutating disk checkpoints.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MorbV2Config:
    """Configuration for MorbLM-B v1.0."""

    vocab_size: int = 32768
    max_seq_len: int = 32768
    original_max_seq_len: int = 32768
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden: int = 1536
    rms_norm_eps: float = 1e-6
    use_qk_norm: bool = True

    # RoPE + YaRN scaling (supports 32K default -> 128K with yarn_scale=4.0)
    rope_theta: float = 500000.0
    rope_local_theta: float = 10000.0
    yarn_scale: float = 1.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    yarn_mscale: float = 1.0

    # Hybrid local sliding-window + global attention (Gemma-3 / Lapa style)
    sliding_window: int | None = 4096
    global_attn_every: int = 4

    # MatFormer elastic FFN sub-width ratio in (0, 1]
    active_ffn_ratio: float = 1.0

    # Multi-Token Prediction auxiliary heads (0 disables MTP)
    mtp_heads: int = 2

    # BitNet b1.58 ternary QAT (STRICTLY for QAT training, NEVER PTQ per GEO-10)
    use_bitlinear_qat: bool = False

    tie_embeddings: bool = True
    dropout: float = 0.0
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if not (0.0 < self.active_ffn_ratio <= 1.0):
            raise ValueError(f"active_ffn_ratio must be in (0, 1], got {self.active_ffn_ratio}")
        if self.yarn_scale < 1.0:
            raise ValueError(f"yarn_scale must be >= 1.0, got {self.yarn_scale}")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive or None, got {self.sliding_window}")
        if self.mtp_heads < 0:
            raise ValueError(f"mtp_heads must be >= 0, got {self.mtp_heads}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def is_global_layer(self, layer_idx: int) -> bool:
        """Returns True if layer_idx uses global attention rather than local sliding-window."""
        if self.sliding_window is None or self.global_attn_every <= 1:
            return True
        return ((layer_idx + 1) % self.global_attn_every) == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in float32 for numerical stability)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * inv_rms).to(x.dtype)
        return out * self.weight


class BitLinearQAT(nn.Linear):
    """BitNet b1.58 Absmean Ternary Quantization-Aware Training (QAT) Linear Layer.

    Implements ternary weight quantization ``{-1, 0, +1}`` scaled by absmean
    ``gamma = mean(|W|)`` and per-token absmax INT8 activation quantization
    ``[-127, 127]``, both using Straight-Through Estimators (STE) for gradients.

    WARNING (GEO-10 Quantization Geometry Finding):
      Stage 25 / GEO-10 proved that naive Post-Training Quantization (PTQ) to
      ternary breaks frozen FP32 decision boundaries (MEM-10 / ASG-04) and
      collapses hidden-state CKA / Procrustes geometry. Use ``BitLinearQAT``
      STRICTLY during Quantization-Aware Training (from-scratch pretraining or
      QAT fine-tuning) — NEVER drop it onto frozen FP32 checkpoints as PTQ.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        eps: float = 1e-5,
        quantize_activations: bool = True,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.eps = eps
        self.quantize_activations = quantize_activations

    @staticmethod
    def quantize_weights_ste(w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Absmean ternary {-1, 0, +1} quantization with Straight-Through Estimator."""
        gamma = w.abs().mean().clamp_min(eps)
        w_q = torch.clamp(torch.round(w / gamma), -1.0, 1.0) * gamma
        return w + (w_q - w).detach()

    @staticmethod
    def quantize_activations_ste(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Per-token absmax INT8 [-127, 127] activation quantization with STE."""
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / 127.0
        x_q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
        return x + (x_q - x).detach()

    def ternary_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns discrete ternary {-1, 0, +1} weight tensor and scalar absmean gamma."""
        with torch.no_grad():
            gamma = self.weight.abs().mean().clamp_min(self.eps)
            w_tern = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0).to(torch.int8)
        return w_tern, gamma

    def forward_sliced(
        self,
        x: torch.Tensor,
        out_end: int | None = None,
        in_end: int | None = None,
    ) -> torch.Tensor:
        """Supports MatFormer sub-width slicing without copying/reloading weights."""
        w = self.weight[:out_end, :in_end]
        b = self.bias[:out_end] if self.bias is not None else None
        x_in = self.quantize_activations_ste(x, self.eps) if self.quantize_activations else x
        w_q = self.quantize_weights_ste(w, self.eps)
        return F.linear(x_in, w_q, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.quantize_activations_ste(x, self.eps) if self.quantize_activations else x
        w_q = self.quantize_weights_ste(self.weight, self.eps)
        return F.linear(x_in, w_q, self.bias)


def _make_linear(in_features: int, out_features: int, use_bitlinear_qat: bool, bias: bool = False) -> nn.Linear:
    if use_bitlinear_qat:
        return BitLinearQAT(in_features, out_features, bias=bias)
    return nn.Linear(in_features, out_features, bias=bias)


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))


def _yarn_find_correction_range(
    beta_fast: float,
    beta_slow: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(beta_fast, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(beta_slow, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low: int, high: int, dim: int, device: torch.device | None = None) -> torch.Tensor:
    if low == high:
        high = low + 1
    linear = (torch.arange(dim, dtype=torch.float32, device=device) - low) / float(high - low)
    return torch.clamp(linear, 0.0, 1.0)


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with YaRN NTK-by-parts context scaling.

    Caches cos/sin lazily up to the observed sequence length so configs with
    ``max_seq_len=32768`` or ``131072`` initialize instantaneously with minimal
    memory overhead on CPU.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 32768,
        base: float = 500000.0,
        yarn_scale: float = 1.0,
        original_max_seq_len: int = 32768,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = float(base)
        self.yarn_scale = float(yarn_scale)
        self.original_max_seq_len = int(original_max_seq_len)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self.attention_scaling = _yarn_get_mscale(self.yarn_scale, mscale)

        inv_freq = self._compute_inv_freq()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._cached_len = 0

    def _compute_inv_freq(self) -> torch.Tensor:
        half_dim = self.head_dim // 2
        pos_freqs = self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        inv_freq_extrap = 1.0 / pos_freqs
        if self.yarn_scale <= 1.0:
            return inv_freq_extrap

        inv_freq_interp = inv_freq_extrap / self.yarn_scale
        low, high = _yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            self.head_dim,
            self.base,
            self.original_max_seq_len,
        )
        # 1.0 -> keep extrapolation (high frequency), 0.0 -> use interpolation (low frequency)
        extrap_factor = 1.0 - _yarn_linear_ramp_mask(low, high, half_dim)
        return inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor

    def _ensure_cache(self, seq_len: int, device: torch.device) -> None:
        if seq_len <= self._cached_len and self._cos_cached.device == device:
            return
        target_len = max(seq_len, min(self.max_seq_len, max(256, seq_len)))
        t = torch.arange(target_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_cached = emb.cos() * self.attention_scaling
        self._sin_cached = emb.sin() * self.attention_scaling
        self._cached_len = target_len

    def get_cos_sin(
        self,
        seq_len: int,
        offset: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device if device is not None else self.inv_freq.device
        needed = offset + seq_len
        self._ensure_cache(needed, dev)
        cos = self._cos_cached[offset:needed].to(dtype=dtype)
        sin = self._sin_cached[offset:needed].to(dtype=dtype)
        return cos, sin

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    @classmethod
    def apply_rotary(
        cls,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: [B, H, T, D]; cos, sin: [T, D] -> [1, 1, T, D]
        cos_b = cos.unsqueeze(0).unsqueeze(0)
        sin_b = sin.unsqueeze(0).unsqueeze(0)
        q_rot = (q.float() * cos_b.float() + cls.rotate_half(q.float()) * sin_b.float()).to(q.dtype)
        k_rot = (k.float() * cos_b.float() + cls.rotate_half(k.float()) * sin_b.float()).to(k.dtype)
        return q_rot, k_rot


class HybridGQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE+YaRN, Hybrid Local/Global Window, and Exact KV-Cache."""

    def __init__(self, cfg: MorbV2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.is_global = cfg.is_global_layer(layer_idx)
        self.sliding_window = None if self.is_global else cfg.sliding_window

        self.q_proj = _make_linear(cfg.d_model, cfg.n_heads * self.head_dim, cfg.use_bitlinear_qat, bias=False)
        self.k_proj = _make_linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.use_bitlinear_qat, bias=False)
        self.v_proj = _make_linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.use_bitlinear_qat, bias=False)
        self.o_proj = _make_linear(cfg.n_heads * self.head_dim, cfg.d_model, cfg.use_bitlinear_qat, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.use_qk_norm else nn.Identity()

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, head_dim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, head_dim)
            .reshape(bsz, n_kv * self.n_rep, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = x.shape
        past_len = past_kv[0].size(2) if past_kv is not None else 0

        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Per-head QK-Norm before RoPE (stabilizes attention logits at long contexts)
        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = rope.get_cos_sin(seq_len=q_len, offset=past_len, device=x.device, dtype=q.dtype)
        q, k = RotaryEmbedding.apply_rotary(q, k, cos, sin)

        if past_kv is not None:
            k_full = torch.cat([past_kv[0], k], dim=2)
            v_full = torch.cat([past_kv[1], v], dim=2)
        else:
            k_full = k
            v_full = v

        kv_len = k_full.size(2)

        # Window slicing for local sliding-window layers keeps compute O(W) while
        # maintaining exact numerical equivalence with uncached and chunked forwards.
        if self.sliding_window is not None:
            k_start = max(0, past_len - (self.sliding_window - 1))
            k_attn = k_full[:, :, k_start:, :]
            v_attn = v_full[:, :, k_start:, :]
        else:
            k_start = 0
            k_attn = k_full
            v_attn = v_full

        k_exp = self._repeat_kv(k_attn)
        v_exp = self._repeat_kv(v_attn)

        attn_mask: torch.Tensor | None = None
        if q_len > 1:
            q_pos = torch.arange(past_len, past_len + q_len, device=x.device)[:, None]
            k_pos = torch.arange(k_start, kv_len, device=x.device)[None, :]
            mask = k_pos <= q_pos
            if self.sliding_window is not None:
                mask = mask & ((q_pos - k_pos) < self.sliding_window)
            attn_mask = mask.unsqueeze(0).unsqueeze(0)
        # When q_len == 1: every key in [k_start, kv_len) satisfies k_pos <= past_len
        # and (past_len - k_pos) < sliding_window -> no mask required!

        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        y = self.o_proj(y)

        if use_cache:
            return y, (k_full, v_full)
        return y


class MatFormerSwiGLUFFN(nn.Module):
    """SwiGLU FFN with MatFormer elastic sub-width slicing (no weight reload needed)."""

    def __init__(self, cfg: MorbV2Config):
        super().__init__()
        self.d_model = cfg.d_model
        self.ffn_hidden = cfg.ffn_hidden
        self.default_ratio = cfg.active_ffn_ratio
        self.gate_proj = _make_linear(cfg.d_model, cfg.ffn_hidden, cfg.use_bitlinear_qat, bias=False)
        self.up_proj = _make_linear(cfg.d_model, cfg.ffn_hidden, cfg.use_bitlinear_qat, bias=False)
        self.down_proj = _make_linear(cfg.ffn_hidden, cfg.d_model, cfg.use_bitlinear_qat, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def resolve_active_hidden(self, active_ffn_ratio: float | None = None) -> int:
        ratio = self.default_ratio if active_ffn_ratio is None else float(active_ffn_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"active_ffn_ratio must be in (0, 1], got {ratio}")
        return max(1, int(round(self.ffn_hidden * ratio)))

    def _linear_slice(
        self,
        layer: nn.Linear,
        x: torch.Tensor,
        out_end: int | None = None,
        in_end: int | None = None,
    ) -> torch.Tensor:
        if out_end is None and in_end is None:
            return layer(x)
        if isinstance(layer, BitLinearQAT):
            return layer.forward_sliced(x, out_end=out_end, in_end=in_end)
        w = layer.weight[:out_end, :in_end]
        b = layer.bias[:out_end] if layer.bias is not None else None
        return F.linear(x, w, b)

    def forward(self, x: torch.Tensor, active_ffn_ratio: float | None = None) -> torch.Tensor:
        active_h = self.resolve_active_hidden(active_ffn_ratio)
        if active_h == self.ffn_hidden:
            h = F.silu(self.gate_proj(x)) * self.up_proj(x)
            return self.dropout(self.down_proj(h))

        gate = self._linear_slice(self.gate_proj, x, out_end=active_h)
        up = self._linear_slice(self.up_proj, x, out_end=active_h)
        h = F.silu(gate) * up
        out = self._linear_slice(self.down_proj, h, in_end=active_h)
        return self.dropout(out)


class MorbV2Block(nn.Module):
    """Pre-norm Transformer block with Hybrid GQA + MatFormer SwiGLU."""

    def __init__(self, cfg: MorbV2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_global = cfg.is_global_layer(layer_idx)
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = HybridGQAAttention(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = MatFormerSwiGLUFFN(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        active_ffn_ratio: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if use_cache:
            attn_out, present_kv = self.attn(self.norm1(x), rope=rope, past_kv=past_kv, use_cache=True)
            x = x + self.dropout(attn_out)
            x = x + self.ffn(self.norm2(x), active_ffn_ratio=active_ffn_ratio)
            return x, present_kv

        x = x + self.dropout(self.attn(self.norm1(x), rope=rope))
        x = x + self.ffn(self.norm2(x), active_ffn_ratio=active_ffn_ratio)
        return x


class MTPHead(nn.Module):
    """Lightweight Multi-Token Prediction (MTP) residual adapter sharing the trunk lm_head."""

    def __init__(self, d_model: int, rms_norm_eps: float = 1e-6, use_bitlinear_qat: bool = False):
        super().__init__()
        self.norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.fc1 = _make_linear(d_model, d_model, use_bitlinear_qat, bias=False)
        self.fc2 = _make_linear(d_model, d_model, use_bitlinear_qat, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(F.silu(self.fc1(self.norm(h))))


class MorbLMv2(nn.Module):
    """MorbLM-B v1.0 Next-Gen Transformer Backbone."""

    supports_kv_cache: bool = True
    supports_chunked_kv_cache: bool = True

    def __init__(self, config: MorbV2Config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        # Dual RoPE caches: YaRN-scaled global RoPE + local sliding-window RoPE (Gemma-3 style)
        self.rope_global = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_theta,
            yarn_scale=config.yarn_scale,
            original_max_seq_len=config.original_max_seq_len,
            beta_fast=config.yarn_beta_fast,
            beta_slow=config.yarn_beta_slow,
            mscale=config.yarn_mscale,
        )
        self.rope_local = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_local_theta,
            yarn_scale=1.0,
            original_max_seq_len=config.original_max_seq_len,
        )

        self.blocks = nn.ModuleList([MorbV2Block(config, layer_idx=i) for i in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.mtp_heads = nn.ModuleList(
            [
                MTPHead(config.d_model, rms_norm_eps=config.rms_norm_eps, use_bitlinear_qat=config.use_bitlinear_qat)
                for _ in range(config.mtp_heads)
            ]
        )

        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        active_ffn_ratio: float | None = None,
        return_mtp: bool = False,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[Any, ...]:
        """Forward pass.

        Return signature:
          - Default (``use_cache=False, return_mtp=False, return_hidden=False``): ``logits`` ``[B, T, V]``
          - ``use_cache=True`` only: ``(logits, presents)``
          - ``return_mtp=True`` and/or ``return_hidden=True``: tuple starting with
            ``logits``, followed by ``presents`` (if ``use_cache``), ``mtp_logits``
            (list of ``[B, T, V]``, if ``return_mtp``), and ``hidden`` (``[B, T, D]``,
            if ``return_hidden``).
        """
        bsz, seq_len = input_ids.shape
        past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0
        if past_len + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max_seq_len={self.config.max_seq_len}"
            )

        x = self.drop(self.tok_emb(input_ids))
        presents: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None

        for idx, blk in enumerate(self.blocks):
            rope = self.rope_global if blk.is_global else self.rope_local
            pkv = past_key_values[idx] if past_key_values is not None else None
            if use_cache:
                x, present = blk(
                    x,
                    rope=rope,
                    past_kv=pkv,
                    use_cache=True,
                    active_ffn_ratio=active_ffn_ratio,
                )
                presents.append(present)
            else:
                x = blk(x, rope=rope, active_ffn_ratio=active_ffn_ratio)

        hidden = self.norm(x)
        logits = self.lm_head(hidden)

        mtp_logits: list[torch.Tensor] | None = None
        if return_mtp:
            mtp_logits = [self.lm_head(self.norm(head(hidden))) for head in self.mtp_heads]

        if not use_cache and not return_mtp and not return_hidden:
            return logits

        outputs: list[Any] = [logits]
        if use_cache:
            outputs.append(presents)
        if return_mtp:
            outputs.append(mtp_logits)
        if return_hidden:
            outputs.append(hidden)
        return tuple(outputs)

    def count_params(self) -> dict[str, Any]:
        """Reports unique/tied parameter counts and estimated weight footprints (MB)."""
        seen: set[int] = set()
        unique_params = 0
        total_including_tied = 0

        for p in self.parameters():
            n = p.numel()
            total_including_tied += n
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                unique_params += n

        # Account for tied lm_head explicitly even though nn.Module.parameters() deduplicates by identity
        lm_head_tied = self.config.tie_embeddings and (self.lm_head.weight.data_ptr() == self.tok_emb.weight.data_ptr())
        tied_params = self.lm_head.weight.numel() if lm_head_tied else 0
        if lm_head_tied:
            total_including_tied = unique_params + tied_params

        mtp_params = sum(p.numel() for p in self.mtp_heads.parameters())
        emb_params = self.tok_emb.weight.numel()
        non_emb_params = unique_params - emb_params
        mib = 1024.0 * 1024.0

        # Practical BitNet-1.58b footprint: 1.58 bits/weight for non-embedding projections + FP16 embeddings
        bitnet_bytes = (non_emb_params * (1.58 / 8.0)) + (emb_params * 2.0)

        return {
            "unique_params": unique_params,
            "tied_params": tied_params,
            "total_params_including_tied": total_including_tied,
            "embedding_params": emb_params,
            "non_embedding_params": non_emb_params,
            "mtp_params": mtp_params,
            "global_layers": sum(1 for blk in self.blocks if blk.is_global),
            "local_sliding_layers": sum(1 for blk in self.blocks if not blk.is_global),
            "footprint_mb": {
                "fp32": round((unique_params * 4.0) / mib, 3),
                "fp16": round((unique_params * 2.0) / mib, 3),
                "int8": round((unique_params * 1.0) / mib, 3),
                "q4": round((unique_params * 0.5) / mib, 3),
                "bitnet_1_58b": round(bitnet_bytes / mib, 3),
                "bitnet_1_58b_pure": round((unique_params * (1.58 / 8.0)) / mib, 3),
            },
        }


def extend_learned_pos_emb(
    model: nn.Module,
    new_max_seq_len: int,
    *,
    inplace: bool = True,
) -> nn.Module:
    """Extends a model's learned ``pos_emb.weight`` smoothly in memory via linear interpolation.

    Designed for extending legacy learned-position models (such as ``GuppyLM``
    from ``max_seq_len=256`` to ``1024``/``2048``) cleanly in RAM without ever
    mutating any checkpoint on disk.
    """
    if new_max_seq_len <= 0:
        raise ValueError(f"new_max_seq_len must be > 0, got {new_max_seq_len}")
    if not hasattr(model, "pos_emb") or not isinstance(model.pos_emb, nn.Embedding):
        raise ValueError("Model does not have a learned nn.Embedding attribute named 'pos_emb'")

    target = model if inplace else copy.deepcopy(model)
    old_emb: nn.Embedding = target.pos_emb
    old_len, d_model = old_emb.weight.shape

    if new_max_seq_len == old_len:
        return target
    if new_max_seq_len < old_len:
        raise ValueError(f"new_max_seq_len ({new_max_seq_len}) must be >= current pos_emb length ({old_len})")

    with torch.no_grad():
        # [old_len, d_model] -> [1, d_model, old_len] -> linear interpolate -> [new_len, d_model]
        w = old_emb.weight.detach().float().transpose(0, 1).unsqueeze(0)
        w_ext = F.interpolate(w, size=new_max_seq_len, mode="linear", align_corners=True)
        w_ext = w_ext.squeeze(0).transpose(0, 1).contiguous().to(device=old_emb.weight.device, dtype=old_emb.weight.dtype)

        new_emb = nn.Embedding(
            new_max_seq_len,
            d_model,
            device=old_emb.weight.device,
            dtype=old_emb.weight.dtype,
        )
        new_emb.weight.copy_(w_ext)
        target.pos_emb = new_emb

    if hasattr(target, "config") and hasattr(target.config, "max_seq_len"):
        target.config.max_seq_len = int(new_max_seq_len)

    return target


__all__ = [
    "MorbV2Config",
    "RMSNorm",
    "BitLinearQAT",
    "RotaryEmbedding",
    "HybridGQAAttention",
    "MatFormerSwiGLUFFN",
    "MorbV2Block",
    "MTPHead",
    "MorbLMv2",
    "extend_learned_pos_emb",
]
