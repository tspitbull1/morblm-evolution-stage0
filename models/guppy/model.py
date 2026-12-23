"""Self-contained GuppyLM / MorbLM 10.35M transformer architecture (fallback when ~/guppylm is absent).

Matches the exact 77-tensor state_dict layout audited in audit/parameter_inventory.json:
  - tok_emb.weight [4096, 384] (weight-tied with lm_head.weight)
  - pos_emb.weight [256, 384]
  - blocks.{0..5}: norm1, attn.qkv, attn.out, norm2, ffn.up, ffn.down
  - norm: LayerNorm(384)
  - lm_head.weight [4096, 384] (no bias, tied to tok_emb.weight)

Supports optional KV-cache (`past_key_values` / `use_cache=True`) for O(T) autoregressive decoding on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GuppyConfig:
    vocab_size: int = 4096
    max_seq_len: int = 256
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_hidden: int = 768
    dropout: float = 0.1
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def __init__(
        self,
        vocab_size: int = 4096,
        max_seq_len: int = 256,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        ffn_hidden: int = 768,
        dropout: float = 0.1,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        **_extra,
    ):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_hidden = ffn_hidden
        self.dropout = dropout
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GuppyConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(d_model, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        # When decoding 1 token with past_kv, all cached positions are causal predecessors -> no mask needed
        is_causal = past_kv is None and seq_len > 1
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        y = self.out(y)
        if use_cache:
            return y, (k, v)
        return y


class FeedForward(nn.Module):
    def __init__(self, cfg: GuppyConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=True)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=True)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.gelu(self.up(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GuppyConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if use_cache:
            attn_out, present_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=True)
            x = x + self.dropout(attn_out)
            x = x + self.ffn(self.norm2(x))
            return x, present_kv
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x


class GuppyLM(nn.Module):
    """Exact 10.35M custom_gpt backbone shared by GuppyLM_baseline and MorbLM_v0.2-v0.4b."""

    supports_kv_cache: bool = True

    def __init__(self, config: GuppyConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Re-tie after init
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
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len = input_ids.shape
        past_len = past_key_values[0][0].size(2) if past_key_values is not None else 0
        if past_len + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max_seq_len={self.config.max_seq_len}"
            )
        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos).unsqueeze(0))

        presents: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for idx, blk in enumerate(self.blocks):
            pkv = past_key_values[idx] if past_key_values is not None else None
            if use_cache:
                x, present = blk(x, past_kv=pkv, use_cache=True)
                presents.append(present)
            else:
                x = blk(x)

        logits = self.lm_head(self.norm(x))
        if use_cache:
            return logits, presents
        return logits
