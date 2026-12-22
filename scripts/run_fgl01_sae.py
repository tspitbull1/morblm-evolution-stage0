#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-01: Sparse Autoencoder (SAE) on frozen GuppyLM_baseline.pt
Trains a 4x overcomplete L1 SAE (384 -> 1536 -> 384) on layer_5 activations (CPU-first).
Reports reconstruction MSE, cosine similarity, L0 sparsity, dead features %, and top active features.
"""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.train_gor_organ import load_jsonl


class SparseAutoencoder(nn.Module):
    def __init__(self, d_model: int = 384, expansion: int = 4):
        super().__init__()
        self.d_sae = d_model * expansion
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.encoder = nn.Linear(d_model, self.d_sae)
        self.decoder = nn.Linear(self.d_sae, d_model, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_cent = x - self.b_dec
        z = F.relu(self.encoder(x_cent))
        x_hat = self.decoder(z) + self.b_dec
        return x_hat, z


def collect_token_acts(model, rows: list[dict], tok, cfg, layer_idx: int, max_tokens: int = 4096) -> torch.Tensor:
    model.eval()
    buf = []
    total = 0

    def hook(_m, _inp, out):
        nonlocal total
        h = out[0] if isinstance(out, tuple) else out
        flat = h.detach().float().cpu().reshape(-1, h.size(-1))
        buf.append(flat)
        total += flat.size(0)

    h_reg = model.blocks[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        for r in rows:
            if total >= max_tokens:
                break
            ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
            model(torch.tensor([ids], dtype=torch.long))
    h_reg.remove()
    return torch.cat(buf, dim=0)[:max_tokens]


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    layer_idx = 5
    l1_coeff = 3e-2

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)

    # Mix prompts across stage2_v1, stage12_binary_v1, stage5_reasoning_v1
    rows_tr = (
        load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:60]
        + load_jsonl(Path("datasets/stage12_binary_v1/train.jsonl"))[:60]
        + load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl"))[:60]
    )
    rows_val = (
        load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:25]
        + load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:25]
        + load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:25]
    )

    x_tr = collect_token_acts(model, rows_tr, tok, cfg, layer_idx, max_tokens=4096)
    x_val = collect_token_acts(model, rows_val, tok, cfg, layer_idx, max_tokens=1536)

    sae = SparseAutoencoder(d_model=cfg.d_model, expansion=4)
    opt = torch.optim.AdamW(sae.parameters(), lr=3e-3, weight_decay=0.0)

    bs = 128
    for epoch in range(1, 26):
        perm = torch.randperm(x_tr.size(0))
        for i in range(0, x_tr.size(0), bs):
            xb = x_tr[perm[i:i + bs]]
            x_hat, z = sae(xb)
            mse = F.mse_loss(x_hat, xb)
            l1 = z.abs().mean()
            loss = mse + l1_coeff * l1
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.decoder.weight.copy_(F.normalize(sae.decoder.weight, dim=0))

    sae.eval()
    with torch.no_grad():
        x_hat, z = sae(x_val)
        val_mse = float(F.mse_loss(x_hat, x_val).item())
        val_cos = float(F.cosine_similarity(x_hat, x_val, dim=-1).mean().item())
        active_mask = (z > 1e-4).float()
        l0_mean = float(active_mask.sum(dim=-1).mean().item())
        feat_freq = active_mask.mean(dim=0)
        dead_pct = float((feat_freq == 0).float().mean().item() * 100.0)
        top_vals, top_idx = torch.topk(feat_freq, k=8)

    out_ckpt = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"
    torch.save({"layer": layer_idx, "d_model": cfg.d_model, "expansion": 4, "state_dict": sae.state_dict()}, out_ckpt)

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-01 Sparse Autoencoder (GuppyLM_baseline)",
        "model": str(guppy_p),
        "layer": layer_idx,
        "d_model": cfg.d_model,
        "d_sae": sae.d_sae,
        "l1_coeff": l1_coeff,
        "train_tokens": int(x_tr.size(0)),
        "val_tokens": int(x_val.size(0)),
        "metrics_val": {
            "reconstruction_mse": round(val_mse, 6),
            "reconstruction_cosine": round(val_cos, 4),
            "l0_mean_active_features": round(l0_mean, 2),
            "l0_pct_of_d_sae": round(l0_mean / sae.d_sae * 100.0, 2),
            "dead_features_pct": round(dead_pct, 2),
        },
        "top_features_by_freq": [
            {"feature_id": int(i), "freq": round(float(v), 4)}
            for i, v in zip(top_idx.tolist(), top_vals.tolist())
        ],
        "sae_checkpoint": str(out_ckpt),
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl01_sae_guppy.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
