#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-05: TopK SAE + Dead-Feature Resampling on GuppyLM L5
Replaces L1 penalty with exact TopK sparsity (K=32 out of 1536 = 2.08% L0)
and resamples dead features mid-training to drop dead_features_pct below 15%.
"""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import collect_token_acts
from scripts.train_gor_organ import load_jsonl


class TopKSparseAutoencoder(nn.Module):
    def __init__(self, d_model: int = 384, expansion: int = 4, k: int = 32):
        super().__init__()
        self.d_sae = d_model * expansion
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.encoder = nn.Linear(d_model, self.d_sae)
        self.decoder = nn.Linear(self.d_sae, d_model, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(self.decoder.weight, dim=0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_cent = x - self.b_dec
        pre = F.relu(self.encoder(x_cent))
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        x_hat = self.decoder(z) + self.b_dec
        return x_hat, z


def resample_dead(sae: TopKSparseAutoencoder, x_all: torch.Tensor, fire_counts: torch.Tensor) -> int:
    dead_idx = torch.where(fire_counts == 0)[0]
    if dead_idx.numel() == 0:
        return 0
    with torch.no_grad():
        x_hat, _ = sae(x_all)
        errs = (x_all - x_hat).norm(dim=-1)
        probs = errs / errs.sum().clamp_min(1e-8)
        chosen = torch.multinomial(probs, num_samples=dead_idx.numel(), replacement=True)
        dirs = F.normalize(x_all[chosen] - sae.b_dec, dim=-1)
        sae.decoder.weight[:, dead_idx] = dirs.T
        sae.encoder.weight[dead_idx] = dirs * 0.2
        sae.encoder.bias[dead_idx] = 0.0
    return int(dead_idx.numel())


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    layer_idx = 5
    k_active = 32

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)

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

    sae = TopKSparseAutoencoder(d_model=cfg.d_model, expansion=4, k=k_active)
    opt = torch.optim.AdamW(sae.parameters(), lr=3e-3, weight_decay=0.0)

    bs = 128
    resampled_events = []
    for epoch in range(1, 31):
        perm = torch.randperm(x_tr.size(0))
        fire_counts = torch.zeros(sae.d_sae)
        for i in range(0, x_tr.size(0), bs):
            xb = x_tr[perm[i:i + bs]]
            x_hat, z = sae(xb)
            loss = F.mse_loss(x_hat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.decoder.weight.copy_(F.normalize(sae.decoder.weight, dim=0))
                fire_counts += (z > 1e-4).float().sum(dim=0)

        if epoch in (8, 16):
            n_res = resample_dead(sae, x_tr, fire_counts)
            resampled_events.append({"epoch": epoch, "resampled": n_res})

    sae.eval()
    with torch.no_grad():
        x_hat, z = sae(x_val)
        val_mse = float(F.mse_loss(x_hat, x_val).item())
        val_cos = float(F.cosine_similarity(x_hat, x_val, dim=-1).mean().item())
        active = (z > 1e-4).float()
        l0_mean = float(active.sum(dim=-1).mean().item())
        dead_pct = float((active.mean(dim=0) == 0).float().mean().item() * 100.0)

    out_ckpt = Path.home() / "CGE_DATA/validated_models/FGL05_topk_sae_guppy_L5_k32.pt"
    torch.save(
        {"layer": layer_idx, "d_model": cfg.d_model, "expansion": 4, "k": k_active, "state_dict": sae.state_dict()},
        out_ckpt,
    )

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-05 TopK SAE + Dead-Feature Resampling (GuppyLM L5)",
        "model": str(guppy_p),
        "layer": layer_idx,
        "d_model": cfg.d_model,
        "d_sae": sae.d_sae,
        "k_active": k_active,
        "resampled_events": resampled_events,
        "comparison_vs_fgl01_l1": {
            "fgl01_l1_cosine": 0.996,
            "fgl01_l1_l0": 188.66,
            "fgl01_l1_dead_pct": 62.11,
            "fgl05_topk_cosine": round(val_cos, 4),
            "fgl05_topk_mse": round(val_mse, 6),
            "fgl05_topk_l0": round(l0_mean, 2),
            "fgl05_topk_dead_pct": round(dead_pct, 2),
        },
        "sae_checkpoint": str(out_ckpt),
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl05_topk_sae.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison_vs_fgl01_l1"], indent=2))
    print(f"Resampled: {resampled_events} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
