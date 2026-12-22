#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-04: Multi-Layer SAE Comparison (Layers 2, 3, 4, 5)
Trains identical 4x L1 SAEs on frozen GuppyLM_baseline across layers 2..5
and compares reconstruction cosine, L0 sparsity, dead features %, and domain selectivity.
"""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder, collect_token_acts
from scripts.train_gor_organ import load_jsonl


def train_and_eval_layer(model, cfg, tok, rows_tr, domains_val, layer_idx: int, l1_coeff: float = 3e-2) -> dict:
    torch.manual_seed(42 + layer_idx)
    x_tr = collect_token_acts(model, rows_tr, tok, cfg, layer_idx, max_tokens=3072)

    sae = SparseAutoencoder(d_model=cfg.d_model, expansion=4)
    opt = torch.optim.AdamW(sae.parameters(), lr=3e-3, weight_decay=0.0)

    bs = 128
    for _ in range(20):
        perm = torch.randperm(x_tr.size(0))
        for i in range(0, x_tr.size(0), bs):
            xb = x_tr[perm[i:i + bs]]
            x_hat, z = sae(xb)
            loss = F.mse_loss(x_hat, xb) + l1_coeff * z.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.decoder.weight.copy_(F.normalize(sae.decoder.weight, dim=0))

    sae.eval()
    all_x, all_z = [], []
    mean_acts = {}
    with torch.no_grad():
        for dname, drows in domains_val.items():
            xv = collect_token_acts(model, drows, tok, cfg, layer_idx, max_tokens=768)
            xh, zv = sae(xv)
            all_x.append(xv)
            all_z.append((xh, zv))
            mean_acts[dname] = zv.mean(dim=0)

        x_cat = torch.cat(all_x, dim=0)
        xh_cat = torch.cat([p[0] for p in all_z], dim=0)
        z_cat = torch.cat([p[1] for p in all_z], dim=0)

        mse = float(F.mse_loss(xh_cat, x_cat).item())
        cos = float(F.cosine_similarity(xh_cat, x_cat, dim=-1).mean().item())
        active = (z_cat > 1e-4).float()
        l0 = float(active.sum(dim=-1).mean().item())
        dead_pct = float((active.mean(dim=0) == 0).float().mean().item() * 100.0)

        names = list(domains_val.keys())
        sel_scores = {}
        for name in names:
            others = torch.stack([mean_acts[o] for o in names if o != name], dim=0).max(dim=0).values
            top5_sel = float(torch.topk(mean_acts[name] - others, k=5).values.mean().item())
            sel_scores[name] = round(top5_sel, 4)

    return {
        "layer": layer_idx,
        "reconstruction_mse": round(mse, 6),
        "reconstruction_cosine": round(cos, 4),
        "l0_mean": round(l0, 2),
        "dead_features_pct": round(dead_pct, 2),
        "top5_mean_selectivity": sel_scores,
        "overall_mean_selectivity": round(sum(sel_scores.values()) / len(sel_scores), 4),
    }


def main() -> None:
    t0 = time.time()
    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)

    rows_tr = (
        load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:50]
        + load_jsonl(Path("datasets/stage12_binary_v1/train.jsonl"))[:50]
        + load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl"))[:50]
    )
    domains_val = {
        "stage2_facts": load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:25],
        "stage12_binary": load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:25],
        "stage5_reasoning": load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:25],
    }

    layers = [2, 3, 4, 5]
    per_layer = []
    for lyr in layers:
        res = train_and_eval_layer(model, cfg, tok, rows_tr, domains_val, lyr)
        per_layer.append(res)
        print(
            f"[L{lyr}] cos={res['reconstruction_cosine']:.4f} | L0={res['l0_mean']:6.2f} | "
            f"dead={res['dead_features_pct']:5.2f}% | mean_sel={res['overall_mean_selectivity']:.4f} "
            f"{res['top5_mean_selectivity']}",
            flush=True,
        )

    best_layer = max(per_layer, key=lambda r: r["overall_mean_selectivity"])["layer"]
    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-04 Multi-Layer SAE (L2-L5, GuppyLM_baseline)",
        "model": str(guppy_p),
        "layers_evaluated": layers,
        "best_selectivity_layer": best_layer,
        "per_layer": per_layer,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl04_multilayer_sae.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Best selectivity layer: L{best_layer} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
