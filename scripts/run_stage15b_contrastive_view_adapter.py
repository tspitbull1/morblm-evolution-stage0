#!/usr/bin/env python3
"""
Stage 15b — Contrastive View Adapter (JEPA-inspired fix for PRH-001)
Trains a lightweight 1-layer linear projection adapter (384 -> 64) on frozen L5 representations
of GuppyLM_baseline and MorbLM_v0.4b_sft (0% base weight change) using triplet margin loss
on Good-view vs Bad-view pairs, then evaluates Discriminability Margin on 3 unseen blind seeds.
"""

import json
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_stage15_predictive_geometry import build_view_triplets, extract_reps


def eval_model_adapter(model, tok, cfg, layer_idx: int, blind_seeds: list[int]) -> dict:
    # Train split (seed 202601, N=80 triplets)
    tr = build_view_triplets(n=80, seed=202601)
    ra_tr = extract_reps(model, [t["anchor"] for t in tr], tok, cfg, layer_idx)
    rg_tr = extract_reps(model, [t["good"] for t in tr], tok, cfg, layer_idx)
    rb_tr = extract_reps(model, [t["bad"] for t in tr], tok, cfg, layer_idx)

    torch.manual_seed(42)
    adapter = nn.Linear(cfg.d_model, 64)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-2, weight_decay=1e-3)

    for _ in range(200):
        opt.zero_grad()
        za = F.normalize(adapter(ra_tr), dim=-1)
        zg = F.normalize(adapter(rg_tr), dim=-1)
        zb = F.normalize(adapter(rb_tr), dim=-1)
        cos_g = (za * zg).sum(dim=-1)
        cos_b = (za * zb).sum(dim=-1)
        # Push Good close (1.0) and Bad away (margin >= 0.4)
        loss = (1.0 - cos_g).mean() + F.relu(cos_b - cos_g + 0.4).mean()
        loss.backward()
        opt.step()

    adapter.eval()
    margins_before, margins_after, cos_g_after, cos_b_after = [], [], [], []
    with torch.no_grad():
        for sd in blind_seeds:
            bl = build_view_triplets(n=40, seed=sd)
            ra = extract_reps(model, [t["anchor"] for t in bl], tok, cfg, layer_idx)
            rg = extract_reps(model, [t["good"] for t in bl], tok, cfg, layer_idx)
            rb = extract_reps(model, [t["bad"] for t in bl], tok, cfg, layer_idx)

            m_before = float((F.cosine_similarity(ra, rg, dim=-1) - F.cosine_similarity(ra, rb, dim=-1)).mean().item())
            za, zg, zb = F.normalize(adapter(ra), dim=-1), F.normalize(adapter(rg), dim=-1), F.normalize(adapter(rb), dim=-1)
            cg = float((za * zg).sum(dim=-1).mean().item())
            cb = float((za * zb).sum(dim=-1).mean().item())
            margins_before.append(m_before)
            margins_after.append(cg - cb)
            cos_g_after.append(cg)
            cos_b_after.append(cb)

    return {
        "adapter_params": sum(p.numel() for p in adapter.parameters()),
        "margin_before_mean": round(statistics.mean(margins_before), 4),
        "margin_after_mean": round(statistics.mean(margins_after), 4),
        "margin_after_std": round(statistics.stdev(margins_after), 4),
        "cos_good_after_mean": round(statistics.mean(cos_g_after), 4),
        "cos_bad_after_mean": round(statistics.mean(cos_b_after), 4),
        "pass_margin_ge_0_15": statistics.mean(margins_after) >= 0.15,
    }


def main() -> None:
    t0 = time.time()
    blind_seeds = [202612, 202677, 202699]
    layer_idx = 5

    guppy, cfg, tok, *_ = load_guppy(str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    morb, _, _, *_ = load_guppy(str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"))
    for m in (guppy, morb):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    res_g = eval_model_adapter(guppy, tok, cfg, layer_idx, blind_seeds)
    res_m = eval_model_adapter(morb, tok, cfg, layer_idx, blind_seeds)

    overall = "PASS" if (res_g["pass_margin_ge_0_15"] and res_m["pass_margin_ge_0_15"]) else "FAIL"
    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 15b — Contrastive View Adapter (PRH-001 Fix, 0% Base Weights Changed)",
        "blind_seeds": blind_seeds,
        "layer": layer_idx,
        "results": {"GuppyLM_baseline": res_g, "MorbLM_v0.4b_sft": res_m},
        "overall_verdict": overall,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage15b_contrastive_view_adapter.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": overall, "results": report["results"], "wall_sec": report["wall_sec"]}, indent=2))


if __name__ == "__main__":
    main()
