#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-02: Domain Feature Atlas on frozen GuppyLM_baseline (layer_5)
Loads FGL-01 SAE (384 -> 1536) and computes per-domain mean activations and selectivity
across 3 blind domains: stage2_v1 (facts), stage12_binary_v1 (binary), stage5_reasoning_v1 (arithmetic).
"""

import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder, collect_token_acts
from scripts.train_gor_organ import load_jsonl


def main() -> None:
    t0 = time.time()
    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"

    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    domains = {
        "stage2_facts": load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:40],
        "stage12_binary": load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:40],
        "stage5_reasoning": load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:40],
    }

    mean_acts = {}
    fire_rates = {}
    with torch.no_grad():
        for name, rows in domains.items():
            x = collect_token_acts(model, rows, tok, cfg, layer_idx, max_tokens=1536)
            _, z = sae(x)
            mean_acts[name] = z.mean(dim=0)
            fire_rates[name] = (z > 1e-4).float().mean(dim=0)

    atlas = {}
    names = list(domains.keys())
    for name in names:
        others = torch.stack([mean_acts[o] for o in names if o != name], dim=0).max(dim=0).values
        selectivity = mean_acts[name] - others
        top_vals, top_idx = torch.topk(selectivity, k=10)
        atlas[name] = [
            {
                "feature_id": int(fid),
                "selectivity": round(float(sel), 4),
                "mean_in_domain": round(float(mean_acts[name][fid].item()), 4),
                "max_other_domain": round(float(others[fid].item()), 4),
                "fire_rate_in_domain": round(float(fire_rates[name][fid].item()), 4),
            }
            for fid, sel in zip(top_idx.tolist(), top_vals.tolist())
        ]

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-02 Domain Feature Atlas (GuppyLM L5)",
        "model": str(guppy_p),
        "sae_checkpoint": str(sae_p),
        "layer": layer_idx,
        "domains": names,
        "top_selective_features": atlas,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl02_feature_atlas.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for name in names:
        top3 = ", ".join(f"F{r['feature_id']}(sel={r['selectivity']}, rate={r['fire_rate_in_domain']})" for r in atlas[name][:3])
        print(f"[{name:16s}] Top-3: {top3}")
    print(f"Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
