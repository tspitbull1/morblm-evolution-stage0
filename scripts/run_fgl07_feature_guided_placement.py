#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-07: Feature-Guided Router & Subspace Placement (GuppyLM L5)
Compares 3-class blind routing accuracy across:
  1. Full raw L5 activations (384 -> 3, 1,155 params)
  2. Top-15 FGL-02 domain-selective SAE features (15 -> 3, 48 params, 24x smaller)
  3. 15 random live SAE features control (15 -> 3, 48 params)
"""

import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.train_gor_organ import load_jsonl


def extract_last_acts(model, rows: list[dict], tok, cfg, layer_idx: int) -> torch.Tensor:
    acts = []

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[:, -1, :].detach().float().cpu())

    h_reg = model.blocks[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        for r in rows:
            ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
            model(torch.tensor([ids], dtype=torch.long))
    h_reg.remove()
    return torch.cat(acts, dim=0)


def train_eval_probe(x_tr: torch.Tensor, y_tr: torch.Tensor, x_bl: torch.Tensor, y_bl: torch.Tensor, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    clf = nn.Linear(x_tr.size(1), 3)
    opt = torch.optim.AdamW(clf.parameters(), lr=2e-2, weight_decay=1e-2)
    ce = nn.CrossEntropyLoss()
    for _ in range(150):
        opt.zero_grad()
        ce(clf(x_tr), y_tr).backward()
        opt.step()
    clf.eval()
    with torch.no_grad():
        preds = clf(x_bl).argmax(dim=-1)
        overall = float((preds == y_bl).float().mean().item())
        per_cls = {
            "stage2_facts": round(float((preds[y_bl == 0] == 0).float().mean().item()), 4),
            "stage12_binary": round(float((preds[y_bl == 1] == 1).float().mean().item()), 4),
            "stage5_reasoning": round(float((preds[y_bl == 2] == 2).float().mean().item()), 4),
        }
    return {
        "params": sum(p.numel() for p in clf.parameters()),
        "blind_accuracy": round(overall, 4),
        "per_domain": per_cls,
    }


def main() -> None:
    t0 = time.time()
    random.seed(42)

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"
    atlas = json.loads(Path("reports/fgl02_feature_atlas.json").read_text(encoding="utf-8"))

    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    tr_sets = [
        load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:80],
        load_jsonl(Path("datasets/stage12_binary_v1/train.jsonl"))[:80],
        load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl"))[:80],
    ]
    bl_sets = [
        load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:50],
        load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:50],
        load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:50],
    ]

    x_tr = torch.cat([extract_last_acts(model, s, tok, cfg, layer_idx) for s in tr_sets], dim=0)
    y_tr = torch.tensor([0] * 80 + [1] * 80 + [2] * 80, dtype=torch.long)
    x_bl = torch.cat([extract_last_acts(model, s, tok, cfg, layer_idx) for s in bl_sets], dim=0)
    y_bl = torch.tensor([0] * 50 + [1] * 50 + [2] * 50, dtype=torch.long)

    with torch.no_grad():
        _, z_tr = sae(x_tr)
        _, z_bl = sae(x_bl)

    guided_ids = []
    for d in ("stage2_facts", "stage12_binary", "stage5_reasoning"):
        guided_ids.extend([int(r["feature_id"]) for r in atlas["top_selective_features"][d][:5]])
    guided_ids = sorted(set(guided_ids))

    live_ids = [i for i in torch.where((z_tr > 1e-4).float().mean(dim=0) > 0.05)[0].tolist() if i not in guided_ids]
    rand_ids = random.sample(live_ids, k=len(guided_ids))

    res_raw = train_eval_probe(x_tr, y_tr, x_bl, y_bl)
    res_guided = train_eval_probe(z_tr[:, guided_ids], y_tr, z_bl[:, guided_ids], y_bl)
    res_rand = train_eval_probe(z_tr[:, rand_ids], y_tr, z_bl[:, rand_ids], y_bl)

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-07 Feature-Guided Router Placement (GuppyLM L5)",
        "layer": layer_idx,
        "guided_feature_ids": guided_ids,
        "random_control_feature_ids": rand_ids,
        "compression_vs_raw_router": round(res_raw["params"] / res_guided["params"], 2),
        "results": {
            "raw_L5_router_1155_params": res_raw,
            "feature_guided_48_params": res_guided,
            "random_live_48_params_control": res_rand,
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl07_feature_guided_placement.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["results"], indent=2))
    print(f"Compression: {report['compression_vs_raw_router']}x | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
