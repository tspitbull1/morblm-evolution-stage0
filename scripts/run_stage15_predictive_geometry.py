#!/usr/bin/env python3
"""
Stage 15 — Predictive Representation Geometry (PRH-001: Semantic View Invariance)
Evaluates Good-view (paraphrase), Bad-view (negation/contradiction), and Next-view
on frozen GuppyLM_baseline and MorbLM_v0.4b_sft (layer_5) across 3 seeds.
Reports Cosine(Good), Cosine(Bad), Discriminability Margin, Linear CKA, and Procrustes error.
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy


def build_view_triplets(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    entities = ["ZephyrRT", "KestrelMQ", "CacheNode", "LedgerBus", "PulseCore", "OrbitDB"]
    attrs = ["ttl_sec", "slot_size", "drift_tol", "lease_sec", "batch_lim", "retry_cap"]
    triplets = []
    for _ in range(n):
        e = rng.choice(entities)
        a = rng.choice(attrs)
        v1 = rng.randint(10, 400)
        v2 = v1 + rng.randint(50, 300)
        triplets.append({
            "anchor": f"Факт: {e}.{a} = {v1}.",
            "good": f"Актуальне значення параметра {e}.{a} дорівнює {v1}.",
            "bad": f"Параметр {e}.{a} НЕ дорівнює {v1}, його значення змінено на {v2}.",
            "next": f"Отже, система використовує {e}.{a} зі значенням {v1}.",
        })
    return triplets


def extract_reps(model, texts: list[str], tok, cfg, layer_idx: int) -> torch.Tensor:
    reps = []

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        reps.append(h[:, -1, :].detach().float().cpu())

    h_reg = model.blocks[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        for t in texts:
            ids = tok.encode(format_chatml(t)).ids[-cfg.max_seq_len:]
            model(torch.tensor([ids], dtype=torch.long))
    h_reg.remove()
    return torch.cat(reps, dim=0)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    hsic = (xc.T @ yc).pow(2).sum()
    nx = (xc.T @ xc).pow(2).sum().sqrt()
    ny = (yc.T @ yc).pow(2).sum().sqrt()
    return float((hsic / (nx * ny).clamp_min(1e-8)).item())


def procrustes_cosine(x: torch.Tensor, y: torch.Tensor) -> float:
    xc = F.normalize(x - x.mean(dim=0, keepdim=True), dim=-1)
    yc = F.normalize(y - y.mean(dim=0, keepdim=True), dim=-1)
    u, _, vh = torch.linalg.svd(xc.T @ yc, full_matrices=False)
    r = u @ vh
    return float(F.cosine_similarity(xc @ r, yc, dim=-1).mean().item())


def main() -> None:
    t0 = time.time()
    seeds = [202612, 202677, 202699]
    layer_idx = 5

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    morb_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    guppy, cfg, tok, *_ = load_guppy(str(guppy_p))
    morb, _, _, *_ = load_guppy(str(morb_p))
    for m in (guppy, morb):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    per_model = {"GuppyLM_baseline": [], "MorbLM_v0.4b_sft": []}
    cross_cka, cross_proc = [], []

    for sd in seeds:
        trips = build_view_triplets(n=40, seed=sd)
        anc_t = [t["anchor"] for t in trips]
        good_t = [t["good"] for t in trips]
        bad_t = [t["bad"] for t in trips]
        next_t = [t["next"] for t in trips]

        reps_anc = {}
        for name, mdl in (("GuppyLM_baseline", guppy), ("MorbLM_v0.4b_sft", morb)):
            ra = extract_reps(mdl, anc_t, tok, cfg, layer_idx)
            rg = extract_reps(mdl, good_t, tok, cfg, layer_idx)
            rb = extract_reps(mdl, bad_t, tok, cfg, layer_idx)
            rn = extract_reps(mdl, next_t, tok, cfg, layer_idx)
            reps_anc[name] = ra

            cg = float(F.cosine_similarity(ra, rg, dim=-1).mean().item())
            cb = float(F.cosine_similarity(ra, rb, dim=-1).mean().item())
            cn = float(F.cosine_similarity(ra, rn, dim=-1).mean().item())
            per_model[name].append({"seed": sd, "cos_good": round(cg, 4), "cos_bad": round(cb, 4), "margin": round(cg - cb, 4), "cos_next": round(cn, 4)})

        cross_cka.append(linear_cka(reps_anc["GuppyLM_baseline"], reps_anc["MorbLM_v0.4b_sft"]))
        cross_proc.append(procrustes_cosine(reps_anc["GuppyLM_baseline"], reps_anc["MorbLM_v0.4b_sft"]))

    summary = {}
    for name, rows in per_model.items():
        summary[name] = {
            "cos_good_mean": round(statistics.mean(r["cos_good"] for r in rows), 4),
            "cos_bad_mean": round(statistics.mean(r["cos_bad"] for r in rows), 4),
            "discriminability_margin_mean": round(statistics.mean(r["margin"] for r in rows), 4),
            "cos_next_mean": round(statistics.mean(r["cos_next"] for r in rows), 4),
        }

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 15 — Predictive Representation Geometry (PRH-001, 3 seeds, L5)",
        "seeds": seeds,
        "layer": layer_idx,
        "summary": summary,
        "cross_model_anchor_alignment": {
            "linear_cka_mean": round(statistics.mean(cross_cka), 4),
            "procrustes_aligned_cosine_mean": round(statistics.mean(cross_proc), 4),
        },
        "per_seed": per_model,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage15_predictive_geometry.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "cross_model": report["cross_model_anchor_alignment"], "wall_sec": report["wall_sec"]}, indent=2))


if __name__ == "__main__":
    main()
