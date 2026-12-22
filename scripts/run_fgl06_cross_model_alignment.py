#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-06: Cross-Model Feature Alignment (GuppyLM_baseline vs MorbLM_v0.4b_sft)
Projects layer_5 activations of both models through GuppyLM's FGL-01 SAE and measures:
  - Reconstruction transfer cosine on MorbLM_v0.4b
  - Per-feature activation correlation across live features
  - Survival & selectivity preservation of FGL-02 top domain features (F973, F982, F265)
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


def main() -> None:
    t0 = time.time()
    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    morb_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"
    atlas = json.loads(Path("reports/fgl02_feature_atlas.json").read_text(encoding="utf-8"))

    guppy, cfg, tok, *_ = load_guppy(str(guppy_p))
    morb, _, _, *_ = load_guppy(str(morb_p))
    for m in (guppy, morb):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    domains = {
        "stage2_facts": load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:30],
        "stage12_binary": load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:30],
        "stage5_reasoning": load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:30],
    }

    z_g_all, z_m_all = [], []
    x_g_all, x_m_all = [], []
    mean_g, mean_m = {}, {}

    with torch.no_grad():
        for dname, rows in domains.items():
            xg = collect_token_acts(guppy, rows, tok, cfg, layer_idx, max_tokens=1024)
            xm = collect_token_acts(morb, rows, tok, cfg, layer_idx, max_tokens=1024)
            n = min(xg.size(0), xm.size(0))
            xg, xm = xg[:n], xm[:n]

            xh_g, zg = sae(xg)
            xh_m, zm = sae(xm)

            x_g_all.append((xg, xh_g))
            x_m_all.append((xm, xh_m))
            z_g_all.append(zg)
            z_m_all.append(zm)
            mean_g[dname] = zg.mean(dim=0)
            mean_m[dname] = zm.mean(dim=0)

        xg_cat = torch.cat([p[0] for p in x_g_all], dim=0)
        xhg_cat = torch.cat([p[1] for p in x_g_all], dim=0)
        xm_cat = torch.cat([p[0] for p in x_m_all], dim=0)
        xhm_cat = torch.cat([p[1] for p in x_m_all], dim=0)

        zg_cat = torch.cat(z_g_all, dim=0)
        zm_cat = torch.cat(z_m_all, dim=0)

        cos_g = float(F.cosine_similarity(xg_cat, xhg_cat, dim=-1).mean().item())
        cos_m = float(F.cosine_similarity(xm_cat, xhm_cat, dim=-1).mean().item())
        act_cos = float(F.cosine_similarity(xg_cat, xm_cat, dim=-1).mean().item())

        # Per-feature cosine similarity across tokens for live GuppyLM features
        live_mask = (zg_cat > 1e-4).float().mean(dim=0) > 0.01
        live_idx = torch.where(live_mask)[0]
        feat_cos = F.cosine_similarity(zg_cat[:, live_idx].T, zm_cat[:, live_idx].T, dim=-1)
        survived_50 = float((feat_cos > 0.5).float().mean().item() * 100.0)
        survived_75 = float((feat_cos > 0.75).float().mean().item() * 100.0)

        # Check FGL-02 top-3 domain features in MorbLM
        names = list(domains.keys())
        domain_survival = {}
        for name in names:
            others_m = torch.stack([mean_m[o] for o in names if o != name], dim=0).max(dim=0).values
            sel_m = mean_m[name] - others_m
            top_feats = []
            for row in atlas["top_selective_features"][name][:3]:
                fid = int(row["feature_id"])
                f_cos = float(F.cosine_similarity(zg_cat[:, fid], zm_cat[:, fid], dim=0).item())
                top_feats.append({
                    "feature_id": fid,
                    "guppy_selectivity": row["selectivity"],
                    "morb_selectivity": round(float(sel_m[fid].item()), 4),
                    "activation_cosine": round(f_cos, 4),
                })
            domain_survival[name] = top_feats

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-06 Cross-Model Feature Alignment (GuppyLM vs MorbLM_v0.4b)",
        "layer": layer_idx,
        "live_guppy_features_checked": int(live_idx.numel()),
        "reconstruction_cosine_guppy": round(cos_g, 4),
        "reconstruction_cosine_morblm_zero_shot": round(cos_m, 4),
        "raw_activation_cosine_guppy_vs_morblm": round(act_cos, 4),
        "live_feature_mean_cosine": round(float(feat_cos.mean().item()), 4),
        "features_survived_cos_gt_0_50_pct": round(survived_50, 2),
        "features_survived_cos_gt_0_75_pct": round(survived_75, 2),
        "domain_top3_survival": domain_survival,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl06_cross_model_alignment.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "domain_top3_survival"}, indent=2))
    for k, v in domain_survival.items():
        s = ", ".join(f"F{r['feature_id']}(cos={r['activation_cosine']}, sel:{r['guppy_selectivity']}->{r['morb_selectivity']})" for r in v)
        print(f"[{k:16s}] {s}")


if __name__ == "__main__":
    main()
