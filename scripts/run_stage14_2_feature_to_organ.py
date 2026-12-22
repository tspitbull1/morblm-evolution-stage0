#!/usr/bin/env python3
"""
Stage 14.2 (PPI-02) — Automatic Feature-to-Organ Extraction (No Manual Weights)
Automatically discovers top-K discriminative SAE features on train split (seed 202601),
extracts their SAE encoder rows into a standalone compact ReLU organ (384 -> K -> 1),
and evaluates across 3 unseen blind seeds (202612, 202677, 202699) vs matched-parameter
random live SAE subspace control.
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_fgl08_abstention_circuit import extract_mem10_last_acts
from scripts.run_mem10_blind_benchmark import build_blind_suite


class ExtractedFeatureOrgan(nn.Module):
    """Standalone compact organ compiled directly from SAE feature rows (frozen projection + linear head)."""
    def __init__(self, b_dec: torch.Tensor, w_rows: torch.Tensor, b_rows: torch.Tensor):
        super().__init__()
        self.register_buffer("b_dec", b_dec.clone())
        self.register_buffer("w_proj", w_rows.clone())  # [K, 384]
        self.register_buffer("b_proj", b_rows.clone())  # [K]
        self.head = nn.Linear(w_rows.size(0), 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.relu(F.linear(h - self.b_dec, self.w_proj, self.b_proj))
        return self.head(z).squeeze(-1)


def fit_organ(organ: ExtractedFeatureOrgan, x_tr: torch.Tensor, y_tr: torch.Tensor, seed: int = 42) -> None:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(organ.head.parameters(), lr=3e-2, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(150):
        opt.zero_grad()
        bce(organ(x_tr), y_tr.float()).backward()
        opt.step()
    organ.eval()


def main() -> None:
    t0 = time.time()
    blind_seeds = [202612, 202677, 202699]
    abstain_cats = {"insufficient_evidence", "contested_conflict"}

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"

    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    # Automatic discovery strictly on train split (seed 202601)
    tr_suite = build_blind_suite(n_per_cat=40, seed=202601)
    y_tr = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr_suite], dtype=torch.long)
    x_tr, _ = extract_mem10_last_acts(model, tr_suite, tok, cfg, layer_idx)

    with torch.no_grad():
        _, z_tr = sae(x_tr)
        diff = z_tr[y_tr == 1].mean(dim=0) - z_tr[y_tr == 0].mean(dim=0)
        auto_ids = torch.topk(diff, k=5).indices.tolist() + torch.topk(-diff, k=5).indices.tolist()
        live_pool = [i for i in torch.where((z_tr > 1e-4).float().mean(dim=0) > 0.05)[0].tolist() if i not in auto_ids]

        auto_organ = ExtractedFeatureOrgan(
            sae.b_dec.data, sae.encoder.weight.data[auto_ids], sae.encoder.bias.data[auto_ids]
        )
    fit_organ(auto_organ, x_tr, y_tr, seed=42)

    auto_scores, ctrl_scores = {}, {}
    for sd in blind_seeds:
        bl_suite = build_blind_suite(n_per_cat=30, seed=sd)
        y_bl = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in bl_suite], dtype=torch.long)
        x_bl, _ = extract_mem10_last_acts(model, bl_suite, tok, cfg, layer_idx)

        with torch.no_grad():
            acc_auto = float(((auto_organ(x_bl) > 0.0).long() == y_bl).float().mean().item())
        auto_scores[str(sd)] = round(acc_auto, 4)

        # Matched-parameter random live SAE subspace control (fresh random subspace per seed)
        rng = random.Random(sd)
        rand_ids = rng.sample(live_pool, k=len(auto_ids))
        with torch.no_grad():
            ctrl_organ = ExtractedFeatureOrgan(
                sae.b_dec.data, sae.encoder.weight.data[rand_ids], sae.encoder.bias.data[rand_ids]
            )
        fit_organ(ctrl_organ, x_tr, y_tr, seed=sd)
        with torch.no_grad():
            acc_ctrl = float(((ctrl_organ(x_bl) > 0.0).long() == y_bl).float().mean().item())
        ctrl_scores[str(sd)] = round(acc_ctrl, 4)

    mean_auto = round(statistics.mean(auto_scores.values()), 4)
    mean_ctrl = round(statistics.mean(ctrl_scores.values()), 4)
    gain_pp = round((mean_auto - mean_ctrl) * 100.0, 2)

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 14.2 (PPI-02) — Automatic Feature-to-Organ Extraction (3 seeds)",
        "auto_discovered_feature_ids": auto_ids,
        "trainable_head_params": sum(p.numel() for p in auto_organ.head.parameters()),
        "total_standalone_organ_floats": int(auto_organ.b_dec.numel() + auto_organ.w_proj.numel() + auto_organ.b_proj.numel() + 11),
        "auto_organ_3seed": {"per_seed": auto_scores, "mean": mean_auto, "std": round(statistics.stdev(auto_scores.values()), 4)},
        "matched_random_control_3seed": {"per_seed": ctrl_scores, "mean": mean_ctrl, "std": round(statistics.stdev(ctrl_scores.values()), 4)},
        "gain_over_matched_control_pp": gain_pp,
        "overall_verdict": "PASS" if gain_pp >= 10.0 else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage14_2_feature_to_organ.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": report["overall_verdict"],
        "auto_mean": mean_auto,
        "ctrl_mean": mean_ctrl,
        "gain_pp": gain_pp,
        "wall_sec": report["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
