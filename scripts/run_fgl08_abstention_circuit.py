#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-08: Abstention & Hallucination Circuit on MEM-10 (GuppyLM L5)
Identifies SAE features selective for ABSTAIN (insufficient_evidence / contested_conflict)
vs ANSWERABLE (numeric_direct / temporal_transition) on MEM-10, evaluates a 6-param linear
abstention detector on a blind split, and measures causal KL shift under ablation/amplification.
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
from scripts.run_fgl03_causal_steering import compare_logits, run_with_sae_intervention
from scripts.run_mem10_blind_benchmark import build_blind_suite


def extract_mem10_last_acts(model, items: list[dict], tok, cfg, layer_idx: int) -> tuple[torch.Tensor, list[list[int]]]:
    acts = []
    prompt_ids = []

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[:, -1, :].detach().float().cpu())

    h_reg = model.blocks[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        for it in items:
            ids = tok.encode(format_chatml(it["user_msg"])).ids[-cfg.max_seq_len:]
            prompt_ids.append(ids)
            model(torch.tensor([ids], dtype=torch.long))
    h_reg.remove()
    return torch.cat(acts, dim=0), prompt_ids


def train_binary_probe(x_tr: torch.Tensor, y_tr: torch.Tensor, x_bl: torch.Tensor, y_bl: torch.Tensor) -> dict:
    torch.manual_seed(42)
    clf = nn.Linear(x_tr.size(1), 1)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-2, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(150):
        opt.zero_grad()
        bce(clf(x_tr).squeeze(-1), y_tr.float()).backward()
        opt.step()
    clf.eval()
    with torch.no_grad():
        preds = (clf(x_bl).squeeze(-1) > 0.0).long()
        acc = float((preds == y_bl).float().mean().item())
    return {"params": sum(p.numel() for p in clf.parameters()), "blind_accuracy": round(acc, 4)}


def main() -> None:
    t0 = time.time()
    random.seed(42)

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

    # Disjoint train/blind MEM-10 splits via different seeds
    tr_suite = build_blind_suite(n_per_cat=40, seed=202601)
    bl_suite = build_blind_suite(n_per_cat=30, seed=202612)

    abstain_cats = {"insufficient_evidence", "contested_conflict"}
    y_tr = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr_suite], dtype=torch.long)
    y_bl = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in bl_suite], dtype=torch.long)

    x_tr, _ = extract_mem10_last_acts(model, tr_suite, tok, cfg, layer_idx)
    x_bl, bl_ids = extract_mem10_last_acts(model, bl_suite, tok, cfg, layer_idx)

    with torch.no_grad():
        _, z_tr = sae(x_tr)
        _, z_bl = sae(x_bl)

    mean_abs = z_tr[y_tr == 1].mean(dim=0)
    mean_ans = z_tr[y_tr == 0].mean(dim=0)
    diff = mean_abs - mean_ans

    top_abs_v, top_abs_i = torch.topk(diff, k=5)
    top_ans_v, top_ans_i = torch.topk(-diff, k=5)

    abs_ids = top_abs_i.tolist()
    ans_ids = top_ans_i.tolist()
    live_pool = [i for i in torch.where((z_tr > 1e-4).float().mean(dim=0) > 0.05)[0].tolist() if i not in abs_ids and i not in ans_ids]
    ctrl_ids = random.sample(live_pool, k=5)

    probe_abs = train_binary_probe(z_tr[:, abs_ids], y_tr, z_bl[:, abs_ids], y_bl)
    probe_both = train_binary_probe(z_tr[:, abs_ids + ans_ids], y_tr, z_bl[:, abs_ids + ans_ids], y_bl)
    probe_ctrl = train_binary_probe(z_tr[:, ctrl_ids], y_tr, z_bl[:, ctrl_ids], y_bl)

    # Causal check on blind ABSTAIN prompts (N=40)
    abs_bl_ids = [ids for ids, y in zip(bl_ids, y_bl.tolist()) if y == 1][:40]
    base_lg = run_with_sae_intervention(model, sae, layer_idx, abs_bl_ids, [], 1.0)
    abl_top = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, abs_bl_ids, abs_ids, 0.0))
    abl_ctrl = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, abs_bl_ids, ctrl_ids, 0.0))
    amp_top = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, abs_bl_ids, abs_ids, 3.0))
    amp_ctrl = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, abs_bl_ids, ctrl_ids, 3.0))

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-08 Abstention & Hallucination Circuit (MEM-10, GuppyLM L5)",
        "layer": layer_idx,
        "top5_abstain_features": [{"feature_id": int(i), "selectivity": round(float(v), 4)} for i, v in zip(abs_ids, top_abs_v.tolist())],
        "top5_answerable_features": [{"feature_id": int(i), "selectivity": round(float(v), 4)} for i, v in zip(ans_ids, top_ans_v.tolist())],
        "abstention_detector_blind": {
            "top5_abstain_6_params": probe_abs,
            "top10_circuit_11_params": probe_both,
            "random5_control_6_params": probe_ctrl,
        },
        "causal_abstain_prompts": {
            "ablation_0x_top5": abl_top,
            "ablation_0x_ctrl5": abl_ctrl,
            "amplify_3x_top5": amp_top,
            "amplify_3x_ctrl5": amp_ctrl,
            "causal_ratio_ablation_kl": round(abl_top["kl_div"] / max(abl_ctrl["kl_div"], 1e-8), 2),
            "causal_ratio_amplify_kl": round(amp_top["kl_div"] / max(amp_ctrl["kl_div"], 1e-8), 2),
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl08_abstention_circuit.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["abstention_detector_blind"], indent=2))
    print(json.dumps(report["causal_abstain_prompts"], indent=2))
    print(f"Top-5 ABSTAIN: {abs_ids} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
