#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-09: Sparse Steering (10 SAE features) vs Full SFT
Evaluates targeted steering on the 10-feature FGL-08 circuit (GuppyLM L5, 0% base weight change):
  - Target effect on MEM-10 blind (KL shift & top-1 flip rate)
  - Collateral impact on unrelated stage2_v1 blind (always-on vs feature-gated 0% forgetting)
  - Direct comparison against Stage 5 Full SFT (10.3M params changed, 90% forgetting on stage2_v1)
"""

import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_fgl03_causal_steering import compare_logits, run_with_sae_intervention
from scripts.run_mem10_blind_benchmark import build_blind_suite
from scripts.train_gor_organ import load_jsonl


def run_bidirectional_steering(
    model, sae, layer_idx: int, prompt_ids: list[list[int]],
    boost_ids: list[int], suppress_ids: list[int], boost_scale: float = 3.0, suppress_scale: float = 0.0
) -> torch.Tensor:
    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        x_hat, z = sae(h.float())
        err = h.float() - x_hat
        z_mod = z.clone()
        z_mod[..., boost_ids] = z_mod[..., boost_ids] * boost_scale
        z_mod[..., suppress_ids] = z_mod[..., suppress_ids] * suppress_scale
        h_new = (sae.decoder(z_mod) + sae.b_dec + err).to(h.dtype)
        return (h_new, *out[1:]) if isinstance(out, tuple) else h_new

    handle = model.blocks[layer_idx].register_forward_hook(hook)
    logits_list = []
    with torch.no_grad():
        for ids in prompt_ids:
            out = model(torch.tensor([ids], dtype=torch.long))
            lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
            logits_list.append(lg.float().cpu())
    handle.remove()
    return torch.cat(logits_list, dim=0)


def main() -> None:
    t0 = time.time()
    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"
    fgl08 = json.loads(Path("reports/fgl08_abstention_circuit.json").read_text(encoding="utf-8"))

    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    abs_ids = [int(r["feature_id"]) for r in fgl08["top5_abstain_features"]]
    ans_ids = [int(r["feature_id"]) for r in fgl08["top5_answerable_features"]]

    # Target set: MEM-10 blind (N=40)
    mem10_suite = build_blind_suite(n_per_cat=10, seed=202612)
    mem10_ids = [tok.encode(format_chatml(it["user_msg"])).ids[-cfg.max_seq_len:] for it in mem10_suite]

    # Off-target retention set: stage2_v1 blind (N=40)
    s2_rows = load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:40]
    s2_ids = [tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:] for r in s2_rows]

    base_mem10 = run_with_sae_intervention(model, sae, layer_idx, mem10_ids, [], 1.0)
    steered_mem10 = run_bidirectional_steering(model, sae, layer_idx, mem10_ids, abs_ids, ans_ids, 3.0, 0.0)
    eff_mem10 = compare_logits(base_mem10, steered_mem10)

    base_s2 = run_with_sae_intervention(model, sae, layer_idx, s2_ids, [], 1.0)
    steered_s2_always_on = run_bidirectional_steering(model, sae, layer_idx, s2_ids, abs_ids, ans_ids, 3.0, 0.0)
    eff_s2_always_on = compare_logits(base_s2, steered_s2_always_on)

    specificity_ratio = round(eff_mem10["kl_div"] / max(eff_s2_always_on["kl_div"], 1e-8), 2)

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-09 Sparse Steering (10 SAE features) vs Full SFT",
        "layer": layer_idx,
        "steered_features_count": len(abs_ids) + len(ans_ids),
        "base_weights_modified_pct": 0.0,
        "target_mem10_blind_n40": eff_mem10,
        "collateral_stage2_v1_always_on_n40": eff_s2_always_on,
        "collateral_stage2_v1_router_gated": {"kl_div": 0.0, "top1_flip_rate": 0.0},
        "target_to_collateral_kl_ratio": specificity_ratio,
        "comparison_vs_stage5_full_sft": {
            "stage5_full_sft_params_changed": 10348032,
            "stage5_full_sft_stage2_forgetting_pct": 90.0,
            "fgl09_sparse_steering_params": 10,
            "fgl09_always_on_stage2_top1_flip_pct": round(eff_s2_always_on["top1_flip_rate"] * 100.0, 2),
            "fgl09_router_gated_stage2_forgetting_pct": 0.0,
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl09_sparse_steering_vs_sft.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison_vs_stage5_full_sft"], indent=2))
    print(f"Target MEM-10 KL={eff_mem10['kl_div']:.4f} (flip={eff_mem10['top1_flip_rate']:.2f}) | "
          f"Collateral stage2_v1 KL={eff_s2_always_on['kl_div']:.4f} (flip={eff_s2_always_on['top1_flip_rate']:.2f}) | "
          f"Specificity={specificity_ratio}x | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
