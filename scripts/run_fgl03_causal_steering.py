#!/usr/bin/env python3
"""
Feature Geometry Lab — FGL-03: Causal Steering & Ablation via FGL-01 SAE (GuppyLM L5)
Tests whether ablating (0x) or amplifying (3x) top-5 domain-selective features from FGL-02
causes stronger logit shifts (KL divergence & top-1 flip rate) than 5 random live features.
"""

import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.train_gor_organ import load_jsonl


def run_with_sae_intervention(model, sae, layer_idx: int, prompt_ids: list[list[int]], feat_ids: list[int], scale: float) -> torch.Tensor:
    """Returns last-token logits [N, vocab] under SAE feature scaling (residual-preserving)."""
    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        x_hat, z = sae(h.float())
        err = h.float() - x_hat  # preserve SAE reconstruction error
        z_mod = z.clone()
        z_mod[..., feat_ids] = z_mod[..., feat_ids] * scale
        h_new = (sae.decoder(z_mod) + sae.b_dec + err).to(h.dtype)
        return (h_new, *out[1:]) if isinstance(out, tuple) else h_new

    handle = model.blocks[layer_idx].register_forward_hook(hook) if feat_ids else None
    logits_list = []
    with torch.no_grad():
        for ids in prompt_ids:
            out = model(torch.tensor([ids], dtype=torch.long))
            lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
            logits_list.append(lg.float().cpu())
    if handle is not None:
        handle.remove()
    return torch.cat(logits_list, dim=0)


def compare_logits(base_lg: torch.Tensor, mod_lg: torch.Tensor) -> dict:
    p_base = F.softmax(base_lg, dim=-1)
    log_p_base = F.log_softmax(base_lg, dim=-1)
    log_p_mod = F.log_softmax(mod_lg, dim=-1)
    kl = float(F.kl_div(log_p_mod, p_base, reduction="batchmean").item())
    flip_rate = float((base_lg.argmax(dim=-1) != mod_lg.argmax(dim=-1)).float().mean().item())
    return {"kl_div": round(kl, 6), "top1_flip_rate": round(flip_rate, 4)}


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

    domains = {
        "stage2_facts": load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:30],
        "stage12_binary": load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:30],
        "stage5_reasoning": load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:30],
    }

    # Pool of other domain features for fair random live control
    all_atlas_feats = sorted({r["feature_id"] for d in atlas["top_selective_features"].values() for r in d})

    results = {}
    for name, rows in domains.items():
        prompt_ids = [tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:] for r in rows]
        top5 = [r["feature_id"] for r in atlas["top_selective_features"][name][:5]]
        ctrl5 = [f for f in all_atlas_feats if f not in top5][:5]

        base_lg = run_with_sae_intervention(model, sae, layer_idx, prompt_ids, [], 1.0)
        abl_top = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, prompt_ids, top5, 0.0))
        abl_ctrl = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, prompt_ids, ctrl5, 0.0))
        amp_top = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, prompt_ids, top5, 3.0))
        amp_ctrl = compare_logits(base_lg, run_with_sae_intervention(model, sae, layer_idx, prompt_ids, ctrl5, 3.0))

        results[name] = {
            "top5_features": top5,
            "control5_features": ctrl5,
            "ablation_0x_top5": abl_top,
            "ablation_0x_control5": abl_ctrl,
            "amplify_3x_top5": amp_top,
            "amplify_3x_control5": amp_ctrl,
            "causal_ratio_ablation_kl": round(abl_top["kl_div"] / max(abl_ctrl["kl_div"], 1e-8), 2),
            "causal_ratio_amplify_kl": round(amp_top["kl_div"] / max(amp_ctrl["kl_div"], 1e-8), 2),
        }
        print(
            f"[{name:16s}] Abl KL: top5={abl_top['kl_div']:.4f} vs ctrl={abl_ctrl['kl_div']:.4f} "
            f"({results[name]['causal_ratio_ablation_kl']}x) | "
            f"Amp3x KL: top5={amp_top['kl_div']:.4f} vs ctrl={amp_ctrl['kl_div']:.4f} "
            f"({results[name]['causal_ratio_amplify_kl']}x)"
        )

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Feature Geometry Lab — FGL-03 Causal Steering & Ablation (GuppyLM L5)",
        "model": str(guppy_p),
        "sae_checkpoint": str(sae_p),
        "layer": layer_idx,
        "results": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/fgl03_causal_steering.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
