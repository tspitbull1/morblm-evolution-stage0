#!/usr/bin/env python3
"""
Stage 14.3 (PPI-03) — Cross-Model Socket Transfer (GuppyLM -> MorbLM -> Qwen2.5-0.5B)
Freezes the 10-neuron auto-extracted organ from Stage 14.2 (GuppyLM L5) and tests transfer to:
  1. MorbLM_v0.4b_sft (d=384): Zero-shot vs Procrustes vs Linear Socket vs Random-Organ+Socket
  2. Qwen/Qwen2.5-0.5B-Instruct (d=896, 3rd architecture): Linear Socket -> Frozen Guppy Organ
     vs Random-Organ+Socket (matched-parameter control) across 3 unseen blind seeds.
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
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_fgl08_abstention_circuit import extract_mem10_last_acts
from scripts.run_mem10_blind_benchmark import build_blind_suite
from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan, fit_organ


def extract_hf_last_acts(model_id: str, items: list[dict]) -> torch.Tensor:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    mdl.eval()
    reps = []
    with torch.no_grad():
        for it in items:
            ids = tok(it["user_msg"], return_tensors="pt", truncation=True, max_length=256)["input_ids"]
            out = mdl(ids, output_hidden_states=True)
            reps.append(out.hidden_states[-1][:, -1, :].float().cpu())
    return torch.cat(reps, dim=0)


def fit_socket(x_src: torch.Tensor, x_tgt: torch.Tensor, seed: int = 42) -> nn.Linear:
    """Fits a linear Socket mapping target-model activations -> GuppyLM L5 space via MSE on anchors."""
    torch.manual_seed(seed)
    socket = nn.Linear(x_src.size(1), x_tgt.size(1))
    opt = torch.optim.AdamW(socket.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(250):
        opt.zero_grad()
        F.mse_loss(socket(x_src), x_tgt).backward()
        opt.step()
    socket.eval()
    return socket


def fit_procrustes(x_src: torch.Tensor, x_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu_s, mu_t = x_src.mean(dim=0, keepdim=True), x_tgt.mean(dim=0, keepdim=True)
    u, _, vh = torch.linalg.svd((x_src - mu_s).T @ (x_tgt - mu_t), full_matrices=False)
    return mu_s, mu_t, u @ vh


def eval_organ(organ: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return round(float(((organ(x) > 0.0).long() == y).float().mean().item()), 4)


def main() -> None:
    t0 = time.time()
    blind_seeds = [202612, 202677, 202699]
    abstain_cats = {"insufficient_evidence", "contested_conflict"}

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    morb_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"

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

    # 1. Build & freeze donor organ on GuppyLM (train seed 202601)
    tr_suite = build_blind_suite(n_per_cat=20, seed=202601)  # N=80 anchors
    y_tr = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr_suite], dtype=torch.long)
    xg_tr, _ = extract_mem10_last_acts(guppy, tr_suite, tok, cfg, layer_idx)
    xm_tr, _ = extract_mem10_last_acts(morb, tr_suite, tok, cfg, layer_idx)

    with torch.no_grad():
        _, z_tr = sae(xg_tr)
        diff = z_tr[y_tr == 1].mean(dim=0) - z_tr[y_tr == 0].mean(dim=0)
        auto_ids = torch.topk(diff, k=5).indices.tolist() + torch.topk(-diff, k=5).indices.tolist()
        donor_organ = ExtractedFeatureOrgan(
            sae.b_dec.data, sae.encoder.weight.data[auto_ids], sae.encoder.bias.data[auto_ids]
        )
    fit_organ(donor_organ, xg_tr, y_tr, seed=42)
    for p in donor_organ.parameters():
        p.requires_grad_(False)

    # Matched-parameter random frozen organ control
    torch.manual_seed(999)
    rand_organ = ExtractedFeatureOrgan(
        torch.zeros_like(sae.b_dec.data),
        torch.randn_like(sae.encoder.weight.data[auto_ids]) * 0.1,
        torch.zeros_like(sae.encoder.bias.data[auto_ids]),
    )
    for p in rand_organ.parameters():
        p.requires_grad_(False)

    # 2. Align MorbLM -> GuppyLM via Procrustes & Linear Socket (unsupervised on anchor activations)
    mu_m, mu_g, r_mg = fit_procrustes(xm_tr, xg_tr)
    sock_morb = fit_socket(xm_tr, xg_tr, seed=42)

    morb_res = {"zero_shot": [], "procrustes": [], "socket_donor": [], "socket_random_organ": []}
    for sd in blind_seeds:
        bl = build_blind_suite(n_per_cat=15, seed=sd)
        y_bl = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in bl], dtype=torch.long)
        xm_bl, _ = extract_mem10_last_acts(morb, bl, tok, cfg, layer_idx)
        morb_res["zero_shot"].append(eval_organ(donor_organ, xm_bl, y_bl))
        morb_res["procrustes"].append(eval_organ(donor_organ, (xm_bl - mu_m) @ r_mg + mu_g, y_bl))
        with torch.no_grad():
            xm_aligned = sock_morb(xm_bl)
        morb_res["socket_donor"].append(eval_organ(donor_organ, xm_aligned, y_bl))
        morb_res["socket_random_organ"].append(eval_organ(rand_organ, xm_aligned, y_bl))

    morb_summary = {k: round(statistics.mean(v), 4) for k, v in morb_res.items()}
    print(f"[Guppy -> MorbLM_v0.4b] {morb_summary}", flush=True)

    # 3. Third independent architecture: Qwen/Qwen2.5-0.5B-Instruct (d=896 -> 384)
    qwen_summary = {"status": "skipped"}
    try:
        qwen_id = "Qwen/Qwen2.5-0.5B-Instruct"
        xq_tr = extract_hf_last_acts(qwen_id, tr_suite)
        sock_qwen = fit_socket(xq_tr, xg_tr, seed=42)

        qwen_res = {"socket_donor": [], "socket_random_organ": []}
        for sd in blind_seeds:
            bl = build_blind_suite(n_per_cat=15, seed=sd)
            y_bl = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in bl], dtype=torch.long)
            xq_bl = extract_hf_last_acts(qwen_id, bl)
            with torch.no_grad():
                xq_aligned = sock_qwen(xq_bl)
            qwen_res["socket_donor"].append(eval_organ(donor_organ, xq_aligned, y_bl))
            qwen_res["socket_random_organ"].append(eval_organ(rand_organ, xq_aligned, y_bl))

        qwen_summary = {
            "model": qwen_id,
            "socket_donor_mean": round(statistics.mean(qwen_res["socket_donor"]), 4),
            "socket_random_organ_mean": round(statistics.mean(qwen_res["socket_random_organ"]), 4),
            "transfer_gain_pp": round((statistics.mean(qwen_res["socket_donor"]) - statistics.mean(qwen_res["socket_random_organ"])) * 100.0, 2),
        }
        print(f"[Guppy -> Qwen2.5-0.5B] {qwen_summary}", flush=True)
    except Exception as e:
        qwen_summary = {"status": "error", "error": str(e)}
        print(f"[Guppy -> Qwen2.5-0.5B] error: {e}", flush=True)

    morb_gain = round((morb_summary["socket_donor"] - morb_summary["socket_random_organ"]) * 100.0, 2)
    qwen_ok = isinstance(qwen_summary.get("transfer_gain_pp"), (int, float)) and qwen_summary["transfer_gain_pp"] > 10.0

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 14.3 (PPI-03) — Cross-Model Socket Transfer (GuppyLM -> MorbLM -> Qwen2.5-0.5B)",
        "blind_seeds": blind_seeds,
        "donor_organ_source": "GuppyLM_baseline L5 (Stage 14.2 frozen 10-neuron organ)",
        "morb_transfer": {**morb_summary, "transfer_gain_pp": morb_gain},
        "qwen_transfer": qwen_summary,
        "overall_verdict": "PASS" if (morb_gain > 10.0 and qwen_ok) else "PARTIAL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage14_3_cross_model_transfer.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Verdict: {report['overall_verdict']} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
