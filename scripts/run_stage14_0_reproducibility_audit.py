#!/usr/bin/env python3
"""
Stage 14.0 — Reproducibility, Leakage & Multi-Seed Audit (Passport v2)
Audits:
  1. SHA-256 integrity of frozen checkpoints (GuppyLM_baseline, MorbLM_v0.4b_sft, FGL-01 SAE)
  2. Exact prompt leakage check (train ∩ blind == 0) across stage2_v1, stage12_binary_v1, stage5_reasoning_v1
  3. 3-seed blind reproducibility (seeds 202612, 202677, 202699) for IWS-08 and FGL-08 (11-param circuit)
  4. Deterministic Text Bottleneck check for IWS-07 (IWS-01/02/03)
"""

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_fgl08_abstention_circuit import extract_mem10_last_acts
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.run_iws07_text_bottleneck import SPECS, reconstruct_from_spec
from scripts.run_iws08_mem10_hybrid import solve_mem10_item
from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions
from scripts.train_gor_organ import load_jsonl


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_dataset_leakage(ds_dir: Path) -> dict:
    tr = load_jsonl(ds_dir / "train.jsonl")
    bl = load_jsonl(ds_dir / "blind.jsonl")
    tr_prompts = {r["messages"][1]["content"].strip() for r in tr}
    bl_prompts = {r["messages"][1]["content"].strip() for r in bl}
    overlap = len(tr_prompts & bl_prompts)
    return {
        "train_n": len(tr),
        "blind_n": len(bl),
        "exact_prompt_overlap": overlap,
        "clean": overlap == 0,
    }


def main() -> None:
    t0 = time.time()
    seeds = [202612, 202677, 202699]

    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    morb_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"

    hashes = {
        "GuppyLM_baseline.pt": file_sha256(guppy_p),
        "MorbLM_v0.4b_sft.pt": file_sha256(morb_p),
        "FGL01_sae_guppy_L5_4x.pt": file_sha256(sae_p),
    }

    # 1. Leakage audit
    leakage = {
        name: check_dataset_leakage(Path("datasets") / name)
        for name in ("stage2_v1", "stage12_binary_v1", "stage5_reasoning_v1")
    }

    # 2. IWS-07 deterministic reconstruction check
    eq_net = reconstruct_from_spec("iws01_equality", SPECS["iws01_equality"])
    arith_net = reconstruct_from_spec("iws02_max_delta", SPECS["iws02_max_delta"])
    addsub_net = reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])
    with torch.no_grad():
        iws07_ok = (
            eq_net(torch.tensor([[99.0, 99.0]])).item() > 0.0
            and round(arith_net(torch.tensor([[120.0, 45.0]]))[0, 0].item()) == 120
            and round(addsub_net(torch.tensor([[120.0, 45.0]]))[0, 0].item()) == 165
        )

    # 3. IWS-08 3-seed blind audit (N=120 per seed)
    iws08_per_seed = {}
    for sd in seeds:
        suite = build_blind_suite(n_per_cat=30, seed=sd)
        preds = [solve_mem10_item(it["user_msg"], eq_net, arith_net) for it in suite]
        m = score_predictions(suite, preds)
        iws08_per_seed[str(sd)] = {"strict_exact": m["strict_exact"], "false_accepts": m["false_accepts"]}

    iws08_scores = [v["strict_exact"] for v in iws08_per_seed.values()]

    # 4. FGL-08 11-param ABSTAIN circuit 3-seed blind audit
    fgl08 = json.loads(Path("reports/fgl08_abstention_circuit.json").read_text(encoding="utf-8"))
    circuit_ids = (
        [int(r["feature_id"]) for r in fgl08["top5_abstain_features"]]
        + [int(r["feature_id"]) for r in fgl08["top5_answerable_features"]]
    )

    model, cfg, tok, *_ = load_guppy(str(guppy_p))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    abstain_cats = {"insufficient_evidence", "contested_conflict"}
    tr_suite = build_blind_suite(n_per_cat=40, seed=202601)
    y_tr = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr_suite], dtype=torch.long)
    x_tr, _ = extract_mem10_last_acts(model, tr_suite, tok, cfg, layer_idx)
    with torch.no_grad():
        _, z_tr = sae(x_tr)

    torch.manual_seed(42)
    clf = nn.Linear(len(circuit_ids), 1)
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-2, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(150):
        opt.zero_grad()
        bce(clf(z_tr[:, circuit_ids]).squeeze(-1), y_tr.float()).backward()
        opt.step()
    clf.eval()

    fgl08_per_seed = {}
    for sd in seeds:
        bl_suite = build_blind_suite(n_per_cat=30, seed=sd)
        y_bl = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in bl_suite], dtype=torch.long)
        x_bl, _ = extract_mem10_last_acts(model, bl_suite, tok, cfg, layer_idx)
        with torch.no_grad():
            _, z_bl = sae(x_bl)
            preds = (clf(z_bl[:, circuit_ids]).squeeze(-1) > 0.0).long()
            acc = float((preds == y_bl).float().mean().item())
        fgl08_per_seed[str(sd)] = round(acc, 4)

    fgl08_scores = list(fgl08_per_seed.values())
    fgl08_mean = round(statistics.mean(fgl08_scores), 4)
    fgl08_std = round(statistics.stdev(fgl08_scores), 4)

    gates = {
        "zero_dataset_leakage": all(v["clean"] for v in leakage.values()),
        "iws07_reconstructed_ok": iws07_ok,
        "iws08_3seed_mean_eq_1_0": statistics.mean(iws08_scores) == 1.0,
        "fgl08_3seed_mean_ge_0_88": fgl08_mean >= 0.88,
        "fgl08_3seed_std_le_0_05": fgl08_std <= 0.05,
    }

    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 14.0 — Reproducibility, Leakage & Multi-Seed Audit (Passport v2)",
        "seeds": seeds,
        "checkpoint_sha256": hashes,
        "dataset_leakage_audit": leakage,
        "iws08_3seed_blind": {
            "per_seed": iws08_per_seed,
            "mean": round(statistics.mean(iws08_scores), 4),
        },
        "fgl08_11param_3seed_blind": {
            "per_seed": fgl08_per_seed,
            "mean": fgl08_mean,
            "std": fgl08_std,
        },
        "gates": gates,
        "overall_verdict": "PASS" if all(gates.values()) else "FAIL",
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage14_0_audit.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": report["overall_verdict"],
        "gates": gates,
        "iws08_mean": report["iws08_3seed_blind"]["mean"],
        "fgl08_3seed": report["fgl08_11param_3seed_blind"],
        "wall_sec": report["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
