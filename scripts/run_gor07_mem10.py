#!/usr/bin/env python3
"""
Stage 12 (GOR-07): Blind Generalization of GOR-04 Organ on external MEM-10 Blind (N=360).
Compares frozen MorbLM_v0.4b_sft baseline vs MorbLM_v0.4b_sft + GOR-04 (Donor Core + Socket).
"""

import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_gor04_socket_control import train_socket_only
from scripts.run_mem10_blind_benchmark import build_blind_suite, clean_pred, score_predictions
from scripts.train_gor_organ import GeometricOrgan, attach_organ, load_jsonl


def run_loaded_on_suite(mdl, tok, cfg, suite: list[dict], max_new: int = 48) -> list[str]:
    mdl.eval()
    preds = []
    with torch.no_grad():
        for idx, item in enumerate(suite, 1):
            raw_p = item.get("prompt") or item.get("user_prompt") or item.get("query") or item.get("text") or (item["messages"][1]["content"] if "messages" in item else str(item))
            p_ids = tok.encode(format_chatml(raw_p)).ids[-cfg.max_seq_len:]
            cur = torch.tensor([p_ids], dtype=torch.long)
            gen = []
            for _ in range(max_new):
                out = mdl(cur[:, -cfg.max_seq_len:])
                lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                if nxt == 2:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            preds.append(clean_pred(tok.decode(gen)))
            if idx % 120 == 0:
                print(f"  progress {idx}/{len(suite)}", flush=True)
    return preds


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    target_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    organ_p = Path.home() / "CGE_DATA/validated_models/GOR02_binary_L5_r48.pt"
    train_rows = load_jsonl(Path("datasets/stage12_binary_v1/train.jsonl"))

    target, cfg, tok, *_ = load_guppy(str(target_p))
    for p in target.parameters():
        p.requires_grad_(False)

    ckpt = torch.load(str(organ_p), map_location=device, weights_only=False)
    donor_organ = GeometricOrgan(d_model=ckpt["d_model"], rank=ckpt["rank"]).to(device)
    donor_organ.load_state_dict(ckpt["state_dict"])
    layer = int(ckpt["layer"])

    # Reproduce exact GOR-04 socket alignment (seed=42)
    aligned_organ, n_sock = train_socket_only(target, donor_organ, layer, list(train_rows), tok, cfg, device, seed=42)

    suite = build_blind_suite(n_per_cat=90, seed=202612)
    print(f"[GOR-07] Evaluating MorbLM_v0.4b_sft + GOR-04 on MEM-10 Blind (N={len(suite)})...", flush=True)

    h = attach_organ(target, aligned_organ, layer)
    preds_gor = run_loaded_on_suite(target, tok, cfg, suite, max_new=48)
    h.remove()

    metrics_gor = score_predictions(suite, preds_gor)

    # Load baseline reference from Stage 4b report if present
    base_ref = json.loads(Path("reports/stage4b_mem10_blind.json").read_text(encoding="utf-8"))["metrics"]

    report = {
        "experiment": "Stage 12 — GOR-07 Blind Generalization on MEM-10 (N=360)",
        "target": str(target_p),
        "organ": str(organ_p),
        "layer": layer,
        "socket_trainable_params": n_sock,
        "base_weights_modified_pct": 0.0,
        "baseline_mem10": {
            "strict_exact": base_ref["strict_exact"],
            "value_exact": base_ref["value_exact"],
            "abstain_exact": base_ref["abstain_exact"],
            "validator_e2e": base_ref["validator_e2e"],
        },
        "gor04_mem10": {
            "strict_exact": metrics_gor["strict_exact"],
            "value_exact": metrics_gor["value_exact"],
            "abstain_exact": metrics_gor["abstain_exact"],
            "validator_e2e": metrics_gor["validator_e2e"],
            "by_category": metrics_gor["by_category"],
        },
        "delta_strict_exact": round(metrics_gor["strict_exact"] - base_ref["strict_exact"], 4),
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage12_gor07_mem10.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
