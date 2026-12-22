#!/usr/bin/env python3
"""
Stage 12 (GOR-06): Multi-Organ Composition via RMSNorm Bus
Attaches two independently trained GeometricOrgans (L4 Reasoning + L5 Binary)
simultaneously to frozen MorbLM_v0.4b_sft and measures interference across 3 tasks.
"""

import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.train_gor_organ import GeometricOrgan, attach_organ, evaluate, load_jsonl


def load_organ(path: Path, device: torch.device) -> tuple[GeometricOrgan, int]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    organ = GeometricOrgan(d_model=ckpt["d_model"], rank=ckpt["rank"]).to(device)
    organ.load_state_dict(ckpt["state_dict"])
    organ.eval()
    return organ, int(ckpt["layer"])


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    target_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    organ_a_p = Path.home() / "CGE_DATA/validated_models/GOR02_reasoning_L4_r48.pt"
    organ_b_p = Path.home() / "CGE_DATA/validated_models/GOR02_binary_L5_r48.pt"

    target, cfg, tok, *_ = load_guppy(str(target_p))
    for p in target.parameters():
        p.requires_grad_(False)

    organ_a, layer_a = load_organ(organ_a_p, device)
    organ_b, layer_b = load_organ(organ_b_p, device)

    tasks = {
        "stage2_v1_blind": load_jsonl(Path("datasets/stage2_v1/blind.jsonl")),
        "stage12_binary_blind": load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl")),
        "stage5_reasoning_blind": load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl")),
    }

    configs = [
        ("baseline_no_organs", []),
        ("only_organ_A_reasoning_L4", [(organ_a, layer_a)]),
        ("only_organ_B_binary_L5", [(organ_b, layer_b)]),
        ("composed_A_plus_B", [(organ_a, layer_a), (organ_b, layer_b)]),
    ]

    results = {}
    for name, active in configs:
        handles = [attach_organ(target, org, lyr) for org, lyr in active]
        res = {}
        for tname, rows in tasks.items():
            res[tname] = evaluate(target, rows, tok, cfg, device, max_examples=60)
        for h in handles:
            h.remove()
        results[name] = res
        print(
            f"[{name:26s}] "
            f"s2={res['stage2_v1_blind']['strict_exact']:.3f} (L={res['stage2_v1_blind']['loss']:.2f}) | "
            f"bin={res['stage12_binary_blind']['strict_exact']:.3f} (L={res['stage12_binary_blind']['loss']:.2f}) | "
            f"reas={res['stage5_reasoning_blind']['strict_exact']:.3f} (L={res['stage5_reasoning_blind']['loss']:.2f})",
            flush=True,
        )

    report = {
        "experiment": "Stage 12 — GOR-06 Multi-Organ Composition (RMSNorm Bus)",
        "target": str(target_p),
        "organ_A": {"path": str(organ_a_p), "layer": layer_a},
        "organ_B": {"path": str(organ_b_p), "layer": layer_b},
        "base_weights_modified_pct": 0.0,
        "results": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage12_gor06_composition.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
