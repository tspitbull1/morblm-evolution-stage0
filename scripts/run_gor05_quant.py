#!/usr/bin/env python3
"""
Stage 12 (GOR-05): INT8 Quantization of Portable Geometric Organ
Compares FP32 (~165 KB) vs symmetric per-tensor INT8 (~41 KB) on frozen GuppyLM_baseline.
"""

import copy
import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import load_guppy
from scripts.train_gor_organ import GeometricOrgan, attach_organ, evaluate, load_jsonl


def quantize_organ_int8_fake(organ: GeometricOrgan) -> tuple[GeometricOrgan, int]:
    """Symmetric per-tensor INT8 quantize-dequantize; returns quantized organ and payload bytes."""
    q_org = copy.deepcopy(organ)
    total_bytes = 0
    with torch.no_grad():
        for name, p in q_org.named_parameters():
            if p.ndim >= 2:
                max_abs = p.abs().max().clamp_min(1e-8)
                scale = max_abs / 127.0
                q = torch.clamp(torch.round(p / scale), -127, 127).to(torch.int8)
                p.copy_(q.float() * scale)
                total_bytes += q.numel() + 4  # int8 weights + 1 fp32 scale
            else:
                total_bytes += p.numel() * 4  # biases / scalar scale kept in fp32
    return q_org, total_bytes


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    donor_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    organ_p = Path.home() / "CGE_DATA/validated_models/GOR02_binary_L5_r48.pt"
    blind_p = Path("datasets/stage12_binary_v1/blind.jsonl")

    donor, cfg, tok, *_ = load_guppy(str(donor_p))
    for p in donor.parameters():
        p.requires_grad_(False)

    ckpt = torch.load(str(organ_p), map_location=device, weights_only=False)
    organ_fp32 = GeometricOrgan(d_model=ckpt["d_model"], rank=ckpt["rank"]).to(device)
    organ_fp32.load_state_dict(ckpt["state_dict"])
    organ_fp32.eval()
    layer = int(ckpt["layer"])

    fp32_bytes = sum(p.numel() * 4 for p in organ_fp32.parameters())
    organ_int8, int8_bytes = quantize_organ_int8_fake(organ_fp32)

    rows = load_jsonl(blind_p)

    h1 = attach_organ(donor, organ_fp32, layer)
    res_fp32 = evaluate(donor, rows, tok, cfg, device, max_examples=100)
    h1.remove()

    h2 = attach_organ(donor, organ_int8, layer)
    res_int8 = evaluate(donor, rows, tok, cfg, device, max_examples=100)
    h2.remove()

    report = {
        "experiment": "Stage 12 — GOR-05 INT8 Organ Quantization",
        "donor": str(donor_p),
        "organ": str(organ_p),
        "layer": layer,
        "fp32_kb": round(fp32_bytes / 1024, 2),
        "int8_kb": round(int8_bytes / 1024, 2),
        "compression_ratio": round(fp32_bytes / max(1, int8_bytes), 2),
        "metrics_fp32": res_fp32,
        "metrics_int8": res_int8,
        "delta_strict_exact": round(res_int8["strict_exact"] - res_fp32["strict_exact"], 4),
        "delta_loss": round(res_int8["loss"] - res_fp32["loss"], 6),
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage12_gor05_quant.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
