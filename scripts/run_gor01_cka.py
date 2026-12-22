#!/usr/bin/env python3
"""GOR-01: Layer-wise Linear CKA between GuppyLM_baseline and MorbLM_v0.4b_sft."""

import json
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    hsic_xy = (x.T @ y).pow(2).sum()
    hsic_xx = (x.T @ x).pow(2).sum()
    hsic_yy = (y.T @ y).pow(2).sum()
    denom = torch.sqrt(hsic_xx * hsic_yy).clamp_min(1e-12)
    return float((hsic_xy / denom).item())


def collect_acts(model, prompts: list[list[int]], n_layers: int) -> list[torch.Tensor]:
    model.eval()
    buf = [[] for _ in range(n_layers)]
    handles = []
    for idx in range(n_layers):
        def make_hook(i):
            def hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                buf[i].append(h[:, -1, :].detach().float().cpu())
            return hook
        handles.append(model.blocks[idx].register_forward_hook(make_hook(idx)))

    with torch.no_grad():
        for ids in prompts:
            x = torch.tensor([ids], dtype=torch.long)
            model(x)

    for h in handles:
        h.remove()
    return [torch.cat(b, dim=0) for b in buf]


def main() -> None:
    t0 = time.time()
    donor_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    target_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    val_p = Path("datasets/stage5_reasoning_v1/validation.jsonl")

    donor, cfg, tok, *_ = load_guppy(str(donor_p))
    target, *_ = load_guppy(str(target_p))

    rows = [json.loads(l) for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()][:64]
    prompts = [tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:] for r in rows]

    n_layers = len(donor.blocks)
    a_donor = collect_acts(donor, prompts, n_layers)
    a_target = collect_acts(target, prompts, n_layers)

    scores = {}
    for i in range(n_layers):
        scores[f"layer_{i}"] = round(linear_cka(a_donor[i], a_target[i]), 6)

    best_layer = max(scores, key=scores.get)
    report = {
        "experiment": "GOR-01 — Layer-wise Linear CKA",
        "donor": str(donor_p),
        "target": str(target_p),
        "n_prompts": len(prompts),
        "cka_by_layer": scores,
        "best_aligned_layer": best_layer,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage12_gor01_cka.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
