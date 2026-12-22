#!/usr/bin/env python3
"""
Stage 12 (GOR-06b): Gated Router for RMSNorm Bus
Trains a tiny 1.1K-param linear router on layer_3 activations to route between:
  0 = Base MorbLM_v0.4b_sft (organs OFF)
  1 = Organ A (Reasoning, L4)
  2 = Organ B (Binary, L5)
Verifies zero-interference preservation on stage2_v1 while activating organs on demand.
"""

import json
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.train_gor_organ import GeometricOrgan, evaluate, load_jsonl


def load_organ(path: Path, device: torch.device) -> tuple[GeometricOrgan, int]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    organ = GeometricOrgan(d_model=ckpt["d_model"], rank=ckpt["rank"]).to(device)
    organ.load_state_dict(ckpt["state_dict"])
    organ.eval()
    return organ, int(ckpt["layer"])


def extract_prompt_acts(model, rows: list[dict], tok, cfg, layer_idx: int) -> torch.Tensor:
    model.eval()
    acts = []

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[:, -1, :].detach().float().cpu())

    h_reg = model.blocks[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        for r in rows:
            ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
            model(torch.tensor([ids], dtype=torch.long))
    h_reg.remove()
    return torch.cat(acts, dim=0)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    device = torch.device("cpu")

    target_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    organ_a_p = Path.home() / "CGE_DATA/validated_models/GOR02_reasoning_L4_r48.pt"
    organ_b_p = Path.home() / "CGE_DATA/validated_models/GOR02_binary_L5_r48.pt"

    target, cfg, tok, *_ = load_guppy(str(target_p))
    for p in target.parameters():
        p.requires_grad_(False)

    organ_a, layer_a = load_organ(organ_a_p, device)
    organ_b, layer_b = load_organ(organ_b_p, device)

    # 1. Train tiny linear router on layer_3 activations (120 examples per task)
    router_layer = 3
    tr_s2 = load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:120]
    tr_reas = load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl"))[:120]
    tr_bin = load_jsonl(Path("datasets/stage12_binary_v1/train.jsonl"))[:120]

    x_tr = torch.cat([
        extract_prompt_acts(target, tr_s2, tok, cfg, router_layer),
        extract_prompt_acts(target, tr_reas, tok, cfg, router_layer),
        extract_prompt_acts(target, tr_bin, tok, cfg, router_layer),
    ], dim=0)
    y_tr = torch.tensor([0] * len(tr_s2) + [1] * len(tr_reas) + [2] * len(tr_bin), dtype=torch.long)

    router = nn.Linear(cfg.d_model, 3)
    opt = torch.optim.AdamW(router.parameters(), lr=1e-2, weight_decay=1e-2)
    ce = nn.CrossEntropyLoss()
    for _ in range(120):
        opt.zero_grad()
        loss = ce(router(x_tr), y_tr)
        loss.backward()
        opt.step()
    router.eval()

    # 2. Evaluate routing accuracy + gated inference on blind sets
    tasks = {
        "stage2_v1_blind": (load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:60], 0),
        "stage5_reasoning_blind": (load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:60], 1),
        "stage12_binary_blind": (load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:60], 2),
    }

    state = {"route": 0}

    def router_hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        # Route per-batch using mean last-token hidden state
        logits = router(h[:, -1, :].mean(dim=0, keepdim=True))
        state["route"] = int(torch.argmax(logits, dim=-1).item())
        return out

    def gated_hook(organ, target_route):
        def hook(_m, _inp, out):
            if state["route"] != target_route:
                return out
            if isinstance(out, tuple):
                return (organ(out[0]), *out[1:])
            return organ(out)
        return hook

    # Measure routing accuracy on blind prompts
    routing_acc = {}
    for tname, (rows, gold_cls) in tasks.items():
        xb = extract_prompt_acts(target, rows, tok, cfg, router_layer)
        with torch.no_grad():
            preds = torch.argmax(router(xb), dim=-1)
        routing_acc[tname] = round(float((preds == gold_cls).float().mean().item()), 4)

    # Attach router + both gated organs simultaneously
    handles = [
        target.blocks[router_layer].register_forward_hook(router_hook),
        target.blocks[layer_a].register_forward_hook(gated_hook(organ_a, 1)),
        target.blocks[layer_b].register_forward_hook(gated_hook(organ_b, 2)),
    ]

    gated_results = {}
    for tname, (rows, _) in tasks.items():
        gated_results[tname] = evaluate(target, rows, tok, cfg, device, max_examples=60)

    for h in handles:
        h.remove()

    report = {
        "experiment": "Stage 12 — GOR-06b Gated Router on RMSNorm Bus",
        "router_layer": router_layer,
        "router_params": sum(p.numel() for p in router.parameters()),
        "router_kb_fp32": round(sum(p.numel() * 4 for p in router.parameters()) / 1024, 2),
        "routing_accuracy_blind": routing_acc,
        "gated_composition_results": gated_results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage12_gor06b_gated_router.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
