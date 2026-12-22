#!/usr/bin/env python3
"""
Stage 13 (IWS-06): Unified Geometric Controller (MorbLM_v0.4b + Gated Router + iWSP Organs)
- Trains 1,155-param linear Gated Router on layer_3 activations of frozen MorbLM_v0.4b_sft.
- Route 0: Base MorbLM_v0.4b_sft (stage2_v1)
- Route 1: IWS-02 (17 params) for delta/max reasoning (stage5_reasoning_v1)
- Route 2: IWS-01 (9 params) for binary verification (stage12_binary_v1)
Measures end-to-end blind accuracy across all 3 tasks with 0% base weight modification.
"""

import json
import re
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_gor06b_gated_router import extract_prompt_acts
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.train_gor_organ import load_jsonl


def generate_base(mdl, prompt: str, tok, cfg, max_new: int = 48) -> str:
    p_ids = tok.encode(format_chatml(prompt)).ids[-cfg.max_seq_len:]
    cur = torch.tensor([p_ids], dtype=torch.long)
    gen = []
    with torch.no_grad():
        for _ in range(max_new):
            out = mdl(cur[:, -cfg.max_seq_len:])
            lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
            nxt = int(torch.argmax(lg, dim=-1).item())
            if nxt == 2:
                break
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return tok.decode(gen).strip()


def run_iwsp(route: int, prompt: str, eq_net, arith_net) -> str:
    nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", prompt)]
    if len(nums) < 2:
        return "ERROR_NO_NUMS"
    with torch.no_grad():
        if route == 2:
            logit = eq_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32)).item()
            return "ТАК" if logit > 0.0 else "НІ"
        out = arith_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
        if "Яке число більше:" in prompt:
            return str(int(round(out[0].item())))
        return str(int(round(out[1].item())))


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    target_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    target, cfg, tok, *_ = load_guppy(str(target_p))
    for p in target.parameters():
        p.requires_grad_(False)

    eq_net = build_iwsp_net()
    arith_net = build_iwsp_arith()

    router_layer = 3
    tr_s2 = load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:120]
    tr_reas = [r for r in load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl")) if r["metadata"]["kind"] in ("delta", "max_of_two")][:120]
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
        ce(router(x_tr), y_tr).backward()
        opt.step()
    router.eval()

    blind_sets = {
        "stage2_v1_blind": (load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:60], 0),
        "stage5_reasoning_delta_max_blind": ([r for r in load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl")) if r["metadata"]["kind"] in ("delta", "max_of_two")][:60], 1),
        "stage12_binary_blind": (load_jsonl(Path("datasets/stage12_binary_v1/blind.jsonl"))[:60], 2),
    }

    results = {}
    for name, (rows, gold_route) in blind_sets.items():
        xb = extract_prompt_acts(target, rows, tok, cfg, router_layer)
        with torch.no_grad():
            routes = torch.argmax(router(xb), dim=-1).tolist()

        route_hits = sum(int(r == gold_route) for r in routes)
        e2e_hits = 0
        for row, r_pred in zip(rows, routes):
            prompt = row["messages"][1]["content"]
            gold = row["metadata"].get("expected_number") or row["messages"][2]["content"].strip()
            if r_pred == 0:
                pred = generate_base(target, prompt, tok, cfg)
            else:
                pred = run_iwsp(r_pred, prompt, eq_net, arith_net)
            e2e_hits += int(pred.lower() == gold.lower())

        results[name] = {
            "n": len(rows),
            "routing_accuracy": round(route_hits / len(rows), 4),
            "e2e_exact": round(e2e_hits / len(rows), 4),
        }

    total_extra_params = sum(p.numel() for p in router.parameters()) + sum(p.numel() for p in eq_net.parameters()) + sum(p.numel() for p in arith_net.parameters())
    report = {
        "experiment": "Stage 13 — IWS-06 Unified Controller (MorbLM + Gated Router + iWSP)",
        "base_weights_modified_pct": 0.0,
        "extra_params_total": total_extra_params,
        "extra_size_kb_fp32": round(total_extra_params * 4 / 1024, 2),
        "results": results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/stage13_iws06_unified_controller.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
