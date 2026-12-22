#!/usr/bin/env python3
"""Programmatic Verifier for Stage 5 Reasoning (extracts 'Відповідь: <num>')."""

import json
import re
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.train_gor_organ import load_jsonl


def extract_number(text: str) -> str | None:
    m = re.search(r"Відповідь:\s*(-?\d+)", text)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def eval_ckpt(ckpt_path: Path, max_n: int = 100) -> dict:
    t0 = time.time()
    mdl, cfg, tok, *_ = load_guppy(str(ckpt_path))
    mdl.eval()

    reas_rows = load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:max_n]
    s2_rows = load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:60]

    by_kind = {}
    fmt_hits, num_hits = 0, 0
    with torch.no_grad():
        for r in reas_rows:
            kind = r["metadata"]["kind"]
            by_kind.setdefault(kind, [0, 0])
            p_ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
            cur = torch.tensor([p_ids], dtype=torch.long)
            gen = []
            for _ in range(48):
                out = mdl(cur[:, -cfg.max_seq_len:])
                lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                if nxt == 2:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            pred = tok.decode(gen).strip()
            has_fmt = bool(re.search(r"Відповідь:\s*-?\d+", pred))
            fmt_hits += int(has_fmt)
            ok = extract_number(pred) == r["metadata"]["expected_number"]
            num_hits += int(ok)
            by_kind[kind][0] += int(ok)
            by_kind[kind][1] += 1

        # Regression check on stage2_v1
        s2_hits = 0
        for r in s2_rows:
            p_ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
            cur = torch.tensor([p_ids], dtype=torch.long)
            gen = []
            for _ in range(48):
                out = mdl(cur[:, -cfg.max_seq_len:])
                lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                if nxt == 2:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
            s2_hits += int(tok.decode(gen).strip().lower() == r["messages"][2]["content"].strip().lower())

    return {
        "checkpoint": str(ckpt_path),
        "reasoning_blind_n": len(reas_rows),
        "format_valid": round(fmt_hits / len(reas_rows), 4),
        "verifier_exact": round(num_hits / len(reas_rows), 4),
        "by_kind": {k: round(v[0] / max(1, v[1]), 4) for k, v in by_kind.items()},
        "stage2_v1_regression_exact": round(s2_hits / len(s2_rows), 4),
        "wall_sec": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "CGE_DATA/validated_models/MorbLM_v0.5_reasoning.pt"
    res = eval_ckpt(ckpt)
    out = Path("reports/stage5_reasoning_verifier.json")
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
