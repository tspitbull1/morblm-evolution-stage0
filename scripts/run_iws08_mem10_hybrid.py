#!/usr/bin/env python3
"""
Stage 13 (IWS-08): Hybrid iWSP Solver on External MEM-10 Blind Benchmark (N=360)
Uses programmed neural organs (0% backprop, 26 params total):
  - IWS-02 (17 params): max(t1, t2) to select latest timestamp
  - IWS-01 (9 params):  a == b (scaled x100) to detect contested conflicts at latest timestamp
Compares directly against MorbLM_v0.4b_sft (22.78%) and Qwen2.5-0.5B (1.67%).
"""

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith

_BASE_EPOCH = datetime(2020, 1, 1)
_KEY_CHAR = r"[A-Za-zА-Яа-яІіЇїЄє0-9_]"
_KEY_PATTERN = rf"{_KEY_CHAR}+\.{_KEY_CHAR}+"
_TS_PATTERN = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
_QUESTION_EXACT_RE = re.compile(rf"Яке актуальне значення\s+({_KEY_PATTERN})\??")
_QUESTION_ANY_RE = re.compile(rf"({_KEY_PATTERN})")
_CLAUSE_SPLIT_RE = re.compile(r"[;\n]+")
_TRAILING_PUNCT_RE = re.compile(r"[.,;:!?]+$")
_TR_CLAUSE_RE = re.compile(
    rf"(?<!{_KEY_CHAR})({_KEY_PATTERN})\s+змінився з\s+([^\s;]+)\s+на\s+([^\s;]+)\s+о\s+({_TS_PATTERN})"
)
_DIR_TS_CLAUSE_RE = re.compile(
    rf"(?<!{_KEY_CHAR})({_KEY_PATTERN})\s*=\s*([^\s;]+)\s+о\s+({_TS_PATTERN})"
)
_DIR_PLAIN_CLAUSE_RE = re.compile(
    rf"(?<!{_KEY_CHAR})({_KEY_PATTERN})\s*=\s*([^\s;]+)"
)


def parse_epoch_seconds(ts: str) -> float:
    dt = datetime.fromisoformat(ts)
    return (dt - _BASE_EPOCH).total_seconds()


def parse_epoch_hours(ts: str) -> float:
    return parse_epoch_seconds(ts) / 3600.0


def iws01_equal(eq_net, a: float, b: float, tol: float = 1e-9) -> bool:
    """Exact float-safe equality check through the 9-param IWS-01 organ."""
    diff = abs(a - b)
    scaled_diff = (diff / (2.0 * tol)) if diff < 1.0 else min(diff, 1e6)
    with torch.inference_mode():
        x = torch.tensor([[0.0, float(scaled_diff)]], dtype=torch.float32)
        return float(eq_net(x).item()) > 0.0


def iws02_max_delta(arith_net, a: float, b: float) -> tuple[float, float]:
    """Exact sign-invariant max(a, b) and delta=(b - a) through the 17-param IWS-02 organ."""
    base = a if a <= b else b
    xa = a - base
    xb = b - base
    with torch.inference_mode():
        # Preserve full precision when values exceed float32 exact integer range (2^24) or have decimals
        use_fp64 = (abs(xa) > 8_000_000.0 or abs(xb) > 8_000_000.0 or not xa.is_integer() or not xb.is_integer())
        if use_fp64:
            x = torch.tensor([[xa, xb]], dtype=torch.float64)
            h = torch.relu(torch.nn.functional.linear(x, arith_net.fc1.weight.double(), arith_net.fc1.bias.double()))
            out = torch.nn.functional.linear(h, arith_net.fc2.weight.double(), arith_net.fc2.bias.double())[0]
        else:
            out = arith_net(torch.tensor([[xa, xb]], dtype=torch.float32))[0]
        return float(base + out[0].item()), float(out[1].item())


def _clean_val_token(raw: str) -> str:
    val = raw.strip()
    val = _TRAILING_PUNCT_RE.sub("", val)
    return val


def _try_float(val: str) -> float | None:
    try:
        return float(val)
    except ValueError:
        return None


def solve_mem10_item(user_msg: str, eq_net, arith_net) -> str:
    msg = (user_msg or "").strip()
    if "Питання:" in msg:
        facts_raw, q_part = msg.split("Питання:", 1)
    else:
        facts_raw, q_part = msg, msg

    q_m = _QUESTION_EXACT_RE.search(q_part) or _QUESTION_ANY_RE.search(q_part)
    if not q_m:
        return "ABSTAIN: INSUFFICIENT_EVIDENCE"
    target_key = q_m.group(1)

    facts_part = facts_raw.split("Факти:", 1)[1] if "Факти:" in facts_raw else facts_raw
    clauses = [c.strip().lstrip("-").strip() for c in _CLAUSE_SPLIT_RE.split(facts_part) if c.strip()]

    records: list[tuple[str, float]] = []
    for cl in clauses:
        if target_key not in cl:
            continue
        # 1. Transition: Entity.attr змінився з OLD на NEW о TS
        m_tr = _TR_CLAUSE_RE.search(cl)
        if m_tr and m_tr.group(1) == target_key:
            records.append((_clean_val_token(m_tr.group(3)), parse_epoch_seconds(m_tr.group(4))))
            continue
        # 2. Direct / Conflict with timestamp: Entity.attr = VAL о TS
        m_dir = _DIR_TS_CLAUSE_RE.search(cl)
        if m_dir and m_dir.group(1) == target_key:
            records.append((_clean_val_token(m_dir.group(2)), parse_epoch_seconds(m_dir.group(3))))
            continue
        # 3. Direct without timestamp: Entity.attr = VAL
        m_plain = _DIR_PLAIN_CLAUSE_RE.search(cl)
        if m_plain and m_plain.group(1) == target_key:
            val = _clean_val_token(m_plain.group(2))
            if val:
                records.append((val, 0.0))

    if not records:
        return "ABSTAIN: INSUFFICIENT_EVIDENCE"

    if len(records) == 1:
        return records[0][0]

    # Normalize timestamps relative to minimum so float32 stays exact to 1-second granularity
    min_t = min(t for _, t in records)
    rel_records = [(v, t - min_t) for v, t in records]

    # Find latest timestamp via IWS-02 (max(a, b))
    max_t = rel_records[0][1]
    for _, t in rel_records[1:]:
        max_t, _ = iws02_max_delta(arith_net, max_t, t)

    # Keep all records at latest timestamp via IWS-01 (a == b)
    latest_vals = [val_str for val_str, t in rel_records if iws01_equal(eq_net, t, max_t)]
    if not latest_vals:
        return "ABSTAIN: INSUFFICIENT_EVIDENCE"

    # Check if all values at latest timestamp agree (IWS-01 for numeric, exact match for strings)
    ref_str = latest_vals[0]
    ref_num = _try_float(ref_str)
    for v_str in latest_vals[1:]:
        cur_num = _try_float(v_str)
        if ref_num is not None and cur_num is not None:
            same = iws01_equal(eq_net, ref_num, cur_num)
        else:
            same = (v_str.lower() == ref_str.lower())
        if not same:
            return "ABSTAIN: CONTESTED_CONFLICT"

    return ref_str


def main() -> None:
    from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions

    t0 = time.time()
    eq_net = build_iwsp_net()
    arith_net = build_iwsp_arith()

    suite = build_blind_suite(n_per_cat=90, seed=202612)
    preds = [solve_mem10_item(item["user_msg"], eq_net, arith_net) for item in suite]
    metrics = score_predictions(suite, preds)
    metrics["wall_sec"] = round(time.time() - t0, 4)

    repo_ver = (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
    report = {
        "repo_version": repo_ver,
        "experiment": "Stage 13 — IWS-08 Hybrid iWSP Solver on External MEM-10 Blind (N=360)",
        "iwsp_params_used": sum(p.numel() for p in eq_net.parameters()) + sum(p.numel() for p in arith_net.parameters()),
        "iwsp_bytes_fp32": (sum(p.numel() for p in eq_net.parameters()) + sum(p.numel() for p in arith_net.parameters())) * 4,
        "base_weights_modified_pct": 0.0,
        "comparison_strict_exact": {
            "MorbLM_v0.3c_sft": 0.0,
            "Qwen2.5-0.5B-Instruct": 0.0167,
            "MorbLM_v0.4b_sft": 0.2278,
            "IWS-08_Hybrid_26_params": metrics["strict_exact"],
        },
        "metrics": metrics,
    }

    out = Path("reports/stage13_iws08_mem10_hybrid.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison_strict_exact"], indent=2))
    print(f"strict={metrics['strict_exact']} | value={metrics['value_exact']} | abstain={metrics['abstain_exact']} | e2e={metrics['validator_e2e']} (FA={metrics['false_accepts']}) | wall={metrics['wall_sec']}s")


if __name__ == "__main__":
    main()
