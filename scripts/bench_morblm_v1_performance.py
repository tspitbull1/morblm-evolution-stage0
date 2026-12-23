#!/usr/bin/env python3
"""
Stage 16.2 — Apples-to-Apples Performance Benchmark (MorbLM Runtime v1.0 vs Baseline Generation)
Compares specialized runtime vs frozen MorbLM_v0.4b_sft greedy generation on IDENTICAL prompts
and IDENTICAL sample sizes, computing actual accuracy and actual on-disk file sizes (no hardcoded constants).
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morblm_unified_cli import MorbLMv1Runtime
from scripts.run_mem10_blind_benchmark import build_blind_suite, score_predictions


def summarize_latencies(lat_ms: list[float]) -> dict:
    s = sorted(lat_ms)
    mean_ms = statistics.mean(s)
    return {
        "n": len(s),
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(s[len(s) // 2], 3),
        "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 3),
        "qps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def main() -> None:
    t0 = time.time()
    rt = MorbLMv1Runtime(lazy_backbone=False, verify_integrity=True)

    # Warmup
    _ = rt.route_and_answer("10 + 20")
    _ = rt.generate_fallback("10 + 20", max_new_tokens=4)

    # Task A: Paired Arithmetic (N=20 identical queries)
    arith_q = [f"{100 + i * 7} + {250 + i * 3}" for i in range(10)] + [f"{500 + i * 5} - {120 + i * 2}" for i in range(10)]
    arith_gold = [str(350 + i * 10) for i in range(10)] + [str(380 + i * 3) for i in range(10)]

    l_iws_a, ok_iws_a = [], 0
    l_gen_a, ok_gen_a = [], 0
    for q, gold in zip(arith_q, arith_gold):
        ts = time.perf_counter()
        ans_iws = rt.route_and_answer(q)["answer"]
        l_iws_a.append((time.perf_counter() - ts) * 1000.0)
        if ans_iws == gold:
            ok_iws_a += 1

        ts = time.perf_counter()
        ans_gen = rt.generate_fallback(q, max_new_tokens=8)
        l_gen_a.append((time.perf_counter() - ts) * 1000.0)
        if gold in ans_gen:
            ok_gen_a += 1

    # Task B: Paired MEM-10 Blind (N=20 identical prompts, 5 per category, seed 202699)
    suite = build_blind_suite(n_per_cat=5, seed=202699)
    l_iws_m, preds_iws = [], []
    l_gen_m, preds_gen = [], []
    for it in suite:
        ts = time.perf_counter()
        preds_iws.append(rt.route_and_answer(it["user_msg"])["answer"])
        l_iws_m.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        preds_gen.append(rt.generate_fallback(it["user_msg"], max_new_tokens=12))
        l_gen_m.append((time.perf_counter() - ts) * 1000.0)

    m_iws = score_predictions(suite, preds_iws)
    m_gen = score_predictions(suite, preds_gen)

    b_iws_a = {**summarize_latencies(l_iws_a), "accuracy": round(ok_iws_a / len(arith_q), 4)}
    b_gen_a = {**summarize_latencies(l_gen_a), "accuracy": round(ok_gen_a / len(arith_q), 4)}
    b_iws_m = {**summarize_latencies(l_iws_m), "accuracy": m_iws["strict_exact"]}
    b_gen_m = {**summarize_latencies(l_gen_m), "accuracy": m_gen["strict_exact"]}

    info = rt.info()
    report = {
        "repo_version": info["repo_version"],
        "runtime_version": "MorbLM_Runtime_v1.0",
        "backbone_version": "MorbLM_v0.4b_sft",
        "experiment": "Stage 16.2 — Paired Apples-to-Apples Benchmark (Identical Prompts & N)",
        "footprint_measured_kb": {
            "backbone_pt_kb": info["backbone_size_kb"],
            "bundle_pt_kb": info["bundle_size_kb"],
            "overhead_pct": info["bundle_overhead_pct"],
            "bundle_verified_sha256": info["bundle_verified_sha256"],
        },
        "paired_arithmetic_n20": {
            "iws03_runtime": b_iws_a,
            "baseline_gen_8tok": b_gen_a,
            "speedup_x": round(b_gen_a["mean_ms"] / max(b_iws_a["mean_ms"], 1e-6), 1),
        },
        "paired_mem10_blind_n20": {
            "iws08_runtime": b_iws_m,
            "baseline_gen_12tok": b_gen_m,
            "speedup_x": round(b_gen_m["mean_ms"] / max(b_iws_m["mean_ms"], 1e-6), 1),
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/morblm_v1_performance_benchmark.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
