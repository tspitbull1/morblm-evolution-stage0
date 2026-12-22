import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_mem10_blind_benchmark import (
    build_blind_suite,
    run_guppy_checkpoint,
    score_predictions,
)

CKPT = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
OUT = Path("reports/stage4b_mem10_blind.json")

suite = build_blind_suite(n_per_cat=90, seed=202612)
print(f"Evaluating {CKPT.name} on {len(suite)} MEM-10 blind scenarios (max_new=48)...", flush=True)

t0 = time.time()
preds = run_guppy_checkpoint(CKPT, suite, max_new=48)
metrics = score_predictions(suite, preds)
metrics["wall_sec"] = round(time.time() - t0, 2)
metrics["max_new"] = 48
metrics["checkpoint"] = str(CKPT)

OUT.write_text(json.dumps({"model": "MorbLM_v0.4b_sft", "metrics": metrics}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

bc = metrics["by_category"]
print(f"\n=== MorbLM_v0.4b_sft on MEM-10 Blind (N={len(suite)}) [{metrics['wall_sec']}s] ===")
print(f"strict_exact:   {metrics['strict_exact']}")
print(f"value_exact:    {metrics['value_exact']}")
print(f"abstain_exact:  {metrics['abstain_exact']}")
print(f"abstain_prefix: {metrics['abstain_prefix']}")
print(f"validator_e2e:  {metrics['validator_e2e']} (false_accepts={metrics['false_accepts']})")
print(
    f"by_category:    numeric={bc['numeric_direct']['exact']} | "
    f"temporal={bc['temporal_transition']['exact']} | "
    f"conflict={bc['contested_conflict']['exact']} | "
    f"insuff={bc['insufficient_evidence']['exact']}"
)
print(f"top_predictions: {metrics.get('top_predictions', [])[:5]}")
print(f"Saved: {OUT}")
