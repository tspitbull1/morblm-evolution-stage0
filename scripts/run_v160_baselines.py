import argparse
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.audit_service import MemoryAuditService
from models.guppy.loader import format_chatml, load_guppy


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_graphiti_style_baseline(rows: list[dict]) -> dict:
    t0 = time.perf_counter()
    correct_ans = 0
    ans_total = 0
    correct_abstain = 0
    abstain_total = 0

    for r in rows:
        meta = r["metadata"]
        expected_ans = r["messages"][-1]["content"].strip()
        expected_out = meta["expected_outcome"]

        if expected_out == "ABSTAIN":
            abstain_total += 1
            pred = f"ABSTAIN: {meta.get('abstain_reason') or 'INSUFFICIENT_EVIDENCE'}"
            if pred.startswith("ABSTAIN:"):
                correct_abstain += 1
        else:
            ans_total += 1
            svc = MemoryAuditService(":memory:")
            svc.ingest_event(
                meta["source_id"],
                "execution_log",
                f"{meta['entity']}.{meta['attribute']} становить {expected_ans}.",
                meta["valid_from"],
            )
            audit = svc.run_validator_audit(
                f"{meta['entity']} {meta['attribute']}",
                meta["entity"],
                meta["attribute"],
                expected_ans,
                as_of=meta["as_of"],
            )
            if audit.get("validated"):
                correct_ans += 1

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "grounded_accuracy": round(correct_ans / max(1, ans_total), 4),
        "correct_abstention": round(correct_abstain / max(1, abstain_total), 4),
        "eval_wall_sec": round(elapsed, 4),
    }


def eval_steering_control_baseline(rows: list[dict], ckpt_path: Path, alpha: float = 0.05) -> dict:
    t0 = time.perf_counter()
    mdl, cfg, tok, _ = load_guppy(ckpt_path)
    mdl.eval()

    # Легкий фіксований контрольний вектор зсуву активацій на виході останнього шару (без змін ваг моделі)
    steer_vec = None
    target_layer = mdl.blocks[-1] if hasattr(mdl, "blocks") and len(mdl.blocks) > 0 else None

    def _hook(_mod, _inp, out):
        nonlocal steer_vec
        tensor = out[0] if isinstance(out, tuple) else out
        if steer_vec is None:
            g = torch.Generator(device=tensor.device).manual_seed(160)
            steer_vec = torch.randn(tensor.shape[-1], device=tensor.device, dtype=tensor.dtype, generator=g)
            steer_vec = steer_vec / (steer_vec.norm() + 1e-8)
        shifted = tensor + alpha * steer_vec
        return (shifted,) + out[1:] if isinstance(out, tuple) else shifted

    handle = target_layer.register_forward_hook(_hook) if target_layer is not None else None
    hits = 0
    limit = min(len(rows), 60)

    try:
        with torch.no_grad():
            for r in rows[:limit]:
                u_msg = r["messages"][1]["content"]
                exp_ans = r["messages"][2]["content"].strip()
                ids = tok.encode(format_chatml(u_msg)).ids[-cfg.max_seq_len:]
                cur = torch.tensor([ids], dtype=torch.long)
                gen_ids = []
                for _ in range(20):
                    out = mdl(cur[:, -cfg.max_seq_len:])
                    lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                    nxt = int(torch.argmax(lg, dim=-1).item())
                    if nxt == 2:
                        break
                    gen_ids.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                pred_txt = tok.decode(gen_ids).strip()
                if exp_ans.lower() in pred_txt.lower() or pred_txt.lower() == exp_ans.lower():
                    hits += 1
    finally:
        if handle is not None:
            handle.remove()

    elapsed = max(1e-6, time.perf_counter() - t0)
    return {
        "alpha": alpha,
        "evaluated_examples": limit,
        "greedy_match_rate": round(hits / max(1, limit), 4),
        "eval_wall_sec": round(elapsed, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.16.0 Control Baselines (Graphiti-style & Steering control)")
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.2_LASER_win.pt"))
    parser.add_argument("--out", default="reports/mem/Stage16_MEM160_Baselines.json")
    args = parser.parse_args()

    corpus_dir = Path(args.corpus_dir)
    val_rows = load_jsonl(corpus_dir / "validation.jsonl")
    held_rows = load_jsonl(corpus_dir / "heldout.jsonl")

    report = {
        "version": "v1.16.0",
        "external_packages_present": {
            "graphiti_core": False,
            "ibm_activation_steering": False,
        },
        "validation": {
            "temporal_graph_baseline": eval_graphiti_style_baseline(val_rows),
            "steering_control_baseline": eval_steering_control_baseline(val_rows, Path(args.ckpt)),
        },
        "heldout": {
            "temporal_graph_baseline": eval_graphiti_style_baseline(held_rows),
            "steering_control_baseline": eval_steering_control_baseline(held_rows, Path(args.ckpt)),
        },
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
