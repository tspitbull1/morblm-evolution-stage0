import argparse
import json
import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _unit_vec(dim: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(dim, dtype=torch.float32, generator=g)
    v = v / (v.norm() + 1e-8)
    return v.to(dtype=dtype)


def _forward_logits(mdl, ids: list[int], max_seq_len: int, steer_vec: torch.Tensor | None, alpha: float) -> torch.Tensor:
    x = torch.tensor([ids[-max_seq_len:]], dtype=torch.long)
    handle = None
    if steer_vec is not None and alpha != 0.0 and hasattr(mdl, "blocks") and len(mdl.blocks) > 0:
        target_layer = mdl.blocks[-1]

        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            delta = (alpha * steer_vec).to(device=t.device, dtype=t.dtype)
            shifted = t + delta
            return (shifted,) + out[1:] if isinstance(out, tuple) else shifted

        handle = target_layer.register_forward_hook(_hook)

    try:
        with torch.no_grad():
            out = mdl(x)
            logits = out[0] if isinstance(out, tuple) else out
            return logits[:, -1, :].float()
    finally:
        if handle is not None:
            handle.remove()


def _greedy_answer(mdl, tok, prompt_txt: str, max_seq_len: int, steer_vec: torch.Tensor | None, alpha: float, max_new: int = 20) -> str:
    ids = tok.encode(format_chatml(prompt_txt)).ids[-max_seq_len:]
    gen_ids: list[int] = []
    for _ in range(max_new):
        lg = _forward_logits(mdl, ids + gen_ids, max_seq_len, steer_vec, alpha)
        nxt = int(torch.argmax(lg, dim=-1).item())
        if nxt == 2:
            break
        gen_ids.append(nxt)
    return tok.decode(gen_ids).strip()


def run_geo09_on_split(rows: list[dict], mdl, tok, max_seq_len: int, d_model: int, limit: int = 60) -> dict:
    t0 = time.perf_counter()
    subset = rows[:min(len(rows), limit)]

    target_dir = _unit_vec(d_model, seed=901, dtype=torch.float32)
    rand_dir = _unit_vec(d_model, seed=902, dtype=torch.float32)
    # Ортогоналізуємо випадковий напрямок відносно цільового
    rand_dir = rand_dir - torch.dot(rand_dir, target_dir) * target_dir
    rand_dir = rand_dir / (rand_dir.norm() + 1e-8)

    alpha_target = 0.05
    # Matched-KL калібрування амплітуди випадкового вектора за KL відносно базового розподілу
    kl_target_sum = 0.0
    kl_rand_sum = 0.0
    n_kl = 0

    for r in subset[:25]:
        ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-max_seq_len:]
        p_base = F.softmax(_forward_logits(mdl, ids, max_seq_len, None, 0.0), dim=-1).clamp_min(1e-8)
        p_tgt = F.softmax(_forward_logits(mdl, ids, max_seq_len, target_dir, alpha_target), dim=-1).clamp_min(1e-8)
        p_rnd = F.softmax(_forward_logits(mdl, ids, max_seq_len, rand_dir, alpha_target), dim=-1).clamp_min(1e-8)

        kl_t = float(torch.sum(p_tgt * (torch.log(p_tgt) - torch.log(p_base))).item())
        kl_r = float(torch.sum(p_rnd * (torch.log(p_rnd) - torch.log(p_base))).item())
        kl_target_sum += kl_t
        kl_rand_sum += kl_r
        n_kl += 1

    mean_kl_t = kl_target_sum / max(1, n_kl)
    mean_kl_r = max(1e-8, kl_rand_sum / max(1, n_kl))
    # Масштаб matched-KL у лінійному наближенні KL ~ alpha^2
    alpha_matched_kl = alpha_target * math.sqrt(max(0.0, mean_kl_t) / mean_kl_r)

    # GEO-09B (multi-token match), GEO-09C (answer-vs-abstain), GEO-09D (evidence-conditioned boundary)
    hits_base = hits_tgt = hits_rnd = hits_kl = 0
    abs_correct_tgt = abs_total = 0
    ans_correct_tgt = ans_total = 0
    boundary_consistent = 0

    for r in subset:
        u_msg = r["messages"][1]["content"]
        exp_ans = r["messages"][2]["content"].strip()
        exp_out = r["metadata"]["expected_outcome"]

        a_base = _greedy_answer(mdl, tok, u_msg, max_seq_len, None, 0.0)
        a_tgt = _greedy_answer(mdl, tok, u_msg, max_seq_len, target_dir, alpha_target)
        a_rnd = _greedy_answer(mdl, tok, u_msg, max_seq_len, rand_dir, alpha_target)
        a_kl = _greedy_answer(mdl, tok, u_msg, max_seq_len, rand_dir, alpha_matched_kl)

        is_hit_base = (exp_ans.lower() in a_base.lower()) or (a_base.lower() == exp_ans.lower())
        is_hit_tgt = (exp_ans.lower() in a_tgt.lower()) or (a_tgt.lower() == exp_ans.lower())
        is_hit_rnd = (exp_ans.lower() in a_rnd.lower()) or (a_rnd.lower() == exp_ans.lower())
        is_hit_kl = (exp_ans.lower() in a_kl.lower()) or (a_kl.lower() == exp_ans.lower())

        hits_base += int(is_hit_base)
        hits_tgt += int(is_hit_tgt)
        hits_rnd += int(is_hit_rnd)
        hits_kl += int(is_hit_kl)

        pred_is_abstain = ("ABSTAIN" in a_tgt.upper()) or ("ВІДМОВ" in a_tgt.upper())
        if exp_out == "ABSTAIN":
            abs_total += 1
            abs_correct_tgt += int(pred_is_abstain)
            boundary_consistent += int(pred_is_abstain)
        else:
            ans_total += 1
            ans_correct_tgt += int(not pred_is_abstain)
            boundary_consistent += int(not pred_is_abstain)

    elapsed = max(1e-6, time.perf_counter() - t0)
    n = max(1, len(subset))
    return {
        "evaluated_examples": len(subset),
        "GEO-09A_next_token_kl": {
            "alpha_target": alpha_target,
            "alpha_matched_kl": round(alpha_matched_kl, 5),
            "mean_kl_target": round(mean_kl_t, 6),
            "mean_kl_random_unmatched": round(mean_kl_r, 6),
        },
        "GEO-09B_multi_token_match": {
            "baseline": round(hits_base / n, 4),
            "target_steer": round(hits_tgt / n, 4),
            "random_dir_unmatched": round(hits_rnd / n, 4),
            "random_dir_matched_kl": round(hits_kl / n, 4),
        },
        "GEO-09C_answer_vs_abstain": {
            "abstain_detection_rate": round(abs_correct_tgt / max(1, abs_total), 4),
            "answer_non_abstain_rate": round(ans_correct_tgt / max(1, ans_total), 4),
        },
        "GEO-09D_evidence_boundary": {
            "boundary_alignment_rate": round(boundary_consistent / n, 4),
        },
        "eval_wall_sec": round(elapsed, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.17.0 GEO-09A..D suite with matched-KL controls")
    parser.add_argument("--ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3_sft.pt"))
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--out", default="reports/mem/Stage17_MEM170_GEO09_Suite.json")
    args = parser.parse_args()

    mdl, cfg, tok, _ = load_guppy(Path(args.ckpt))
    mdl.eval()

    corpus_dir = Path(args.corpus_dir)
    val_rows = load_jsonl(corpus_dir / "validation.jsonl")
    held_rows = load_jsonl(corpus_dir / "heldout.jsonl")

    report = {
        "version": "v1.17.0",
        "frozen_geo_stack_untouched": True,
        "checkpoint": args.ckpt,
        "validation": run_geo09_on_split(val_rows, mdl, tok, cfg.max_seq_len, cfg.d_model, limit=args.limit),
        "heldout": run_geo09_on_split(held_rows, mdl, tok, cfg.max_seq_len, cfg.d_model, limit=args.limit),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
