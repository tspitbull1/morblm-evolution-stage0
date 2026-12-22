#!/usr/bin/env python3
"""
v1.15.1 (v0.3b) SFT fix for MorbLM:
- Deterministic per-epoch shuffle (fixes block-grouped train.jsonl collapse)
- Lower LR (3e-5) with linear warmup + cosine decay
- Strict exact match (fixes substring 'in' metric inflation)
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_sample(prompt_text: str, target_text: str, tok, max_seq_len: int, pad_id: int) -> tuple[list[int], list[int]]:
    full_prompt = format_chatml(prompt_text)
    p_ids = tok.encode(full_prompt).ids
    t_ids = tok.encode(target_text).ids + [2]  # eos_id=2
    seq = (p_ids + t_ids)[:max_seq_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_seq_len]
    if len(seq) < max_seq_len:
        pad_n = max_seq_len - len(seq)
        seq = seq + [pad_id] * pad_n
        labels = labels + [-100] * pad_n
    return seq, labels


def eval_loss_and_exact(mdl, rows: list[dict], tok, cfg, device: torch.device, max_batches: int = 32) -> dict:
    mdl.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    n_loss_steps = 0
    exact_hits = 0
    abstain_hits = 0
    abstain_total = 0
    value_hits = 0
    value_total = 0
    samples = []
    total_eval = min(len(rows), max_batches * 4)

    with torch.no_grad():
        for i in range(0, total_eval, 4):
            chunk = rows[i:i + 4]
            xs, ys = [], []
            for r in chunk:
                u_msg = r["messages"][1]["content"]
                a_msg = r["messages"][2]["content"]
                x_ids, y_ids = build_sample(u_msg, a_msg, tok, cfg.max_seq_len, cfg.pad_id)
                xs.append(x_ids)
                ys.append(y_ids)
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            out = mdl(x_t[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            targets = y_t[:, 1:]
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if torch.isfinite(loss):
                total_loss += float(loss.item())
                n_loss_steps += 1

            for r in chunk:
                u_msg = r["messages"][1]["content"]
                exp_ans = r["messages"][2]["content"].strip()
                p_ids = tok.encode(format_chatml(u_msg)).ids[-cfg.max_seq_len:]
                cur = torch.tensor([p_ids], dtype=torch.long, device=device)
                gen_ids = []
                for _ in range(24):
                    g_out = mdl(cur[:, -cfg.max_seq_len:])
                    g_lg = g_out[0][:, -1, :] if isinstance(g_out, tuple) else g_out[:, -1, :]
                    nxt = int(torch.argmax(g_lg, dim=-1).item())
                    if nxt == 2:
                        break
                    gen_ids.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                pred_txt = tok.decode(gen_ids).strip()
                is_exact = (pred_txt.lower() == exp_ans.lower())
                if is_exact:
                    exact_hits += 1
                if exp_ans.upper().startswith("ABSTAIN"):
                    abstain_total += 1
                    if is_exact:
                        abstain_hits += 1
                else:
                    value_total += 1
                    if is_exact:
                        value_hits += 1
                if len(samples) < 8:
                    samples.append({"gold": exp_ans, "pred": pred_txt, "exact": is_exact})

    return {
        "eval_loss": round(total_loss / max(1, n_loss_steps), 6),
        "strict_exact_match": round(exact_hits / max(1, total_eval), 4),
        "abstain_exact_match": round(abstain_hits / max(1, abstain_total), 4),
        "value_exact_match": round(value_hits / max(1, value_total), 4),
        "evaluated_examples": total_eval,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.15.1 SFT fix for MorbLM v0.3b")
    parser.add_argument("--src-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.2_LASER_win.pt"))
    parser.add_argument("--dst-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3b_sft.pt"))
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-report", default="reports/mem/Stage15b_MEM150_MorbLM_v03b_SFT.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    src_p = Path(args.src_ckpt)
    dst_p = Path(args.dst_ckpt)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_p, dst_p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ckpt = torch.load(src_p, map_location="cpu", weights_only=False)
    ckpt_meta = raw_ckpt if isinstance(raw_ckpt, dict) else {}
    mdl, cfg, tok, _ = load_guppy(dst_p)
    mdl.to(device)

    corpus_dir = Path(args.corpus_dir)
    train_rows = load_jsonl(corpus_dir / "train.jsonl")
    val_rows = load_jsonl(corpus_dir / "validation.jsonl")
    heldout_rows = load_jsonl(corpus_dir / "heldout.jsonl")

    before_val = eval_loss_and_exact(mdl, val_rows, tok, cfg, device)
    before_held = eval_loss_and_exact(mdl, heldout_rows, tok, cfg, device)

    steps_per_ep = math.ceil(len(train_rows) / args.batch_size)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=0.01)
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    mdl.train()
    train_steps = 0
    running_loss = 0.0
    for ep in range(args.epochs):
        ep_rows = list(train_rows)
        random.Random(args.seed + ep).shuffle(ep_rows)
        for i in range(0, len(ep_rows), args.batch_size):
            chunk = ep_rows[i:i + args.batch_size]
            xs, ys = [], []
            for r in chunk:
                x_ids, y_ids = build_sample(r["messages"][1]["content"], r["messages"][2]["content"], tok, cfg.max_seq_len, cfg.pad_id)
                xs.append(x_ids)
                ys.append(y_ids)
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            out = mdl(x_t[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y_t[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            running_loss += float(loss.item())
            train_steps += 1

    after_val = eval_loss_and_exact(mdl, val_rows, tok, cfg, device)
    after_held = eval_loss_and_exact(mdl, heldout_rows, tok, cfg, device)

    updated_ckpt = {
        "step": int(ckpt_meta.get("step", 900)) + train_steps,
        "model_state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()},
        "config": ckpt_meta.get("config", {}),
        "eval_loss": after_val["eval_loss"],
        "parent_checkpoint": str(src_p),
        "sft_version": "v1.15.1-v03b",
    }
    torch.save(updated_ckpt, dst_p)

    sha256 = hashlib.sha256(dst_p.read_bytes()).hexdigest()
    report = {
        "version": "v1.15.1-v03b",
        "source_checkpoint": str(src_p),
        "output_checkpoint": str(dst_p),
        "sha256": sha256,
        "epochs": args.epochs,
        "lr": args.lr,
        "shuffle": True,
        "train_steps": train_steps,
        "mean_train_loss": round(running_loss / max(1, train_steps), 6),
        "validation_before": before_val,
        "validation_after": after_val,
        "heldout_before": before_held,
        "heldout_after": after_held,
    }
    out_p = Path(args.out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== MorbLM v0.3b SFT (Fixed Shuffle + LR + Strict Exact Match) ===")
    print(f"Val:     loss {before_val['eval_loss']} -> {after_val['eval_loss']} | exact {after_val['strict_exact_match']} (val={after_val['value_exact_match']}, abs={after_val['abstain_exact_match']})")
    print(f"Heldout: loss {before_held['eval_loss']} -> {after_held['eval_loss']} | exact {after_held['strict_exact_match']} (val={after_held['value_exact_match']}, abs={after_held['abstain_exact_match']})")
    print("Val samples:")
    for s in after_val["samples"][:6]:
        print(f"  gold={s['gold']!r:32s} -> pred={s['pred']!r:32s} | exact={s['exact']}")
    print(f"Report saved to: {out_p}")


if __name__ == "__main__":
    main()
