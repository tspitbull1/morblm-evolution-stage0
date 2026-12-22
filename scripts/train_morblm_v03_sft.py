import argparse
import hashlib
import json
from pathlib import Path
import shutil
import torch
import torch.nn as nn

import sys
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


def eval_loss_and_acc(mdl, rows: list[dict], tok, cfg, device: torch.device, max_batches: int = 32) -> dict:
    mdl.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    n_loss_steps = 0
    exact_hits = 0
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

            # Перевірка жадібного декодування відповіді на перших прикладах батчу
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
                if exp_ans.lower() in pred_txt.lower() or pred_txt.lower() == exp_ans.lower():
                    exact_hits += 1

    return {
        "eval_loss": round(total_loss / max(1, n_loss_steps), 6),
        "greedy_match_rate": round(exact_hits / max(1, total_eval), 4),
        "evaluated_examples": total_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.15.0 SFT for MorbLM v0.3 on cloned weights")
    parser.add_argument("--src-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.2_LASER_win.pt"))
    parser.add_argument("--dst-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3_sft.pt"))
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out-report", default="reports/mem/Stage15_MEM150_MorbLM_v03_SFT.json")
    args = parser.parse_args()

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

    before_val = eval_loss_and_acc(mdl, val_rows, tok, cfg, device)
    before_held = eval_loss_and_acc(mdl, heldout_rows, tok, cfg, device)

    mdl.train()
    opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    train_steps = 0
    running_loss = 0.0
    for _ep in range(args.epochs):
        for i in range(0, len(train_rows), args.batch_size):
            chunk = train_rows[i:i + args.batch_size]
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
            running_loss += float(loss.item())
            train_steps += 1

    after_val = eval_loss_and_acc(mdl, val_rows, tok, cfg, device)
    after_held = eval_loss_and_acc(mdl, heldout_rows, tok, cfg, device)

    updated_ckpt = {
        "step": int(ckpt_meta.get("step", 900)) + train_steps,
        "model_state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()},
        "config": ckpt_meta.get("config", {}),
        "eval_loss": after_val["eval_loss"],
        "parent_checkpoint": str(src_p),
        "sft_version": "v1.15.0",
    }
    torch.save(updated_ckpt, dst_p)

    sha256 = hashlib.sha256(dst_p.read_bytes()).hexdigest()
    report = {
        "version": "v1.15.0",
        "source_checkpoint": str(src_p),
        "output_checkpoint": str(dst_p),
        "sha256": sha256,
        "epochs": args.epochs,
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
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
