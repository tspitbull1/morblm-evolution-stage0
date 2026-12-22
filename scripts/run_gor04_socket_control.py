#!/usr/bin/env python3
"""
Stage 12 (GOR-04): Rigorous Socket-only Control + Training Passport v2
Compares on frozen MorbLM_v0.4b_sft (datasets/stage12_binary_v1):
  1. Target baseline (no organ)
  2. Donor Core (frozen) + Trained HostSocket
  3. Random Core (frozen) + Trained HostSocket (Socket-only control, identical trainable params)
Records: control_trainable_params, base_output_hash, organ_output_hash,
         per_class_accuracy, confidence_interval_95, blind_seen_during_socket_training=False.
"""

import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.train_gor_organ import GeometricOrgan, attach_organ, build_sample, load_jsonl, sha256_file


def eval_detailed(mdl, rows: list[dict], tok, cfg, device: torch.device, max_examples: int = 100) -> dict:
    mdl.eval()
    sub = rows[:max_examples]
    preds, golds = [], []
    with torch.no_grad():
        for r in sub:
            exp = r["messages"][2]["content"].strip()
            p_ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
            cur = torch.tensor([p_ids], dtype=torch.long, device=device)
            gen = []
            for _ in range(24):
                g_out = mdl(cur[:, -cfg.max_seq_len:])
                lg = g_out[0][:, -1, :] if isinstance(g_out, tuple) else g_out[:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                if nxt == 2:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            preds.append(tok.decode(gen).strip())
            golds.append(exp)

    n = len(sub)
    hits = [int(p.lower() == g.lower()) for p, g in zip(preds, golds)]
    acc = sum(hits) / max(1, n)
    ci95 = 1.96 * math.sqrt(max(acc * (1.0 - acc), 1e-12) / max(1, n))

    per_class = {}
    for cls in sorted(set(golds)):
        idx = [i for i, g in enumerate(golds) if g == cls]
        per_class[cls] = round(sum(hits[i] for i in idx) / max(1, len(idx)), 4)

    out_hash = hashlib.sha256("\n".join(preds).encode("utf-8")).hexdigest()[:16]
    return {
        "strict_exact": round(acc, 4),
        "confidence_interval_95": round(ci95, 4),
        "per_class_accuracy": per_class,
        "output_hash": out_hash,
        "n": n,
    }


def train_socket_only(target, organ: GeometricOrgan, layer: int, train_rows: list[dict], tok, cfg, device, epochs: int = 2, lr: float = 3e-3, seed: int = 42) -> tuple[GeometricOrgan, int]:
    random.seed(seed)
    torch.manual_seed(seed)
    org = copy.deepcopy(organ)
    for p in org.core.parameters():
        p.requires_grad_(False)
    sock_params = [p for p in org.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in sock_params)

    h = attach_organ(target, org, layer)
    opt = torch.optim.AdamW(sock_params, lr=lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    for _ in range(epochs):
        random.shuffle(train_rows)
        org.train()
        for i in range(0, min(len(train_rows), 300), 8):
            chunk = train_rows[i:i + 8]
            xs, ys = zip(*(build_sample(r["messages"][1]["content"], r["messages"][2]["content"], tok, cfg.max_seq_len, cfg.pad_id) for r in chunk))
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            opt.zero_grad()
            out = target(x_t[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y_t[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sock_params, 1.0)
            opt.step()
    h.remove()
    org.eval()
    return org, n_trainable


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    target_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    organ_p = Path.home() / "CGE_DATA/validated_models/GOR02_binary_L5_r48.pt"
    corpus_dir = Path("datasets/stage12_binary_v1")

    target, cfg, tok, *_ = load_guppy(str(target_p))
    for p in target.parameters():
        p.requires_grad_(False)

    ckpt = torch.load(str(organ_p), map_location=device, weights_only=False)
    donor_organ = GeometricOrgan(d_model=ckpt["d_model"], rank=ckpt["rank"]).to(device)
    donor_organ.load_state_dict(ckpt["state_dict"])
    layer = int(ckpt["layer"])

    train_rows = load_jsonl(corpus_dir / "train.jsonl")
    blind_rows = load_jsonl(corpus_dir / "blind.jsonl")

    # 1. Target baseline
    base_res = eval_detailed(target, blind_rows, tok, cfg, device, max_examples=100)

    # 2. Donor Core (frozen) + Socket Alignment
    aligned_donor, n_sock_donor = train_socket_only(target, donor_organ, layer, list(train_rows), tok, cfg, device, seed=42)
    h1 = attach_organ(target, aligned_donor, layer)
    donor_sock_res = eval_detailed(target, blind_rows, tok, cfg, device, max_examples=100)
    h1.remove()

    # 3. Random Core (frozen) + Socket-only Control
    torch.manual_seed(777)
    rand_core_organ = GeometricOrgan(d_model=ckpt["d_model"], rank=ckpt["rank"]).to(device)
    aligned_rand, n_sock_ctrl = train_socket_only(target, rand_core_organ, layer, list(train_rows), tok, cfg, device, seed=42)
    h2 = attach_organ(target, aligned_rand, layer)
    ctrl_sock_res = eval_detailed(target, blind_rows, tok, cfg, device, max_examples=100)
    h2.remove()

    delta_vs_ctrl = round(donor_sock_res["strict_exact"] - ctrl_sock_res["strict_exact"], 4)
    report = {
        "experiment": "Stage 12 — GOR-04 Socket-only Control (Passport v2)",
        "training_passport_v2": {
            "target_ckpt": str(target_p),
            "target_sha256": sha256_file(target_p),
            "organ_ckpt": str(organ_p),
            "organ_sha256": sha256_file(organ_p),
            "layer": layer,
            "base_weights_modified_pct": 0.0,
            "trainable_params": n_sock_donor,
            "control_trainable_params": n_sock_ctrl,
            "blind_seen_during_socket_training": False,
            "base_output_hash": base_res["output_hash"],
            "organ_output_hash": donor_sock_res["output_hash"],
            "control_output_hash": ctrl_sock_res["output_hash"],
            "wall_sec": round(time.time() - t0, 2),
        },
        "metrics_blind": {
            "target_baseline": base_res,
            "donor_core_plus_socket": donor_sock_res,
            "random_core_socket_only_control": ctrl_sock_res,
        },
        "verdict": {
            "delta_donor_vs_socket_only": delta_vs_ctrl,
            "donor_geometry_advantage": delta_vs_ctrl > 0.05,
        },
    }

    out = Path("reports/stage12_gor04_socket_control.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
