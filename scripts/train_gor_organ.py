#!/usr/bin/env python3
"""
Stage 12 (GOR-02 / GOR-03): Portable Geometric Reasoning Organ
- Frozen Donor (GuppyLM_baseline) -> trains compact GeometricOrgan via RMSNorm Bus
- Frozen Transfer to Target (MorbLM_v0.4b_sft) with 0% base weight modification
- Built-in controls: Random Organ, Permuted Organ + TPR + full Training Passport
"""

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class RMSNormBus(nn.Module):
    """Normalizes organ contribution relative to host residual stream RMS."""
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, host_h: torch.Tensor, delta: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        host_rms = host_h.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        delta_rms = delta.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return host_h + scale * (delta / delta_rms) * host_rms


class GeometricOrgan(nn.Module):
    """Compact portable organ: HostSocketIn -> GeometricCore -> HostSocketOut -> RMSNormBus."""
    def __init__(self, d_model: int = 384, rank: int = 48):
        super().__init__()
        self.socket_in = nn.Linear(d_model, rank, bias=False)
        self.core = nn.Sequential(
            nn.Linear(rank, rank, bias=True),
            nn.GELU(),
            nn.Linear(rank, rank, bias=True),
        )
        self.socket_out = nn.Linear(rank, d_model, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.05))
        self.bus = RMSNormBus()
        nn.init.zeros_(self.socket_out.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.socket_in(h)
        z = z + self.core(z)
        delta = self.socket_out(z)
        return self.bus(h, delta, self.scale)


def attach_organ(model: nn.Module, organ: nn.Module, layer_idx: int):
    def hook(_module, _inp, output):
        if isinstance(output, tuple):
            return (organ(output[0]), *output[1:])
        return organ(output)
    return model.blocks[layer_idx].register_forward_hook(hook)


def permute_organ(organ: GeometricOrgan, seed: int = 999) -> GeometricOrgan:
    g = torch.Generator().manual_seed(seed)
    clone = copy.deepcopy(organ)
    with torch.no_grad():
        for p in clone.parameters():
            if p.numel() > 1:
                flat = p.view(-1)
                idx = torch.randperm(flat.numel(), generator=g)
                p.copy_(flat[idx].view_as(p))
    return clone


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_sample(prompt_text: str, target_text: str, tok, max_seq_len: int, pad_id: int):
    p_ids = tok.encode(format_chatml(prompt_text)).ids
    t_ids = tok.encode(target_text).ids + [2]
    seq = (p_ids + t_ids)[:max_seq_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_seq_len]
    if len(seq) < max_seq_len:
        pad_n = max_seq_len - len(seq)
        seq += [pad_id] * pad_n
        labels += [-100] * pad_n
    return seq, labels


def evaluate(mdl, rows: list[dict], tok, cfg, device: torch.device, max_examples: int = 80) -> dict:
    mdl.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    sub = rows[:max_examples]
    total_loss, n_steps = 0.0, 0
    exact_hits, val_hits, val_tot, abs_hits, abs_tot = 0, 0, 0, 0, 0

    with torch.no_grad():
        for i in range(0, len(sub), 8):
            chunk = sub[i:i + 8]
            xs, ys = zip(*(build_sample(r["messages"][1]["content"], r["messages"][2]["content"], tok, cfg.max_seq_len, cfg.pad_id) for r in chunk))
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            out = mdl(x_t[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y_t[:, 1:].reshape(-1))
            if torch.isfinite(loss):
                total_loss += float(loss.item())
                n_steps += 1

            for r in chunk:
                exp = r["messages"][2]["content"].strip()
                p_ids = tok.encode(format_chatml(r["messages"][1]["content"])).ids[-cfg.max_seq_len:]
                cur = torch.tensor([p_ids], dtype=torch.long, device=device)
                gen = []
                for _ in range(48):
                    g_out = mdl(cur[:, -cfg.max_seq_len:])
                    lg = g_out[0][:, -1, :] if isinstance(g_out, tuple) else g_out[:, -1, :]
                    nxt = int(torch.argmax(lg, dim=-1).item())
                    if nxt == 2:
                        break
                    gen.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                pred = tok.decode(gen).strip()
                ok = pred.lower() == exp.lower()
                exact_hits += int(ok)
                if exp.upper().startswith("ABSTAIN"):
                    abs_tot += 1
                    abs_hits += int(ok)
                else:
                    val_tot += 1
                    val_hits += int(ok)

    return {
        "loss": round(total_loss / max(1, n_steps), 6),
        "strict_exact": round(exact_hits / max(1, len(sub)), 4),
        "value_exact": round(val_hits / max(1, val_tot), 4),
        "abstain_exact": round(abs_hits / max(1, abs_tot), 4),
        "n": len(sub),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", type=Path, default=Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt")
    ap.add_argument("--target", type=Path, default=Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt")
    ap.add_argument("--corpus-dir", type=Path, default=Path("datasets/stage2_v1"))
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=600)
    ap.add_argument("--max-eval", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-organ", type=Path, default=Path.home() / "CGE_DATA/validated_models/GOR02_organ_L4_r48.pt")
    ap.add_argument("--out-report", type=Path, default=Path("reports/stage12_gor02_03_passport.json"))
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    t0 = time.time()

    donor, cfg, tok, *_ = load_guppy(str(args.donor))
    for p in donor.parameters():
        p.requires_grad_(False)

    train_rows = load_jsonl(args.corpus_dir / "train.jsonl")[:args.max_train]
    val_rows = load_jsonl(args.corpus_dir / "validation.jsonl")
    blind_rows = load_jsonl(args.corpus_dir / "blind.jsonl")

    donor_base = evaluate(donor, blind_rows, tok, cfg, device, args.max_eval)

    organ = GeometricOrgan(d_model=cfg.d_model, rank=args.rank).to(device)
    organ_params = sum(p.numel() for p in organ.parameters())
    handle = attach_organ(donor, organ, args.layer)

    opt = torch.optim.AdamW(organ.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    train_losses = []
    for ep in range(args.epochs):
        random.shuffle(train_rows)
        organ.train()
        ep_loss, steps = 0.0, 0
        for i in range(0, len(train_rows), args.batch_size):
            chunk = train_rows[i:i + args.batch_size]
            xs, ys = zip(*(build_sample(r["messages"][1]["content"], r["messages"][2]["content"], tok, cfg.max_seq_len, cfg.pad_id) for r in chunk))
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            opt.zero_grad()
            out = donor(x_t[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y_t[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(organ.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        avg_l = round(ep_loss / max(1, steps), 6)
        train_losses.append(avg_l)
        print(f"[GOR-02] Epoch {ep + 1}/{args.epochs} train_loss={avg_l}", flush=True)

    donor_with_organ = evaluate(donor, blind_rows, tok, cfg, device, args.max_eval)
    val_with_organ = evaluate(donor, val_rows, tok, cfg, device, args.max_eval)
    handle.remove()

    args.out_organ.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": organ.state_dict(), "layer": args.layer, "rank": args.rank, "d_model": cfg.d_model}, str(args.out_organ))

    # GOR-03: Frozen transfer to Target + Controls (Random & Permuted)
    target, *_ = load_guppy(str(args.target))
    for p in target.parameters():
        p.requires_grad_(False)

    target_base = evaluate(target, blind_rows, tok, cfg, device, args.max_eval)

    h_tr = attach_organ(target, organ, args.layer)
    target_transfer = evaluate(target, blind_rows, tok, cfg, device, args.max_eval)
    h_tr.remove()

    rand_organ = GeometricOrgan(d_model=cfg.d_model, rank=args.rank).to(device)
    with torch.no_grad():
        rand_organ.scale.copy_(organ.scale)
        nn.init.normal_(rand_organ.socket_out.weight, mean=0.0, std=float(organ.socket_out.weight.std().item()) or 0.02)
    h_rnd = attach_organ(target, rand_organ, args.layer)
    target_random = evaluate(target, blind_rows, tok, cfg, device, args.max_eval)
    h_rnd.remove()

    perm_organ = permute_organ(organ, seed=args.seed + 100)
    h_prm = attach_organ(target, perm_organ, args.layer)
    target_permuted = evaluate(target, blind_rows, tok, cfg, device, args.max_eval)
    h_prm.remove()

    # GOR-04: Socket Alignment (freeze GeometricCore, train only HostSockets + scale)
    aligned_organ = copy.deepcopy(organ)
    for p_core in aligned_organ.core.parameters():
        p_core.requires_grad_(False)
    socket_params = [p_s for p_s in aligned_organ.parameters() if p_s.requires_grad]
    h_al = attach_organ(target, aligned_organ, args.layer)
    opt_s = torch.optim.AdamW(socket_params, lr=args.lr, weight_decay=0.01)
    for ep in range(2):
        random.shuffle(train_rows)
        aligned_organ.train()
        for i in range(0, min(len(train_rows), 300), args.batch_size):
            chunk = train_rows[i:i + args.batch_size]
            xs, ys = zip(*(build_sample(r["messages"][1]["content"], r["messages"][2]["content"], tok, cfg.max_seq_len, cfg.pad_id) for r in chunk))
            x_t = torch.tensor(xs, dtype=torch.long, device=device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            opt_s.zero_grad()
            out = target(x_t[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y_t[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(socket_params, 1.0)
            opt_s.step()
    target_socket_aligned = evaluate(target, blind_rows, tok, cfg, device, args.max_eval)
    h_al.remove()
    print(f"[GOR-04] Socket Aligned strict_exact={target_socket_aligned['strict_exact']} (val={target_socket_aligned['value_exact']})", flush=True)

    d_donor = donor_with_organ["strict_exact"] - donor_base["strict_exact"]

    d_target = target_transfer["strict_exact"] - target_base["strict_exact"]
    tpr = round(d_target / d_donor, 4) if abs(d_donor) > 1e-6 else None

    passport = {
        "experiment": "Stage 12 — GOR-02/03 Portable Geometric Organ",
        "training_passport": {
            "donor_ckpt": str(args.donor),
            "donor_sha256": sha256_file(args.donor),
            "target_ckpt": str(args.target),
            "target_sha256": sha256_file(args.target),
            "organ_ckpt": str(args.out_organ),
            "organ_sha256": sha256_file(args.out_organ),
            "base_weights_modified_pct": 0.0,
            "layer": args.layer,
            "rank": args.rank,
            "trainable_params": organ_params,
            "organ_size_kb_fp32": round(organ_params * 4 / 1024, 2),
            "optimizer": "AdamW",
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "train_losses": train_losses,
            "wall_sec": round(time.time() - t0, 2),
        },
        "metrics_blind": {
            "donor_baseline": donor_base,
            "donor_with_organ": donor_with_organ,
            "donor_val_with_organ": val_with_organ,
            "target_baseline": target_base,
            "target_frozen_transfer": target_transfer,
            "target_random_control": target_random,
            "target_permuted_control": target_permuted,
            "target_socket_aligned": target_socket_aligned,
        },
        "loss_transfer_summary": {
            "delta_donor_loss": round(donor_base["loss"] - donor_with_organ["loss"], 4),
            "delta_target_frozen_loss": round(target_base["loss"] - target_transfer["loss"], 4),
            "delta_target_socket_loss": round(target_base["loss"] - target_socket_aligned["loss"], 4),
            "delta_target_random_loss": round(target_base["loss"] - target_random["loss"], 4),
            "delta_target_permuted_loss": round(target_base["loss"] - target_permuted["loss"], 4),
            "TPR_loss_frozen": round((target_base["loss"] - target_transfer["loss"]) / (donor_base["loss"] - donor_with_organ["loss"]), 4) if abs(donor_base["loss"] - donor_with_organ["loss"]) > 1e-6 else None,
            "TPR_loss_socket": round((target_base["loss"] - target_socket_aligned["loss"]) / (donor_base["loss"] - donor_with_organ["loss"]), 4) if abs(donor_base["loss"] - donor_with_organ["loss"]) > 1e-6 else None,
        },
        "transfer_summary": {
            "delta_donor_strict": round(d_donor, 4),
            "delta_target_strict": round(d_target, 4),
            "TPR_frozen": tpr,
            "delta_target_aligned": round(target_socket_aligned["strict_exact"] - target_base["strict_exact"], 4),
            "TPR_after_socket": round((target_socket_aligned["strict_exact"] - target_base["strict_exact"]) / d_donor, 4) if abs(d_donor) > 1e-6 else None,
        },
    }

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(passport, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(passport["transfer_summary"], indent=2))
    print(f"Saved Training Passport: {args.out_report}")


if __name__ == "__main__":
    main()
