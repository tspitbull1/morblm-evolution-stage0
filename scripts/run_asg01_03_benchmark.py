#!/usr/bin/env python3
"""
ASG-01 .. ASG-03 Benchmark (Arithmetic-Spectral Geometry):
1. ASG-01 & ASG-02: p-adic valuation (including order-3 regime v_p(n)=3) and overlapping
   local prime-frequency windows predicting an unobserved global height/coupling bound.
2. ASG-03: Three-regime controlled comparison:
   - Regime 1: Independent window measurements (no cross-window coupling)
   - Regime 2: Shared-input coupled measurements (exploiting overlapping bridge window)
   - Regime 3: Shared-input with shuffled cross-window dependencies (matched marginals/params)
3. ASG-01b (Real LLM Hidden States): Probing evidence multiplicity / transition order
   (single fact vs temporal state-transition chain vs contested conflict) across layers of
   Qwen2.5-0.5B-Instruct and MorbLM_v0.3c_sft.
"""

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def padic_val(n: int, p: int) -> int:
    if n == 0:
        return 0
    n = abs(n)
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def generate_asg_dataset(n_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Constructs a non-tautological local-to-global arithmetic dataset:
    - Latent integer triples (A, B, C) are built from prime powers including critical order-3 (v_p = 3)
      and shared bridge primes p_bridge in {5, 7, 11}.
    - Window W1 observes local modular/spectral projections on primes {2, 3, 5, 7}.
    - Window W2 observes local modular/spectral projections on primes {5, 7, 11, 13} (sharing {5, 7}).
    - Unobserved global target Y in {0, 1}: whether the coupled global height/radical ratio
      across the bridge primes satisfies the tight spectral bound (depends on joint order-3 alignment
      across W1 and W2, NOT recoverable from W1 or W2 marginals alone).
    Returns: (X_w1 [N, D1], X_w2 [N, D2], X_full [N, D1+D2], Y [N])
    """
    rng = random.Random(seed)
    w1_list, w2_list, y_list = [], [], []
    w1_primes = [2, 3, 5, 7]
    w2_primes = [5, 7, 11, 13]

    for _ in range(n_samples):
        # Sample valuations with intentional critical order-3 (v_p == 3) frequency
        vals_a = {p: rng.choices([0, 1, 2, 3, 4], weights=[3, 3, 2, 3, 1])[0] for p in PRIMES[:6]}
        vals_b = {p: rng.choices([0, 1, 2, 3, 4], weights=[3, 3, 2, 3, 1])[0] for p in PRIMES[:6]}

        # Bridge coupling on p=5 and p=7: determines unobserved global height class
        bridge_5_order3 = int((vals_a[5] == 3) ^ (vals_b[5] == 3))
        bridge_7_align = int((vals_a[7] >= 2) and (vals_b[7] >= 2) and ((vals_a[7] + vals_b[7]) % 2 == 1))
        order3_count = sum(1 for p in PRIMES[:6] if vals_a[p] == 3 or vals_b[p] == 3)
        y = int((bridge_5_order3 ^ bridge_7_align) if order3_count >= 1 else (vals_a[3] == 3))

        # Local window features: noisy spectral/modular summaries (do not expose raw exponents directly)
        f_w1 = []
        for p in w1_primes:
            va, vb = vals_a[p], vals_b[p]
            # Spectral window response: phase + order-3 resonance + small observation noise
            res_cos = math.cos(2.0 * math.pi * va / (p + 1)) + rng.gauss(0.0, 0.08)
            res_sin = math.sin(2.0 * math.pi * vb / (p + 1)) + rng.gauss(0.0, 0.08)
            ord3_ind = float((va == 3) or (vb == 3)) + rng.gauss(0.0, 0.08)
            f_w1.extend([res_cos, res_sin, ord3_ind])

        f_w2 = []
        for p in w2_primes:
            va, vb = vals_a[p], vals_b[p]
            res_cos = math.cos(2.0 * math.pi * va / (p + 1)) + rng.gauss(0.0, 0.08)
            res_sin = math.sin(2.0 * math.pi * vb / (p + 1)) + rng.gauss(0.0, 0.08)
            ord3_ind = float((va == 3) or (vb == 3)) + rng.gauss(0.0, 0.08)
            f_w2.extend([res_cos, res_sin, ord3_ind])

        w1_list.append(f_w1)
        w2_list.append(f_w2)
        y_list.append(y)

    x1 = torch.tensor(w1_list, dtype=torch.float32)
    x2 = torch.tensor(w2_list, dtype=torch.float32)
    y_t = torch.tensor(y_list, dtype=torch.long)
    return x1, x2, torch.cat([x1, x2], dim=-1), y_t


class ASGWindowProbe(nn.Module):
    def __init__(self, d1: int, d2: int, regime: str, hidden: int = 32):
        super().__init__()
        self.regime = regime
        self.enc1 = nn.Sequential(nn.Linear(d1, hidden), nn.Tanh())
        self.enc2 = nn.Sequential(nn.Linear(d2, hidden), nn.Tanh())
        # Matched parameter budget across regimes
        self.head = nn.Linear(2 * hidden, 2)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(x1)
        h2 = self.enc2(x2)
        if self.regime == "regime_1_independent":
            # Additive independent marginal representation (no cross-window interaction)
            z = torch.cat([h1, h2], dim=-1)
        else:
            # Shared-input coupled representation: preserves additive + cross-window interaction
            z = torch.cat([h1 + h2, h1 * h2], dim=-1)
        return self.head(z)


def balanced_acc(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    pos = (y_true == 1)
    neg = (y_true == 0)
    tpr = float((y_pred[pos] == 1).float().mean().item()) if pos.any() else 0.0
    tnr = float((y_pred[neg] == 0).float().mean().item()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def multiclass_bal_acc(y_true: torch.Tensor, y_pred: torch.Tensor, k: int) -> float:
    recs = []
    for c in range(k):
        m = (y_true == c)
        if m.any():
            recs.append(float((y_pred[m] == c).float().mean().item()))
    return sum(recs) / max(1, len(recs))


def binary_auroc(y_true: torch.Tensor, scores: torch.Tensor) -> float:
    y = y_true.tolist()
    s = scores.tolist()
    pos_s = [sc for sc, lb in zip(s, y) if lb == 1]
    neg_s = [sc for sc, lb in zip(s, y) if lb == 0]
    if not pos_s or not neg_s:
        return 0.5
    wins = sum(1.0 if ps > ns else (0.5 if ps == ns else 0.0) for ps in pos_s for ns in neg_s)
    return wins / (len(pos_s) * len(neg_s))


def run_asg03_experiment(seed: int = 42) -> dict:
    x1_tr, x2_tr, _, y_tr = generate_asg_dataset(600, seed=seed)
    x1_va, x2_va, _, y_va = generate_asg_dataset(200, seed=seed + 1)
    x1_ho, x2_ho, _, y_ho = generate_asg_dataset(250, seed=seed + 2)

    # Standardize per window using train stats
    for idx, (tr, va, ho) in enumerate([(x1_tr, x1_va, x1_ho), (x2_tr, x2_va, x2_ho)]):
        mu = tr.mean(dim=0, keepdim=True)
        sd = tr.std(dim=0, keepdim=True).clamp_min(1e-5)
        if idx == 0:
            x1_tr, x1_va, x1_ho = (tr - mu) / sd, (va - mu) / sd, (ho - mu) / sd
        else:
            x2_tr, x2_va, x2_ho = (tr - mu) / sd, (va - mu) / sd, (ho - mu) / sd

    regimes = [
        "regime_1_independent",
        "regime_2_shared_input",
        "regime_3_shuffled_dependency",
    ]
    results = {}

    for reg in regimes:
        best_val = -1.0
        best_metrics = {}
        x2_tr_use = x2_tr
        x2_ho_use = x2_ho
        if reg == "regime_3_shuffled_dependency":
            set_seed(seed + 99)
            x2_tr_use = x2_tr[torch.randperm(x2_tr.shape[0])]
            x2_ho_use = x2_ho[torch.randperm(x2_ho.shape[0])]

        for wd in (1e-3, 1e-2, 5e-2):
            set_seed(seed)
            model = ASGWindowProbe(x1_tr.shape[1], x2_tr.shape[1], regime=reg, hidden=32)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=wd)
            crit = nn.CrossEntropyLoss()

            model.train()
            for _ in range(180):
                opt.zero_grad()
                out = model(x1_tr, x2_tr_use)
                loss = crit(out, y_tr)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                va_logits = model(x1_va, x2_va)
                ho_logits = model(x1_ho, x2_ho_use)
                va_bal = balanced_acc(y_va, va_logits.argmax(dim=-1))
                ho_pred = ho_logits.argmax(dim=-1)
                ho_bal = balanced_acc(y_ho, ho_pred)
                ho_auc = binary_auroc(y_ho, torch.softmax(ho_logits, dim=-1)[:, 1])
                if va_bal > best_val:
                    best_val = va_bal
                    best_metrics = {
                        "val_bal_acc": round(va_bal, 4),
                        "heldout_bal_acc": round(ho_bal, 4),
                        "heldout_auroc": round(ho_auc, 4),
                        "weight_decay": wd,
                    }
        results[reg] = best_metrics

    return results


def parse_evidence_multiplicity(rows: list[dict]) -> list[int]:
    """
    Classifies structural multiplicity/order of evidence in facts block:
      0: Single static state or missing key (order 1)
      1: Temporal state-transition chain ('змінився з ... на ...', order >= 2)
      2: Contested multi-source conflict ('Джерело A' / 'Джерело B')
    """
    labels = []
    for r in rows:
        facts = r["messages"][1]["content"].split("Питання:", 1)[0]
        if "Джерело A" in facts or "Джерело B" in facts:
            labels.append(2)
        elif "змінився" in facts or facts.count("=") >= 2:
            labels.append(1)
        else:
            labels.append(0)
    return labels


def extract_spectral_layer_features_qwen(model_name: str, splits: dict[str, list[dict]], batch_size: int = 16) -> dict[str, torch.Tensor]:
    """
    Extracts per-layer spectral/geometric summary features from real hidden states:
    [mean_norm, std_norm, top1_singular_ratio, spectral_entropy, q_f_cosine_sim] per layer.
    Returns {split: Tensor[L, N, 5]}.
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    mdl.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    out = {}
    with torch.no_grad():
        for sname, rows in splits.items():
            encoded = []
            for r in rows:
                sys_msg = r["messages"][0]["content"]
                u_msg = r["messages"][1]["content"]
                parts = u_msg.split("Питання:", 1)
                facts_txt = parts[0].strip()
                query_txt = ("Питання:" + parts[1]).strip() if len(parts) > 1 else u_msg.strip()
                full_prompt = tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": u_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prefix_prompt = tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": ""}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                sys_len = max(1, len(tok.encode(prefix_prompt, add_special_tokens=False)) - 2)
                full_ids = tok.encode(full_prompt, add_special_tokens=False)
                q_len = max(1, len(tok.encode(query_txt, add_special_tokens=False)))
                f_len = max(1, len(tok.encode(facts_txt, add_special_tokens=False)))
                user_end = max(sys_len + 2, len(full_ids) - 3)
                q_start = max(sys_len + 1, user_end - q_len)
                f_start = max(sys_len, q_start - f_len)
                encoded.append((full_ids, f_start, q_start, user_end))

            sample_feats = []
            for i in range(0, len(encoded), batch_size):
                chunk = encoded[i : i + batch_size]
                max_len = max(len(x[0]) for x in chunk)
                b_ids = torch.tensor([x[0] + [pad_id] * (max_len - len(x[0])) for x in chunk], dtype=torch.long)
                mask = torch.tensor([[1] * len(x[0]) + [0] * (max_len - len(x[0])) for x in chunk], dtype=torch.long)
                hs = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True).hidden_states

                for b_idx, (_, f_start, q_start, user_end) in enumerate(chunk):
                    layer_vecs = []
                    for h in hs:
                        h0 = h[b_idx, sys_len:user_end]  # (T_u, D)
                        norms = h0.norm(dim=-1)
                        mean_n = norms.mean()
                        std_n = norms.std() if h0.shape[0] > 1 else torch.tensor(0.0)
                        svals = torch.linalg.svdvals(h0.float())
                        p_s = (svals ** 2) / (svals ** 2).sum().clamp_min(1e-8)
                        top1_r = p_s[0]
                        spec_ent = -(p_s * p_s.clamp_min(1e-8).log()).sum() / max(1.0, math.log(max(2, len(p_s))))

                        hf = h[b_idx, f_start:q_start].mean(dim=0) if q_start > f_start else h[b_idx, max(0, q_start - 1)]
                        hq = h[b_idx, q_start:user_end].mean(dim=0) if user_end > q_start else h[b_idx, user_end - 1]
                        cos_qf = torch.nn.functional.cosine_similarity(hf.unsqueeze(0), hq.unsqueeze(0)).squeeze(0)
                        layer_vecs.append(torch.stack([mean_n, std_n, top1_r, spec_ent, cos_qf]))
                    sample_feats.append(torch.stack(layer_vecs, dim=0))  # (L, 5)
            out[sname] = torch.stack(sample_feats, dim=1)  # (L, N, 5)
    return out


def extract_spectral_layer_features_morblm(ckpt_path: Path, splits: dict[str, list[dict]]) -> dict[str, torch.Tensor]:
    mdl, cfg, tok, _ = load_guppy(ckpt_path)
    mdl.eval()
    block_list, best_len = None, 0
    for _, mod in mdl.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            block_list = mod
    assert block_list is not None

    captured, handles = [], []
    for blk in block_list:
        handles.append(blk.register_forward_hook(lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o)[0].detach())))

    out = {}
    try:
        with torch.no_grad():
            for sname, rows in splits.items():
                sample_feats = []
                for r in rows:
                    u_msg = r["messages"][1]["content"]
                    parts = u_msg.split("Питання:", 1)
                    q_txt = ("Питання:" + parts[1]).strip() if len(parts) > 1 else u_msg.strip()
                    p_ids = tok.encode(format_chatml(u_msg)).ids[-cfg.max_seq_len:]
                    q_len = min(max(1, len(tok.encode(q_txt).ids)), max(1, len(p_ids) - 2))
                    q_start = max(1, len(p_ids) - q_len - 2)
                    captured.clear()
                    _ = mdl(torch.tensor([p_ids], dtype=torch.long))

                    layer_vecs = []
                    for h0 in captured:
                        seg = h0[1:-1] if h0.shape[0] > 2 else h0
                        norms = seg.norm(dim=-1)
                        mean_n = norms.mean()
                        std_n = norms.std() if seg.shape[0] > 1 else torch.tensor(0.0)
                        svals = torch.linalg.svdvals(seg.float())
                        p_s = (svals ** 2) / (svals ** 2).sum().clamp_min(1e-8)
                        top1_r = p_s[0]
                        spec_ent = -(p_s * p_s.clamp_min(1e-8).log()).sum() / max(1.0, math.log(max(2, len(p_s))))
                        hf = h0[1:q_start].mean(dim=0) if q_start > 1 else h0[0]
                        hq = h0[q_start:-1].mean(dim=0) if h0.shape[0] - 1 > q_start else h0[-1]
                        cos_qf = torch.nn.functional.cosine_similarity(hf.unsqueeze(0), hq.unsqueeze(0)).squeeze(0)
                        layer_vecs.append(torch.stack([mean_n, std_n, top1_r, spec_ent, cos_qf]))
                    sample_feats.append(torch.stack(layer_vecs, dim=0))
                out[sname] = torch.stack(sample_feats, dim=1)
    finally:
        for h in handles:
            h.remove()
    return out


def probe_spectral_multiplicity(feats: dict[str, torch.Tensor], labels: dict[str, list[int]], seed: int = 42) -> dict:
    x_tr, x_va, x_ho = feats["train"], feats["validation"], feats["heldout"]
    y_tr = torch.tensor(labels["train"], dtype=torch.long)
    y_va = torch.tensor(labels["validation"], dtype=torch.long)
    y_ho = torch.tensor(labels["heldout"], dtype=torch.long)
    num_layers = x_tr.shape[0]

    best_layer = 0
    best_val = -1.0
    best_summary = {}

    for l_idx in range(num_layers):
        xt, xv, xh = x_tr[l_idx], x_va[l_idx], x_ho[l_idx]
        mu = xt.mean(dim=0, keepdim=True)
        sd = xt.std(dim=0, keepdim=True).clamp_min(1e-5)
        xt, xv, xh = (xt - mu) / sd, (xv - mu) / sd, (xh - mu) / sd

        res_layer = {}
        for mode in ("spectral_probe", "random_control", "permutation_control"):
            set_seed(seed + l_idx)
            xt_m, xv_m, xh_m, yt_m = xt, xv, xh, y_tr
            if mode == "random_control":
                xt_m, xv_m, xh_m = torch.randn_like(xt), torch.randn_like(xv), torch.randn_like(xh)
            elif mode == "permutation_control":
                yt_m = y_tr[torch.randperm(y_tr.shape[0])]

            clf = nn.Sequential(nn.Linear(xt.shape[1], 16), nn.Tanh(), nn.Linear(16, 3))
            opt = torch.optim.AdamW(clf.parameters(), lr=5e-3, weight_decay=1e-2)
            counts = torch.bincount(yt_m, minlength=3).float().clamp_min(1.0)
            crit = nn.CrossEntropyLoss(weight=counts.sum() / (3.0 * counts))

            clf.train()
            for _ in range(150):
                opt.zero_grad()
                loss = crit(clf(xt_m), yt_m)
                loss.backward()
                opt.step()

            clf.eval()
            with torch.no_grad():
                va_b = multiclass_bal_acc(y_va, clf(xv_m).argmax(dim=-1), 3)
                ho_b = multiclass_bal_acc(y_ho, clf(xh_m).argmax(dim=-1), 3)
                res_layer[mode] = {"val_bal_acc": round(va_b, 4), "heldout_bal_acc": round(ho_b, 4)}

        if res_layer["spectral_probe"]["val_bal_acc"] > best_val:
            best_val = res_layer["spectral_probe"]["val_bal_acc"]
            best_layer = l_idx
            best_summary = res_layer

    return {"best_layer": best_layer, "num_layers": num_layers, "metrics": best_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="ASG-01..03 Arithmetic-Spectral Geometry Benchmark")
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--max-train", type=int, default=200)
    parser.add_argument("--max-eval", type=int, default=80)
    parser.add_argument("--out", default="reports/asg/Stage21_ASG01_03_Benchmark.json")
    args = parser.parse_args()

    t0 = time.time()
    print("Running ASG-01..03 (p-adic order-3 windows & 3-regime shared-input overlap)...")
    asg03 = run_asg03_experiment(seed=42)

    cdir = Path(args.corpus_dir)
    splits = {
        "train": load_jsonl(cdir / "train.jsonl")[:args.max_train],
        "validation": load_jsonl(cdir / "validation.jsonl")[:args.max_eval],
        "heldout": load_jsonl(cdir / "heldout.jsonl")[:args.max_eval],
    }
    mult_labels = {k: parse_evidence_multiplicity(v) for k, v in splits.items()}

    real_spectral = {}
    print(f"Running ASG-01b spectral multiplicity probe on {args.qwen_model}...")
    q_feats = extract_spectral_layer_features_qwen(args.qwen_model, splits, batch_size=16)
    real_spectral["Qwen2.5-0.5B-Instruct"] = probe_spectral_multiplicity(q_feats, mult_labels, seed=42)

    m_ckpt = Path(args.morblm_ckpt)
    if m_ckpt.is_file():
        print(f"Running ASG-01b spectral multiplicity probe on {m_ckpt.name}...")
        m_feats = extract_spectral_layer_features_morblm(m_ckpt, splits)
        real_spectral["MorbLM_v0.3c_sft"] = probe_spectral_multiplicity(m_feats, mult_labels, seed=42)

    report = {
        "version": "asg-0.1.0",
        "asg03_shared_input_overlap": asg03,
        "asg01b_real_spectral_multiplicity": real_spectral,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== ASG-01..03 Benchmark Summary [{report['wall_sec']}s] ===")
    print("1) ASG-03 Three-Regime Shared-Input Overlap (Unobserved Global Height Bound):")
    for reg, m in asg03.items():
        print(f"   {reg:30s}: val_bal={m['val_bal_acc']:.4f} | heldout_bal={m['heldout_bal_acc']:.4f} | auroc={m['heldout_auroc']:.4f}")
    print("\n2) ASG-01b Real Hidden-State Spectral Multiplicity (3-class Evidence Order):")
    for mname, res in real_spectral.items():
        mt = res["metrics"]
        print(f"   [{mname}] best_layer=L{res['best_layer']}: spectral={mt['spectral_probe']['heldout_bal_acc']:.4f} | random={mt['random_control']['heldout_bal_acc']:.4f} | perm={mt['permutation_control']['heldout_bal_acc']:.4f}")
    print(f"\nReport saved to: {out_p}")


if __name__ == "__main__":
    main()
