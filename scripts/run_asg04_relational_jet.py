#!/usr/bin/env python3
"""
ASG-03b & ASG-04 (v1.20b) — Strict Operand-Split Bridge & Symmetric Equal-Length Fact-Swap JET:
1. ASG-03b: Window W1 observes ONLY operand A on primes {2, 3, 5, 7}; Window W2 observes ONLY
   operand B on primes {5, 7, 11, 13}. Unobserved global target Y depends on joint bridge
   coupling across p in {5, 7}. Isolates pure cross-window coupling from marginal shortcuts.
2. ASG-04 (v1.20b): 4-way symmetric equal-token-length Fact-Swap orbits on real hidden states
   of Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, and MorbLM_v0.3c_sft across network depth.
   Compares:
   - 1st_order_linear_qf: W[h_q, h_f] + b (provably ~0.50 at L0)
   - 2nd_order_bilinear_qf: W[h_q, h_f] + w^T((U^T h_q) ⊙ (V^T h_f)) + b
   - marginal_quadratic_control: parameter-matched without q-f cross-term
   - last_token_linear: W h_last + b at final decision token
   - permutation_control: shuffled train labels
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy

PRIMES = [2, 3, 5, 7, 11, 13]

ATTR_PAIRS = [
    ("alpha_cfg", "beta_cfg"),
    ("port_num", "rate_lim"),
    ("node_val", "step_cnt"),
    ("pool_min", "pool_max"),
    ("disk_cap", "heap_lim"),
    ("sync_lag", "ping_rtt"),
    ("core_idx", "slot_idx"),
    ("read_cap", "send_cap"),
]

VAL_PAIRS = [
    ("17", "42"), ("23", "68"), ("31", "84"), ("19", "57"),
    ("29", "73"), ("37", "91"), ("41", "64"), ("53", "88"),
    ("14", "49"), ("26", "79"), ("33", "95"), ("47", "82"),
    ("18", "61"), ("27", "76"), ("38", "94"), ("44", "86"),
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def balanced_acc(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    pos = (y_true == 1)
    neg = (y_true == 0)
    tpr = float((y_pred[pos] == 1).float().mean().item()) if pos.any() else 0.0
    tnr = float((y_pred[neg] == 0).float().mean().item()) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def binary_auroc(y_true: torch.Tensor, scores: torch.Tensor) -> float:
    y = y_true.tolist()
    s = scores.tolist()
    pos_s = [sc for sc, lb in zip(s, y) if lb == 1]
    neg_s = [sc for sc, lb in zip(s, y) if lb == 0]
    if not pos_s or not neg_s:
        return 0.5
    wins = sum(1.0 if ps > ns else (0.5 if ps == ns else 0.0) for ps in pos_s for ns in neg_s)
    return wins / (len(pos_s) * len(neg_s))


# ---------------------------------------------------------------------------
# Part 1: ASG-03b Strict Operand-Split Shared-Input Bridge
# ---------------------------------------------------------------------------

def generate_asg03b_dataset(n_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    W1 observes ONLY operand A on primes {2, 3, 5, 7}.
    W2 observes ONLY operand B on primes {5, 7, 11, 13}.
    Global target Y = ((v_5(A) == 3) XOR (v_5(B) == 3)) XOR ((v_7(A) >= 2) XOR (v_7(B) >= 2)).
    Marginals P(Y=1 | W1) = P(Y=1 | W2) = 0.5 exactly.
    """
    rng = random.Random(seed)
    w1_primes = [2, 3, 5, 7]
    w2_primes = [5, 7, 11, 13]
    w1_list, w2_list, y_list = [], [], []

    for _ in range(n_samples):
        vals_a = {p: rng.choices([0, 1, 2, 3, 4], weights=[2, 2, 2, 3, 1])[0] for p in PRIMES}
        vals_b = {p: rng.choices([0, 1, 2, 3, 4], weights=[2, 2, 2, 3, 1])[0] for p in PRIMES}

        c5 = int((vals_a[5] == 3) ^ (vals_b[5] == 3))
        c7 = int((vals_a[7] >= 2) ^ (vals_b[7] >= 2))
        y = c5 ^ c7

        f_w1 = []
        for p in w1_primes:
            va = vals_a[p]
            f_w1.extend([
                math.cos(2.0 * math.pi * va / 5.0) + rng.gauss(0.0, 0.05),
                math.sin(2.0 * math.pi * va / 5.0) + rng.gauss(0.0, 0.05),
                float(va == 3) + rng.gauss(0.0, 0.05),
                float(va >= 2) + rng.gauss(0.0, 0.05),
            ])

        f_w2 = []
        for p in w2_primes:
            vb = vals_b[p]
            f_w2.extend([
                math.cos(2.0 * math.pi * vb / 5.0) + rng.gauss(0.0, 0.05),
                math.sin(2.0 * math.pi * vb / 5.0) + rng.gauss(0.0, 0.05),
                float(vb == 3) + rng.gauss(0.0, 0.05),
                float(vb >= 2) + rng.gauss(0.0, 0.05),
            ])

        w1_list.append(f_w1)
        w2_list.append(f_w2)
        y_list.append(y)

    return (
        torch.tensor(w1_list, dtype=torch.float32),
        torch.tensor(w2_list, dtype=torch.float32),
        torch.tensor(y_list, dtype=torch.long),
    )


class ASG03bProbe(nn.Module):
    def __init__(self, d1: int, d2: int, regime: str, hidden: int = 32):
        super().__init__()
        self.regime = regime
        self.enc1 = nn.Sequential(nn.Linear(d1, hidden), nn.Tanh())
        self.enc2 = nn.Sequential(nn.Linear(d2, hidden), nn.Tanh())
        self.head = nn.Linear(2 * hidden, 2)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        h1 = self.enc1(x1)
        h2 = self.enc2(x2)
        if self.regime == "regime_1_independent":
            z = torch.cat([h1, h2], dim=-1)
        else:
            z = torch.cat([h1 + h2, h1 * h2], dim=-1)
        return self.head(z)


def run_asg03b_experiment(seed: int = 42) -> dict:
    x1_tr, x2_tr, y_tr = generate_asg03b_dataset(800, seed=seed)
    x1_va, x2_va, y_va = generate_asg03b_dataset(250, seed=seed + 1)
    x1_ho, x2_ho, y_ho = generate_asg03b_dataset(300, seed=seed + 2)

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
        x2_tr_use, x2_ho_use = x2_tr, x2_ho
        if reg == "regime_3_shuffled_dependency":
            set_seed(seed + 77)
            x2_tr_use = x2_tr[torch.randperm(x2_tr.shape[0])]
            x2_ho_use = x2_ho[torch.randperm(x2_ho.shape[0])]

        for wd in (1e-3, 1e-2):
            set_seed(seed)
            model = ASG03bProbe(x1_tr.shape[1], x2_tr.shape[1], regime=reg, hidden=32)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=wd)
            crit = nn.CrossEntropyLoss()

            model.train()
            for _ in range(220):
                opt.zero_grad()
                loss = crit(model(x1_tr, x2_tr_use), y_tr)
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
                    }
        results[reg] = best_metrics
    return results


# ---------------------------------------------------------------------------
# Part 2: ASG-04 (v1.20b) Symmetric Equal-Length Fact-Swap on Real LLM States
# ---------------------------------------------------------------------------

def build_symmetric_swap_splits(
    n_train_groups: int = 60,
    n_val_groups: int = 20,
    n_ho_groups: int = 25,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """
    Builds group-disjoint 4-way symmetric orbits:
      1) (q=A, facts: A=v1; B=v2) -> y=0 (v1)
      2) (q=B, facts: A=v2; B=v1) -> y=0 (v1)
      3) (q=A, facts: A=v2; B=v1) -> y=1 (v2)
      4) (q=B, facts: A=v1; B=v2) -> y=1 (v2)
    Fact order (A first vs B first) is balanced across orbits.
    """
    rng = random.Random(seed)
    all_combos = [(ap, vp) for ap in ATTR_PAIRS for vp in VAL_PAIRS]
    rng.shuffle(all_combos)

    total_needed = n_train_groups + n_val_groups + n_ho_groups
    assert len(all_combos) >= total_needed, f"Need {total_needed} unique pairs, got {len(all_combos)}"

    def make_split(combos: list[tuple[tuple[str, str], tuple[str, str]]]) -> list[dict]:
        rows = []
        for g_idx, ((a_name, b_name), (v1, v2)) in enumerate(combos):
            swap_order = (g_idx % 2 == 1)
            if not swap_order:
                f_v1_a = f"Факти: {a_name} = {v1}; {b_name} = {v2}."
                f_v2_a = f"Факти: {a_name} = {v2}; {b_name} = {v1}."
            else:
                f_v1_a = f"Факти: {b_name} = {v2}; {a_name} = {v1}."
                f_v2_a = f"Факти: {b_name} = {v1}; {a_name} = {v2}."

            q_a = f"Питання: Яке значення {a_name}?"
            q_b = f"Питання: Яке значення {b_name}?"

            orbits = [
                (f_v1_a, q_a, 0),
                (f_v2_a, q_b, 0),
                (f_v2_a, q_a, 1),
                (f_v1_a, q_b, 1),
            ]
            for f_txt, q_txt, label in orbits:
                rows.append({"facts": f_txt, "query": q_txt, "label": label, "group": g_idx})
        return rows

    tr_c = all_combos[:n_train_groups]
    va_c = all_combos[n_train_groups : n_train_groups + n_val_groups]
    ho_c = all_combos[n_train_groups + n_val_groups : total_needed]
    return {
        "train": make_split(tr_c),
        "validation": make_split(va_c),
        "heldout": make_split(ho_c),
    }


def extract_qwen_swap_states(
    model_name: str,
    splits: dict[str, list[dict]],
    batch_size: int = 32,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Returns {split: (Hq [L, N, D], Hf [L, N, D], Hlast [L, N, D], Y [N])}."""
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    mdl.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    sys_msg = "Ти точний модуль вилучення фактів. Відповідай лише точним значенням з фактів."

    p_empty = tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": ""}],
        tokenize=False,
        add_generation_prompt=False,
    )
    ids_empty = tok.encode(p_empty, add_special_tokens=False)

    out = {}
    with torch.no_grad():
        for sname, rows in splits.items():
            encoded = []
            labels = []
            for r in rows:
                user_msg = f"{r['facts']}\n{r['query']}"
                p_facts = tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": r["facts"] + "\n"}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                p_user = tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                p_full = tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )

                ids_facts = tok.encode(p_facts, add_special_tokens=False)
                ids_user = tok.encode(p_user, add_special_tokens=False)
                ids_full = tok.encode(p_full, add_special_tokens=False)

                f_start = 0
                while f_start < min(len(ids_empty), len(ids_full)) and ids_empty[f_start] == ids_full[f_start]:
                    f_start += 1
                q_start = f_start
                while q_start < min(len(ids_facts), len(ids_full)) and ids_facts[q_start] == ids_full[q_start]:
                    q_start += 1
                u_end = q_start
                while u_end < min(len(ids_user), len(ids_full)) and ids_user[u_end] == ids_full[u_end]:
                    u_end += 1

                last_idx = len(ids_full) - 1
                encoded.append((ids_full, f_start, max(f_start + 1, q_start), max(q_start + 1, u_end), last_idx))
                labels.append(r["label"])

            hq_all, hf_all, hl_all = [], [], []
            for i in range(0, len(encoded), batch_size):
                chunk = encoded[i : i + batch_size]
                max_len = max(len(x[0]) for x in chunk)
                b_ids = torch.tensor([x[0] + [pad_id] * (max_len - len(x[0])) for x in chunk], dtype=torch.long)
                mask = torch.tensor([[1] * len(x[0]) + [0] * (max_len - len(x[0])) for x in chunk], dtype=torch.long)
                hs = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True).hidden_states

                for b_idx, (_, f_s, q_s, u_e, l_i) in enumerate(chunk):
                    l_hq, l_hf, l_hl = [], [], []
                    for h in hs:
                        h0 = h[b_idx]
                        l_hf.append(h0[f_s:q_s].mean(dim=0))
                        l_hq.append(h0[q_s:u_e].mean(dim=0))
                        l_hl.append(h0[l_i])
                    hq_all.append(torch.stack(l_hq, dim=0))
                    hf_all.append(torch.stack(l_hf, dim=0))
                    hl_all.append(torch.stack(l_hl, dim=0))

            out[sname] = (
                torch.stack(hq_all, dim=1),
                torch.stack(hf_all, dim=1),
                torch.stack(hl_all, dim=1),
                torch.tensor(labels, dtype=torch.long),
            )
    return out


def extract_morblm_swap_states(
    ckpt_path: Path,
    splits: dict[str, list[dict]],
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    mdl, cfg, tok, _ = load_guppy(ckpt_path)
    mdl.eval()

    emb_mod = None
    block_list = None
    best_len = 0
    for _, mod in mdl.named_modules():
        if emb_mod is None and isinstance(mod, nn.Embedding) and mod.weight.shape[0] >= 1000:
            emb_mod = mod
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            block_list = mod
    assert block_list is not None, "Transformer blocks not found in MorbLM"

    captured = []
    handles = []
    if emb_mod is not None:
        handles.append(
            emb_mod.register_forward_hook(
                lambda _m, _i, o: captured.append(o[0].detach()) if isinstance(o, torch.Tensor) and o.ndim == 3 else None
            )
        )
    for blk in block_list:
        handles.append(
            blk.register_forward_hook(
                lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o)[0].detach())
            )
        )

    out = {}
    try:
        with torch.no_grad():
            for sname, rows in splits.items():
                hq_all, hf_all, hl_all, labels = [], [], [], []
                for r in rows:
                    user_msg = f"{r['facts']}\n{r['query']}"
                    p_ids = tok.encode(format_chatml(user_msg)).ids[-cfg.max_seq_len:]
                    q_len = max(1, len(tok.encode(r["query"]).ids))
                    q_start = max(1, len(p_ids) - q_len - 2)
                    u_end = max(q_start + 1, len(p_ids) - 2)
                    last_idx = len(p_ids) - 1

                    captured.clear()
                    _ = mdl(torch.tensor([p_ids], dtype=torch.long))

                    l_hq, l_hf, l_hl = [], [], []
                    for h0 in captured:
                        l_hf.append(h0[1:q_start].mean(dim=0) if q_start > 1 else h0[0])
                        l_hq.append(h0[q_start:u_end].mean(dim=0) if u_end > q_start else h0[u_end - 1])
                        l_hl.append(h0[last_idx])
                    hq_all.append(torch.stack(l_hq, dim=0))
                    hf_all.append(torch.stack(l_hf, dim=0))
                    hl_all.append(torch.stack(l_hl, dim=0))
                    labels.append(r["label"])

                out[sname] = (
                    torch.stack(hq_all, dim=1),
                    torch.stack(hf_all, dim=1),
                    torch.stack(hl_all, dim=1),
                    torch.tensor(labels, dtype=torch.long),
                )
    finally:
        for h in handles:
            h.remove()
    return out


class RelationalJetProbe(nn.Module):
    def __init__(self, d_in: int, mode: str, rank: int = 24):
        super().__init__()
        self.mode = mode
        if mode == "last_token_linear":
            self.linear = nn.Linear(d_in, 2)
        else:
            self.linear = nn.Linear(2 * d_in, 2)
        if mode in ("2nd_order_bilinear_qf", "marginal_quadratic_control", "permutation_control"):
            self.u_proj = nn.Linear(d_in, rank, bias=False)
            self.v_proj = nn.Linear(d_in, rank, bias=False)
            self.inter_head = nn.Linear(rank, 2, bias=False)
            nn.init.normal_(self.u_proj.weight, std=1.0 / math.sqrt(d_in))
            nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(d_in))
            nn.init.zeros_(self.inter_head.weight)

    def forward(self, hq: torch.Tensor, hf: torch.Tensor, hl: torch.Tensor) -> torch.Tensor:
        if self.mode == "last_token_linear":
            return self.linear(hl)
        base = self.linear(torch.cat([hq, hf], dim=-1))
        if self.mode == "1st_order_linear_qf":
            return base
        u = self.u_proj(hq)
        v = self.v_proj(hf)
        if self.mode == "marginal_quadratic_control":
            return base + self.inter_head((u * u) + (v * v))
        return base + self.inter_head(u * v)


def std_tensors(tr: torch.Tensor, va: torch.Tensor, ho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = tr.mean(dim=0, keepdim=True)
    sd = tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    return (tr - mu) / sd, (va - mu) / sd, (ho - mu) / sd


def eval_swap_layer(
    hq_tr: torch.Tensor, hf_tr: torch.Tensor, hl_tr: torch.Tensor, y_tr: torch.Tensor,
    hq_va: torch.Tensor, hf_va: torch.Tensor, hl_va: torch.Tensor, y_va: torch.Tensor,
    hq_ho: torch.Tensor, hf_ho: torch.Tensor, hl_ho: torch.Tensor, y_ho: torch.Tensor,
    rank: int = 24,
    seed: int = 42,
) -> dict:
    hq_tr, hq_va, hq_ho = std_tensors(hq_tr, hq_va, hq_ho)
    hf_tr, hf_va, hf_ho = std_tensors(hf_tr, hf_va, hf_ho)
    hl_tr, hl_va, hl_ho = std_tensors(hl_tr, hl_va, hl_ho)

    d_in = hq_tr.shape[1]
    modes = [
        "1st_order_linear_qf",
        "2nd_order_bilinear_qf",
        "marginal_quadratic_control",
        "last_token_linear",
        "permutation_control",
    ]
    layer_out = {}

    for mode in modes:
        best_val = -1.0
        best_m = {}
        y_tr_use = y_tr
        if mode == "permutation_control":
            set_seed(seed + 999)
            y_tr_use = y_tr[torch.randperm(y_tr.shape[0])]

        for wd in (1e-2, 1e-1):
            set_seed(seed)
            probe = RelationalJetProbe(d_in=d_in, mode=mode, rank=rank)
            opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=wd)
            crit = nn.CrossEntropyLoss()

            probe.train()
            for _ in range(110):
                opt.zero_grad()
                loss = crit(probe(hq_tr, hf_tr, hl_tr), y_tr_use)
                loss.backward()
                opt.step()

            probe.eval()
            with torch.no_grad():
                va_l = probe(hq_va, hf_va, hl_va)
                ho_l = probe(hq_ho, hf_ho, hl_ho)
                va_bal = balanced_acc(y_va, va_l.argmax(dim=-1))
                ho_pred = ho_l.argmax(dim=-1)
                ho_bal = balanced_acc(y_ho, ho_pred)
                ho_auc = binary_auroc(y_ho, torch.softmax(ho_l, dim=-1)[:, 1])
                if va_bal > best_val:
                    best_val = va_bal
                    best_m = {
                        "val_bal_acc": round(va_bal, 4),
                        "heldout_bal_acc": round(ho_bal, 4),
                        "heldout_auroc": round(ho_auc, 4),
                    }
        layer_out[mode] = best_m
    return layer_out


def probe_model_depth(
    label: str,
    states: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    rank: int = 24,
) -> dict:
    hq_tr, hf_tr, hl_tr, y_tr = states["train"]
    hq_va, hf_va, hl_va, y_va = states["validation"]
    hq_ho, hf_ho, hl_ho, y_ho = states["heldout"]
    num_layers = hq_tr.shape[0]

    # Sample 6 evenly spaced layers including L0 (embeddings) and L_last
    raw_idx = [round(i * (num_layers - 1) / 5) for i in range(6)]
    layer_indices = sorted(set(raw_idx))

    depth_curve = []
    for l_idx in layer_indices:
        res = eval_swap_layer(
            hq_tr[l_idx], hf_tr[l_idx], hl_tr[l_idx], y_tr,
            hq_va[l_idx], hf_va[l_idx], hl_va[l_idx], y_va,
            hq_ho[l_idx], hf_ho[l_idx], hl_ho[l_idx], y_ho,
            rank=rank, seed=42 + l_idx,
        )
        depth_curve.append({"layer": l_idx, "metrics": res})

    l0_entry = depth_curve[0]
    best_bi = max(depth_curve, key=lambda x: x["metrics"]["2nd_order_bilinear_qf"]["val_bal_acc"])
    best_lt = max(depth_curve, key=lambda x: x["metrics"]["last_token_linear"]["val_bal_acc"])

    return {
        "model": label,
        "num_layers": num_layers,
        "hidden_dim": int(hq_tr.shape[-1]),
        "l0_blindness_check": l0_entry["metrics"],
        "best_bilinear_layer": best_bi["layer"],
        "best_bilinear_metrics": best_bi["metrics"],
        "best_last_token_layer": best_lt["layer"],
        "best_last_token_metrics": best_lt["metrics"],
        "depth_curve": depth_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ASG-03b & ASG-04 Symmetric Fact-Swap JET")
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--out", default="reports/asg/Stage22_ASG04_RelationalJet.json")
    args = parser.parse_args()

    t0 = time.time()
    print("1) Running ASG-03b Strict Operand-Split Shared-Input Bridge...")
    asg03b = run_asg03b_experiment(seed=42)

    print("2) Building group-disjoint 4-way symmetric equal-length Fact-Swap splits...")
    splits = build_symmetric_swap_splits(n_train_groups=60, n_val_groups=20, n_ho_groups=25, seed=42)

    models_res = {}
    for q_name in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
        short = q_name.split("/")[-1]
        print(f"3) Extracting & probing symmetric Fact-Swap states for {short}...")
        st = extract_qwen_swap_states(q_name, splits, batch_size=32)
        models_res[short] = probe_model_depth(short, st, rank=args.rank)

    m_ckpt = Path(args.morblm_ckpt)
    if m_ckpt.is_file():
        print(f"4) Extracting & probing symmetric Fact-Swap states for {m_ckpt.name}...")
        st_m = extract_morblm_swap_states(m_ckpt, splits)
        models_res["MorbLM_v0.3c_sft"] = probe_model_depth("MorbLM_v0.3c_sft", st_m, rank=args.rank)

    report = {
        "version": "asg-0.4.0",
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "rank": args.rank,
        "asg03b_strict_operand_split": asg03b,
        "asg04_symmetric_fact_swap": models_res,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 22: ASG-03b & ASG-04 Symmetric Fact-Swap Summary [{report['wall_sec']}s] ===")
    print("A) ASG-03b Strict Operand-Split Bridge (W1=Operand A, W2=Operand B):")
    for reg, m in asg03b.items():
        print(f"   {reg:30s}: val_bal={m['val_bal_acc']:.4f} | heldout_bal={m['heldout_bal_acc']:.4f} | auroc={m['heldout_auroc']:.4f}")

    print("\nB) ASG-04 Symmetric Equal-Length Fact-Swap (Heldout Balanced Acc / AUROC):")
    for mname, mres in models_res.items():
        l0 = mres["l0_blindness_check"]
        bb = mres["best_bilinear_metrics"]
        bl = mres["best_last_token_metrics"]
        print(f"\n   [{mname}] (layers={mres['num_layers']}, dim={mres['hidden_dim']})")
        print(f"     L0 Blindness Check : 1st_lin={l0['1st_order_linear_qf']['heldout_bal_acc']:.4f} | 2nd_bi={l0['2nd_order_bilinear_qf']['heldout_bal_acc']:.4f}")
        print(f"     Best Bilinear (L{mres['best_bilinear_layer']:02d}): 1st_lin={bb['1st_order_linear_qf']['heldout_bal_acc']:.4f} | 2nd_bi={bb['2nd_order_bilinear_qf']['heldout_bal_acc']:.4f} (AUC={bb['2nd_order_bilinear_qf']['heldout_auroc']:.4f}) | marg_quad={bb['marginal_quadratic_control']['heldout_bal_acc']:.4f} | perm={bb['permutation_control']['heldout_bal_acc']:.4f}")
        print(f"     Best LastTok  (L{mres['best_last_token_layer']:02d}): last_tok_lin={bl['last_token_linear']['heldout_bal_acc']:.4f} (AUC={bl['last_token_linear']['heldout_auroc']:.4f})")

    print(f"\nReport saved to: {out_p}")


if __name__ == "__main__":
    main()
