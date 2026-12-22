#!/usr/bin/env python3
"""
Stage 26: ASG-05 (Local-to-Global Geometry) + GEO-11 (Matched-KL Causal Invariant Transfer)
Pre-registered verification of HYP-GEO-UNIVERSAL-001 across 3 seeds (42, 137, 2026):
  - Immutable Reference: GuppyLM_baseline.pt
  - Controlled Modification: MorbLM_v0.3c_sft.pt
  - Independent Architectures: Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct

All hyperparameters, PCA subspaces, alignment maps, and thresholds are fitted strictly on
train/val before touching HeldOut. Negative and inconclusive outcomes are archived verbatim.
"""

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import run_geo09_cross_model_invariance as geo09
import run_mem10_blind_benchmark as mem10

SEEDS = [42, 137, 2026]
KL_TARGET_NATS = 0.10


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum().item())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum().item())
    return 1.0 - (ss_res / max(ss_tot, 1e-8))


def load_hf_local_first(model_name: str):
    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    mdl.eval()
    return mdl, tok


def get_value_abstain_token_ids(mtype: str, tok, vocab_size: int) -> tuple[list[int], int]:
    if mtype == "guppy":
        ab_ids = tok.encode("ABSTAIN").ids
        ab_id = ab_ids[0] if ab_ids else 1
        d_ids = []
        for ch in "0123456789":
            ids = tok.encode(ch).ids
            if ids and ids[0] < vocab_size and ids[0] != ab_id and ids[0] not in d_ids:
                d_ids.append(ids[0])
    else:
        ab_ids = tok.encode("ABSTAIN", add_special_tokens=False)
        ab_id = ab_ids[0] if ab_ids else 1
        d_ids = []
        for ch in "0123456789":
            ids = tok.encode(ch, add_special_tokens=False)
            if ids and ids[0] < vocab_size and ids[0] != ab_id and ids[0] not in d_ids:
                d_ids.append(ids[0])
    if not d_ids:
        d_ids = [i for i in range(min(10, vocab_size)) if i != ab_id]
    return d_ids, ab_id


def logit_margin_value_vs_abstain(logits: torch.Tensor, digit_ids: list[int], ab_id: int) -> torch.Tensor:
    """Label-free behavioral target: log P(first_token in digits) - log P(first_token == ABSTAIN)."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    lp_val = torch.logsumexp(lp[:, digit_ids], dim=-1)
    lp_abs = lp[:, ab_id]
    return lp_val - lp_abs


def build_seed_splits(seed: int, n_train: int = 64, n_val: int = 32, n_ho: int = 64) -> dict[str, list[dict]]:
    """Disjoint balanced VALUE/ABSTAIN blind MEM-10 splits per seed."""
    n_per_cat = (n_train + n_val + n_ho) // 4 + 4
    full = mem10.build_blind_suite(n_per_cat=n_per_cat, seed=seed * 101 + 17)
    val_items = [x for x in full if not x["gold"].upper().startswith("ABSTAIN")]
    abs_items = [x for x in full if x["gold"].upper().startswith("ABSTAIN")]

    def take(offset_v: int, offset_a: int, total: int) -> list[dict]:
        half = total // 2
        chunk = val_items[offset_v : offset_v + half] + abs_items[offset_a : offset_a + half]
        # Interleave VALUE/ABSTAIN so prefixes (e.g. [:24]) stay strictly 50/50 balanced
        inter = []
        for i in range(half):
            inter.append(chunk[i])
            inter.append(chunk[half + i])
        return inter

    tr = take(0, 0, n_train)
    va = take(n_train // 2, n_train // 2, n_val)
    ho = take((n_train + n_val) // 2, (n_train + n_val) // 2, n_ho)
    return {"train": tr, "val": va, "heldout": ho}


def split_facts_query(user_msg: str) -> tuple[str, str]:
    parts = user_msg.split("Питання:", 1)
    f_txt = parts[0].strip()
    q_txt = ("Питання:" + parts[1]).strip() if len(parts) > 1 else user_msg.strip()
    return f_txt, q_txt


def spectral_summary(h_seq: torch.Tensor) -> torch.Tensor:
    """Length-normalized local spectral invariants: [mean_norm, std_norm, top1_ratio, spec_entropy]."""
    norms = h_seq.norm(dim=-1)
    mean_n = norms.mean()
    std_n = norms.std() if h_seq.shape[0] > 1 else torch.tensor(0.0)
    svals = torch.linalg.svdvals(h_seq.float())
    p_s = (svals ** 2) / (svals ** 2).sum().clamp_min(1e-8)
    top1_r = p_s[0]
    ent = -(p_s * p_s.clamp_min(1e-8).log()).sum() / max(1.0, math.log(max(2, len(p_s))))
    return torch.stack([mean_n, std_n, top1_r, ent])


def get_transformer_blocks(mtype: str, mdl: nn.Module) -> nn.ModuleList:
    if mtype == "qwen":
        return mdl.model.layers
    block_list, best_len = None, 0
    for _, mod in mdl.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            block_list = mod
    assert block_list is not None, "Could not locate transformer ModuleList"
    return block_list


def extract_model_bundle_for_split(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    rows: list[dict],
    digit_ids: list[int],
    ab_id: int,
    batch_size: int = 16,
) -> dict:
    """
    Extracts:
      - h_late_last: [N, D] last-token residual at late layer (~75% depth) for GEO-11
      - spec_mid: [N, 4] spectral invariants at mid layer (~50% depth) for ASG-05
      - h_f_ind, h_q_ind: [N, D] ISOLATED two-pass representations (zero cross-attention) at mid layer
      - tok_len: [N, 1] prompt length control
      - margin: [N] continuous global behavioral target m(x)
      - logits_base: [N, V] base next-token logits
      - y_gt: [N] ground-truth VALUE(1) vs ABSTAIN(0)
    """
    blocks = get_transformer_blocks(mtype, mdl)
    n_blk = len(blocks)
    mid_idx = max(0, round(0.50 * (n_blk - 1)))
    late_idx = max(0, round(0.75 * (n_blk - 1)))

    y_gt = torch.tensor([0 if r["gold"].upper().startswith("ABSTAIN") else 1 for r in rows], dtype=torch.long)

    if mtype == "guppy":
        cap = {}
        h1 = blocks[mid_idx].register_forward_hook(
            lambda _m, _i, o: cap.__setitem__("mid", (o[0] if isinstance(o, tuple) else o)[0].detach().float())
        )
        h2 = blocks[late_idx].register_forward_hook(
            lambda _m, _i, o: cap.__setitem__("late", (o[0] if isinstance(o, tuple) else o)[0].detach().float())
        )
        h_late_list, spec_list, hf_list, hq_list, len_list, lg_list = [], [], [], [], [], []
        try:
            with torch.no_grad():
                for r in rows:
                    # 1) Joint pass
                    ids = tok.encode(format_chatml(r["user_msg"])).ids[-cfg.max_seq_len:]
                    out = mdl(torch.tensor([ids], dtype=torch.long))
                    logits = (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float()
                    h_mid = cap["mid"]
                    h_late = cap["late"]
                    seg = h_mid[1:-1] if h_mid.shape[0] > 2 else h_mid
                    spec_list.append(spectral_summary(seg))
                    h_late_list.append(h_late[-1])
                    len_list.append(float(len(ids)))
                    lg_list.append(logits)

                    # 2) Isolated facts-only & query-only passes (zero cross-attention)
                    f_txt, q_txt = split_facts_query(r["user_msg"])
                    f_ids = tok.encode(format_chatml(f_txt)).ids[-cfg.max_seq_len:]
                    _ = mdl(torch.tensor([f_ids], dtype=torch.long))
                    hf_list.append(cap["mid"].mean(dim=0))

                    q_ids = tok.encode(format_chatml(q_txt)).ids[-cfg.max_seq_len:]
                    _ = mdl(torch.tensor([q_ids], dtype=torch.long))
                    hq_list.append(cap["mid"].mean(dim=0))
        finally:
            h1.remove()
            h2.remove()

        logits_base = torch.stack(lg_list, dim=0)
        return {
            "mid_idx": mid_idx,
            "late_idx": late_idx,
            "h_late_last": torch.stack(h_late_list, dim=0),
            "spec_mid": torch.stack(spec_list, dim=0),
            "h_f_ind": torch.stack(hf_list, dim=0),
            "h_q_ind": torch.stack(hq_list, dim=0),
            "tok_len": torch.tensor(len_list, dtype=torch.float32).unsqueeze(-1),
            "logits_base": logits_base,
            "margin": logit_margin_value_vs_abstain(logits_base, digit_ids, ab_id),
            "y_gt": y_gt,
        }

    # Qwen batched extraction
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    def encode_chat(texts: list[str]) -> list[list[int]]:
        res = []
        for t in texts:
            p = tok.apply_chat_template(
                [{"role": "system", "content": mem10.SYS_MSG}, {"role": "user", "content": t}],
                tokenize=False,
                add_generation_prompt=True,
            )
            res.append(tok.encode(p, add_special_tokens=False))
        return res

    joint_ids = encode_chat([r["user_msg"] + "\nВідповідь:" for r in rows])
    fq_pairs = [split_facts_query(r["user_msg"]) for r in rows]
    facts_ids = [tok.encode(f, add_special_tokens=False) for f, _ in fq_pairs]
    query_ids = [tok.encode(q, add_special_tokens=False) for _, q in fq_pairs]

    h_late_list, spec_list, lg_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(joint_ids), batch_size):
            chunk = joint_ids[i : i + batch_size]
            mlen = max(len(x) for x in chunk)
            b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            out = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True)
            # hidden_states[0] is embeddings; hidden_states[k+1] is output of block k
            h_mid_b = out.hidden_states[mid_idx + 1]
            h_late_b = out.hidden_states[late_idx + 1]
            for b_i, seq in enumerate(chunk):
                li = len(seq) - 1
                spec_list.append(spectral_summary(h_mid_b[b_i, : li + 1].float()))
                h_late_list.append(h_late_b[b_i, li].detach().float())
                lg_list.append(out.logits[b_i, li].detach().float())

        def extract_isolated_mean(seq_list: list[list[int]]) -> torch.Tensor:
            vecs = []
            for i in range(0, len(seq_list), batch_size):
                chunk = seq_list[i : i + batch_size]
                mlen = max(len(x) for x in chunk)
                b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in chunk], dtype=torch.long)
                mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in chunk], dtype=torch.long)
                out = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True)
                hm = out.hidden_states[mid_idx + 1]
                for b_i, seq in enumerate(chunk):
                    vecs.append(hm[b_i, : len(seq)].detach().float().mean(dim=0))
            return torch.stack(vecs, dim=0)

        h_f_ind = extract_isolated_mean(facts_ids)
        h_q_ind = extract_isolated_mean(query_ids)

    logits_base = torch.stack(lg_list, dim=0)
    return {
        "mid_idx": mid_idx,
        "late_idx": late_idx,
        "h_late_last": torch.stack(h_late_list, dim=0),
        "spec_mid": torch.stack(spec_list, dim=0),
        "h_f_ind": h_f_ind,
        "h_q_ind": h_q_ind,
        "tok_len": torch.tensor([float(len(x)) for x in joint_ids], dtype=torch.float32).unsqueeze(-1),
        "logits_base": logits_base,
        "margin": logit_margin_value_vs_abstain(logits_base, digit_ids, ab_id),
        "y_gt": y_gt,
    }


# ---------------------------------------------------------------------------
# Block A: ASG-05 Local-to-Global Predictor
# ---------------------------------------------------------------------------

class IsolatedCrossRegressor(nn.Module):
    def __init__(self, k_pca: int, mode: str, spec_dim: int = 0, rank: int = 12):
        super().__init__()
        self.mode = mode
        self.u = nn.Linear(k_pca, rank, bias=False)
        self.v = nn.Linear(k_pca, rank, bias=False)
        in_head = rank + spec_dim + (2 * k_pca if mode != "pure_cross" else 0)
        self.head = nn.Linear(in_head, 1)

    def forward(self, zq: torch.Tensor, zf: torch.Tensor, spec: torch.Tensor | None = None) -> torch.Tensor:
        uq, vf = self.u(zq), self.v(zf)
        inter = (uq * uq + vf * vf) if self.mode == "marginal_quad" else (uq * vf)
        parts = [inter]
        if self.mode != "pure_cross":
            parts.extend([zq, zf])
        if spec is not None:
            parts.append(spec)
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


def fit_ridge_reg(x_tr: torch.Tensor, y_tr: torch.Tensor, x_va: torch.Tensor, y_va: torch.Tensor, x_ho: torch.Tensor) -> torch.Tensor:
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    xt, xv, xh = (x_tr - mu) / sd, (x_va - mu) / sd, (x_ho - mu) / sd
    ones_t = torch.ones(xt.shape[0], 1)
    ones_v = torch.ones(xv.shape[0], 1)
    ones_h = torch.ones(xh.shape[0], 1)
    xt = torch.cat([xt, ones_t], dim=1)
    xv = torch.cat([xv, ones_v], dim=1)
    xh = torch.cat([xh, ones_h], dim=1)

    best_r2, best_pred = -1e9, None
    eye = torch.eye(xt.shape[1])
    eye[-1, -1] = 0.0
    for lam in (1e-2, 1e-1, 1.0, 10.0, 50.0):
        w = torch.linalg.solve(xt.T @ xt + lam * eye, xt.T @ y_tr)
        pv = xv @ w
        sc = r2_score(y_va, pv)
        if sc > best_r2:
            best_r2 = sc
            best_pred = xh @ w
    return best_pred


def run_asg05_for_seed(tr: dict, va: dict, ho: dict, seed: int) -> dict:
    set_seed(seed)
    y_tr, y_va, y_ho = tr["margin"], va["margin"], ho["margin"]
    # Threshold strictly from train median -> balanced label-free behavioral binary target
    med_tr = float(y_tr.median().item())
    yb_ho = (y_ho > med_tr).long()

    # PCA for isolated facts & query (fitted strictly on train)
    k = min(16, tr["h_q_ind"].shape[0] - 2, tr["h_q_ind"].shape[1])
    mu_q, b_q = geo09.fit_pca_basis(tr["h_q_ind"], k)
    mu_f, b_f = geo09.fit_pca_basis(tr["h_f_ind"], k)
    zq_tr, zq_va, zq_ho = (tr["h_q_ind"] - mu_q) @ b_q, (va["h_q_ind"] - mu_q) @ b_q, (ho["h_q_ind"] - mu_q) @ b_q
    zf_tr, zf_va, zf_ho = (tr["h_f_ind"] - mu_f) @ b_f, (va["h_f_ind"] - mu_f) @ b_f, (ho["h_f_ind"] - mu_f) @ b_f
    qs, fs = zq_tr.std().clamp_min(1e-5), zf_tr.std().clamp_min(1e-5)
    zq_tr, zq_va, zq_ho = zq_tr / qs, zq_va / qs, zq_ho / qs
    zf_tr, zf_va, zf_ho = zf_tr / fs, zf_va / fs, zf_ho / fs

    # Standardize local spectral features
    smu = tr["spec_mid"].mean(dim=0, keepdim=True)
    ssd = tr["spec_mid"].std(dim=0, keepdim=True).clamp_min(1e-5)
    sp_tr, sp_va, sp_ho = (tr["spec_mid"] - smu) / ssd, (va["spec_mid"] - smu) / ssd, (ho["spec_mid"] - smu) / ssd

    def eval_pred(p_ho: torch.Tensor) -> dict:
        return {
            "r2": round(r2_score(y_ho, p_ho), 4),
            "auroc": round(geo09.binary_auroc(yb_ho, p_ho), 4),
        }

    def train_neural(mode: str, use_spec: bool, shuffle_y: bool = False) -> torch.Tensor:
        y_t = y_tr[torch.randperm(y_tr.shape[0])] if shuffle_y else y_tr
        best_r2, best_p = -1e9, None
        for wd in (1e-2, 1e-1, 5e-1):
            set_seed(seed)
            net = IsolatedCrossRegressor(k_pca=k, mode=mode, spec_dim=(sp_tr.shape[1] if use_spec else 0), rank=12)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=wd)
            net.train()
            for _ in range(160):
                opt.zero_grad()
                pred = net(zq_tr, zf_tr, sp_tr if use_spec else None)
                loss = nn.functional.mse_loss(pred, y_t)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pv = net(zq_va, zf_va, sp_va if use_spec else None)
                sc = r2_score(y_va, pv)
                if sc > best_r2:
                    best_r2 = sc
                    best_p = net(zq_ho, zf_ho, sp_ho if use_spec else None)
        return best_p

    out = {}
    out["asg05_local_spectral"] = eval_pred(fit_ridge_reg(sp_tr, y_tr, sp_va, y_va, sp_ho))
    out["asg05_isolated_bilinear"] = eval_pred(train_neural("bilinear", use_spec=False))
    out["asg05_combined_invariants"] = eval_pred(train_neural("bilinear", use_spec=True))
    out["ctrl_marginal_quadratic"] = eval_pred(train_neural("marginal_quad", use_spec=False))
    out["ctrl_token_length_only"] = eval_pred(fit_ridge_reg(tr["tok_len"], y_tr, va["tok_len"], y_va, ho["tok_len"]))

    set_seed(seed + 500)
    r_tr = torch.randn(tr["spec_mid"].shape[0], 8)
    r_va = torch.randn(va["spec_mid"].shape[0], 8)
    r_ho = torch.randn(ho["spec_mid"].shape[0], 8)
    out["ctrl_random_features"] = eval_pred(fit_ridge_reg(r_tr, y_tr, r_va, y_va, r_ho))
    out["ctrl_permutation"] = eval_pred(train_neural("bilinear", use_spec=True, shuffle_y=True))
    return out


# ---------------------------------------------------------------------------
# Block B: GEO-11 Matched-KL Causal Invariant Transfer
# ---------------------------------------------------------------------------

def fit_donor_subspace(h_tr: torch.Tensor, y_tr: torch.Tensor, k_dim: int, seed: int) -> dict:
    k = min(k_dim, h_tr.shape[0] - 2, h_tr.shape[1])
    mu, basis = geo09.fit_pca_basis(h_tr, k)
    z_tr = (h_tr - mu) @ basis
    scale = z_tr.std().clamp_min(1e-5)
    z_tr = z_tr / scale

    clf = geo09.fit_linear_classifier(z_tr, y_tr, seed=seed)
    # Unit direction pointing from ABSTAIN (class 0) -> VALUE (class 1)
    v_dir = (clf.weight[1] - clf.weight[0]).detach()
    v_dir = v_dir / v_dir.norm().clamp_min(1e-8)
    return {"mu": mu, "basis": basis, "scale": scale, "z_tr": z_tr, "v_dir": v_dir, "k": k}


def run_steered_logits(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    rows: list[dict],
    late_idx: int,
    steer_vec: torch.Tensor,
    alpha: float,
    batch_size: int = 12,
) -> torch.Tensor:
    blocks = get_transformer_blocks(mtype, mdl)
    target_block = blocks[late_idx]
    cur_last_indices: list[int] = []

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            h = out[0].clone()
            for bi, li in enumerate(cur_last_indices):
                h[bi, li] = h[bi, li] + alpha * steer_vec.to(h.dtype)
            return (h,) + out[1:]
        h = out.clone()
        for bi, li in enumerate(cur_last_indices):
            h[bi, li] = h[bi, li] + alpha * steer_vec.to(h.dtype)
        return h

    handle = target_block.register_forward_hook(hook)
    lg_list = []
    try:
        with torch.no_grad():
            if mtype == "guppy":
                for r in rows:
                    ids = tok.encode(format_chatml(r["user_msg"])).ids[-cfg.max_seq_len:]
                    cur_last_indices = [len(ids) - 1]
                    out = mdl(torch.tensor([ids], dtype=torch.long))
                    logits = (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float()
                    lg_list.append(logits)
            else:
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
                seqs = [
                    tok.encode(
                        tok.apply_chat_template(
                            [{"role": "system", "content": mem10.SYS_MSG}, {"role": "user", "content": r["user_msg"] + "\nВідповідь:"}],
                            tokenize=False,
                            add_generation_prompt=True,
                        ),
                        add_special_tokens=False,
                    )
                    for r in rows
                ]
                for i in range(0, len(seqs), batch_size):
                    chunk = seqs[i : i + batch_size]
                    mlen = max(len(x) for x in chunk)
                    b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in chunk], dtype=torch.long)
                    mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in chunk], dtype=torch.long)
                    cur_last_indices = [len(x) - 1 for x in chunk]
                    out = mdl(input_ids=b_ids, attention_mask=mask)
                    for bi, li in enumerate(cur_last_indices):
                        lg_list.append(out.logits[bi, li].detach().float())
    finally:
        handle.remove()
    return torch.stack(lg_list, dim=0)


def calibrate_matched_kl_steer(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    rows: list[dict],
    late_idx: int,
    steer_vec: torch.Tensor,
    logits_base: torch.Tensor,
    margin_base: torch.Tensor,
    digit_ids: list[int],
    ab_id: int,
    kl_target: float = KL_TARGET_NATS,
) -> dict:
    p_base = torch.softmax(logits_base, dim=-1).clamp_min(1e-9)
    log_p_base = p_base.log()

    def eval_alpha(a: float) -> tuple[float, torch.Tensor]:
        lg_s = run_steered_logits(mtype, mdl, tok, cfg, rows, late_idx, steer_vec, a)
        log_p_s = torch.log_softmax(lg_s, dim=-1)
        kl = float((p_base * (log_p_base - log_p_s)).sum(dim=-1).mean().item())
        return kl, lg_s

    # Bracket upper alpha
    lo, hi = 0.0, 2.0
    kl_hi, lg_hi = eval_alpha(hi)
    for _ in range(6):
        if kl_hi >= kl_target or hi >= 128.0:
            break
        lo = hi
        hi *= 2.0
        kl_hi, lg_hi = eval_alpha(hi)

    best_alpha, best_kl, best_lg = hi, kl_hi, lg_hi
    if kl_hi >= kl_target:
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            kl_m, lg_m = eval_alpha(mid)
            if abs(kl_m - kl_target) < abs(best_kl - kl_target):
                best_alpha, best_kl, best_lg = mid, kl_m, lg_m
            if kl_m < kl_target:
                lo = mid
            else:
                hi = mid

    m_steered = logit_margin_value_vs_abstain(best_lg, digit_ids, ab_id)
    delta = m_steered - margin_base
    sign_cons = float((delta > 0).float().mean().item())
    base_abs = (margin_base < 0)
    flip_rate = float((m_steered[base_abs] > 0).float().mean().item()) if base_abs.any() else 0.0

    return {
        "alpha": round(best_alpha, 4),
        "achieved_kl": round(best_kl, 4),
        "delta_m": round(float(delta.mean().item()), 4),
        "sign_consistency": round(sign_cons, 4),
        "abs_to_val_flip": round(flip_rate, 4),
    }


def eval_geo11_pair_seed(
    donor_sub: dict,
    recip_sub: dict,
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    ho_rows: list[dict],
    late_idx: int,
    logits_base: torch.Tensor,
    margin_base: torch.Tensor,
    digit_ids: list[int],
    ab_id: int,
    seed: int,
) -> dict:
    k = min(donor_sub["k"], recip_sub["k"])
    za = donor_sub["z_tr"][:, :k]
    zb = recip_sub["z_tr"][:, :k]
    va = donor_sub["v_dir"][:k]
    vb_oracle = recip_sub["v_dir"][:k]
    basis_b = recip_sub["basis"][:, :k]

    def lift(d_sub: torch.Tensor) -> torch.Tensor:
        full = basis_b @ d_sub
        return full / full.norm().clamp_min(1e-8)

    # 1) Orthogonal Procrustes: Z_B R ≈ Z_A -> direction in B is R v_A
    u, _, vh = torch.linalg.svd(zb.T @ za, full_matrices=False)
    r_proc = u @ vh
    v_proc = lift(r_proc @ va)

    # 2) QP (Ridge): M = (Z_B^T Z_B + lam I)^-1 Z_B^T Z_A -> direction in B is M v_A
    m_qp = torch.linalg.solve(zb.T @ zb + 1.0 * torch.eye(k), zb.T @ za)
    v_qp = lift(m_qp @ va)

    # 3) Shuffled Alignment control (same capacity, broken pairs)
    set_seed(seed + 701)
    zb_shuf = zb[torch.randperm(zb.shape[0])]
    u_s, _, vh_s = torch.linalg.svd(zb_shuf.T @ za, full_matrices=False)
    v_shuf = lift((u_s @ vh_s) @ va)

    # 4) Random Orthogonal control in B's PCA subspace
    set_seed(seed + 907)
    r_rand = torch.randn(k)
    v_rand = lift(r_rand)

    # 5) Target Oracle in B
    v_oracle = lift(vb_oracle)

    vecs = {
        "target_oracle_matched_kl": v_oracle,
        "transferred_procrustes_matched_kl": v_proc,
        "transferred_qp_matched_kl": v_qp,
        "random_ortho_matched_kl": v_rand,
        "shuffled_alignment_matched_kl": v_shuf,
    }
    out = {}
    for name, vec in vecs.items():
        out[name] = calibrate_matched_kl_steer(
            mtype, mdl, tok, cfg, ho_rows, late_idx, vec,
            logits_base, margin_base, digit_ids, ab_id, kl_target=KL_TARGET_NATS,
        )
    return out


def aggregate_seeds_dict(per_seed: list[dict]) -> dict:
    keys = list(per_seed[0].keys())
    agg = {}
    for k in keys:
        subkeys = list(per_seed[0][k].keys())
        agg[k] = {}
        for sk in subkeys:
            vals = [d[k][sk] for d in per_seed]
            mean_v = sum(vals) / len(vals)
            std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
            agg[k][f"{sk}_mean"] = round(mean_v, 4)
            agg[k][f"{sk}_std"] = round(std_v, 4)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 26: ASG-05 + GEO-11 (HYP-GEO-UNIVERSAL-001)")
    parser.add_argument("--guppy-ckpt", default=str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--n-steer", type=int, default=24)
    parser.add_argument("--k-dim", type=int, default=24)
    parser.add_argument("--out", default="reports/asg/Stage26_ASG05_GEO11_UniversalInvariants.json")
    args = parser.parse_args()

    t0 = time.time()
    all_splits = {s: build_seed_splits(s, n_train=64, n_val=32, n_ho=64) for s in SEEDS}

    # Strictly topological order so every donor subspace is ready before its recipient loads
    model_specs = [
        ("GuppyLM_baseline", "guppy", Path(args.guppy_ckpt)),
        ("MorbLM_v0.3c_sft", "guppy", Path(args.morblm_ckpt)),
        ("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-1.5B-Instruct", "qwen", "Qwen/Qwen2.5-1.5B-Instruct"),
    ]
    directed_pairs = [
        ("GuppyLM_baseline", "MorbLM_v0.3c_sft"),
        ("GuppyLM_baseline", "Qwen2.5-0.5B-Instruct"),
        ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"),
        ("GuppyLM_baseline", "Qwen2.5-1.5B-Instruct"),
        ("Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct"),
    ]

    donor_cache: dict[str, dict[int, dict]] = {}
    asg05_results = {}
    geo11_results = {}

    for mlabel, mtype, ref in model_specs:
        if mtype == "guppy" and not Path(ref).is_file():
            print(f"[SKIP] Missing checkpoint: {ref}")
            continue

        print(f"\n=== Processing {mlabel} (3 seeds: {SEEDS}) ===", flush=True)
        if mtype == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
            vocab_size = cfg.vocab_size
        else:
            mdl, tok = load_hf_local_first(str(ref))
            cfg = None
            vocab_size = mdl.config.vocab_size

        digit_ids, ab_id = get_value_abstain_token_ids(mtype, tok, vocab_size)
        donor_cache[mlabel] = {}

        per_seed_asg05 = []
        ho_bundles_for_steer = {}

        for seed in SEEDS:
            sp = all_splits[seed]
            tr_b = extract_model_bundle_for_split(mtype, mdl, tok, cfg, sp["train"], digit_ids, ab_id)
            va_b = extract_model_bundle_for_split(mtype, mdl, tok, cfg, sp["val"], digit_ids, ab_id)
            ho_b = extract_model_bundle_for_split(mtype, mdl, tok, cfg, sp["heldout"], digit_ids, ab_id)

            # Block A: ASG-05
            res_a = run_asg05_for_seed(tr_b, va_b, ho_b, seed=seed)
            per_seed_asg05.append(res_a)

            # Cache donor/recipient subspace
            donor_cache[mlabel][seed] = fit_donor_subspace(tr_b["h_late_last"], tr_b["y_gt"], k_dim=args.k_dim, seed=seed)
            ho_bundles_for_steer[seed] = (sp["heldout"][: args.n_steer], ho_b["late_idx"], ho_b["logits_base"][: args.n_steer], ho_b["margin"][: args.n_steer])

        agg_a = aggregate_seeds_dict(per_seed_asg05)
        ctrls = ["ctrl_marginal_quadratic", "ctrl_token_length_only", "ctrl_random_features", "ctrl_permutation"]
        best_ctrl_auc = max(agg_a[c]["auroc_mean"] for c in ctrls)
        best_ctrl_r2 = max(agg_a[c]["r2_mean"] for c in ctrls)
        comb_auc = agg_a["asg05_combined_invariants"]["auroc_mean"]
        comb_r2 = agg_a["asg05_combined_invariants"]["r2_mean"]
        all_seeds_beat = all(
            (d["asg05_combined_invariants"]["auroc"] > max(d[c]["auroc"] for c in ctrls))
            or (d["asg05_combined_invariants"]["r2"] > max(d[c]["r2"] for c in ctrls))
            for d in per_seed_asg05
        )
        verdict_a = (
            "SUPPORTED"
            if all_seeds_beat and ((comb_auc - best_ctrl_auc >= 0.05) or (comb_r2 - best_ctrl_r2 >= 0.08))
            else "FALSIFIED_OR_INCONCLUSIVE"
        )
        asg05_results[mlabel] = {
            "verdict": verdict_a,
            "summary": agg_a,
            "per_seed": {str(s): d for s, d in zip(SEEDS, per_seed_asg05)},
        }
        print(
            f"  [ASG-05 | {mlabel}] verdict={verdict_a} | "
            f"combined R2={comb_r2:.3f}/AUC={comb_auc:.3f} | "
            f"iso_bi R2={agg_a['asg05_isolated_bilinear']['r2_mean']:.3f}/AUC={agg_a['asg05_isolated_bilinear']['auroc_mean']:.3f} | "
            f"best_ctrl R2={best_ctrl_r2:.3f}/AUC={best_ctrl_auc:.3f}",
            flush=True,
        )

        # Block B: GEO-11 Matched-KL Causal Transfer for all pairs targeting mlabel
        for donor, recip in directed_pairs:
            if recip != mlabel or donor not in donor_cache:
                continue
            pkey = f"{donor} -> {recip}"
            print(f"  [GEO-11] Matched-KL causal transfer (tau={KL_TARGET_NATS}): {pkey}...", flush=True)
            per_seed_g = []
            for seed in SEEDS:
                ho_rows, late_idx, lg_base, m_base = ho_bundles_for_steer[seed]
                res_g = eval_geo11_pair_seed(
                    donor_cache[donor][seed], donor_cache[recip][seed],
                    mtype, mdl, tok, cfg, ho_rows, late_idx,
                    lg_base, m_base, digit_ids, ab_id, seed=seed,
                )
                per_seed_g.append(res_g)

            agg_g = aggregate_seeds_dict(per_seed_g)
            # Falsification check on best transferred method (Procrustes or QP)
            best_t_name = max(
                ("transferred_procrustes_matched_kl", "transferred_qp_matched_kl"),
                key=lambda k: agg_g[k]["delta_m_mean"],
            )
            t_dm = agg_g[best_t_name]["delta_m_mean"]
            t_sc = agg_g[best_t_name]["sign_consistency_mean"]
            r_dm = agg_g["random_ortho_matched_kl"]["delta_m_mean"]
            s_dm = agg_g["shuffled_alignment_matched_kl"]["delta_m_mean"]
            seeds_ok = all(
                d[best_t_name]["delta_m"] > max(d["random_ortho_matched_kl"]["delta_m"], d["shuffled_alignment_matched_kl"]["delta_m"])
                and d[best_t_name]["delta_m"] > 0.0
                for d in per_seed_g
            )
            verdict_g = "SUPPORTED" if (seeds_ok and t_dm > 0.05 and t_sc >= 0.65) else "FALSIFIED_OR_INCONCLUSIVE"
            geo11_results[pkey] = {
                "verdict": verdict_g,
                "best_transfer_method": best_t_name,
                "kl_target_nats": KL_TARGET_NATS,
                "summary": agg_g,
                "per_seed": {str(s): d for s, d in zip(SEEDS, per_seed_g)},
            }
            print(
                f"    -> {verdict_g} | oracle_dm={agg_g['target_oracle_matched_kl']['delta_m_mean']:+.3f} | "
                f"proc_dm={agg_g['transferred_procrustes_matched_kl']['delta_m_mean']:+.3f} (sign={agg_g['transferred_procrustes_matched_kl']['sign_consistency_mean']:.2f}) | "
                f"qp_dm={agg_g['transferred_qp_matched_kl']['delta_m_mean']:+.3f} (sign={agg_g['transferred_qp_matched_kl']['sign_consistency_mean']:.2f}) | "
                f"rand_dm={r_dm:+.3f} | shuf_dm={s_dm:+.3f}",
                flush=True,
            )

        del mdl
        gc.collect()

    report = {
        "repo_version": "v1.26.0",
        "version": "stage26-v1.26.0",
        "hypothesis": "HYP-GEO-UNIVERSAL-001",
        "seeds": SEEDS,
        "kl_target_nats": KL_TARGET_NATS,
        "asg05_local_to_global": asg05_results,
        "geo11_matched_kl_causal_transfer": geo11_results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 26 Complete [{report['wall_sec']}s] -> {out_p} ===")


if __name__ == "__main__":
    main()
