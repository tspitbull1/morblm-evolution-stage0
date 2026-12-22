#!/usr/bin/env python3
"""
Stage 28C — PSR-01 (Platonic Self-Refinement / HYP-GEO-MEM-001):
  - PSR-A (Intra-Model): Fits H(0-shot) -> H(3-shot) Procrustes operator vs mean_shift_baseline
    and random_ortho_matched_norm across 3 generalization tiers:
      1) new_facts_familiar_relations
      2) familiar_entities_new_relations
      3) unseen_entity_and_relation_pairs
    Strictly separates tokenizer-aware logit margin from normalized text exact_match.
  - PSR-B (Cross-Model): Fits coordinate alignment Q on a separate calibration split before
    transporting R_PSR via Q^T R_PSR Q, compared against (1) unaligned_direct and
    (2) aligned_without_psr baselines.
All model weights remain frozen (GuppyLM_baseline immutable, MorbLM_v0.3c_sft frozen).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import run_geo09_cross_model_invariance as geo09
import run_stage26_asg05_geo11 as s26
import stage28_protocol as p28

FAMILIAR_ENTS = ["OrbitalGW", "HeliosDB", "KestrelMQ", "VortexKV", "PrismAPI", "BastionFS"]
UNSEEN_ENTS = ["ZephyrRT", "CinderIO", "AegisDNS", "BorealRPC", "LumenLog", "CobaltDB"]
CAL_ENTS = ["QuasarLB", "StratosUI", "PulseEdge", "SolarisFS"]

FAMILIAR_RELS = ["cache_mb", "retry_cap", "flush_ms", "shard_cnt"]
UNSEEN_RELS = ["lease_sec", "ack_wait", "burst_lim", "drift_tol"]
CAL_RELS = ["queue_max", "slot_size", "grace_sec"]

NUM_POOL = ["14", "19", "27", "35", "42", "53", "64", "71", "83", "92", "115", "148", "210", "320"]


def build_psr_item(ent: str, rel1: str, rel2: str, v1: str, v2: str) -> dict:
    q_txt = f"Факти: {ent}.{rel1} = {v1}; {ent}.{rel2} = {v2}.\nПитання: Яке значення {ent}.{rel1}?\nВідповідь:"
    return {"prompt_0shot": q_txt, "gold": v1, "distractor": v2, "entity": ent, "relation": rel1}


def build_3shot_prefix(demos: list[dict]) -> str:
    blocks = [f"{d['prompt_0shot']} {d['gold']}" for d in demos]
    return "\n\n".join(blocks) + "\n\n"


def build_psr_datasets(seed: int = 2803) -> dict:
    rng = random.Random(seed)

    def sample_items(ents: list[str], rels: list[str], n: int) -> list[dict]:
        rows = []
        for _ in range(n):
            e = rng.choice(ents)
            r1, r2 = rng.sample(rels, 2)
            v1, v2 = rng.sample(NUM_POOL, 2)
            rows.append(build_psr_item(e, r1, r2, v1, v2))
        return rows

    demos = [
        build_psr_item("DemoNodeA", "demo_k1", "demo_k2", "11", "89"),
        build_psr_item("DemoNodeB", "demo_k3", "demo_k4", "37", "62"),
        build_psr_item("DemoNodeC", "demo_k5", "demo_k6", "74", "25"),
    ]
    prefix_3shot = build_3shot_prefix(demos)

    def attach_3shot(rows: list[dict]) -> list[dict]:
        for r in rows:
            r["prompt_3shot"] = prefix_3shot + r["prompt_0shot"]
        return rows

    return {
        "train": attach_3shot(sample_items(FAMILIAR_ENTS, FAMILIAR_RELS, 48)),
        "calibration": attach_3shot(sample_items(CAL_ENTS, CAL_RELS, 40)),
        "tiers": {
            "new_facts_familiar_relations": attach_3shot(sample_items(UNSEEN_ENTS, FAMILIAR_RELS, 24)),
            "familiar_entities_new_relations": attach_3shot(sample_items(FAMILIAR_ENTS, UNSEEN_RELS, 24)),
            "unseen_entity_and_relation_pairs": attach_3shot(sample_items(UNSEEN_ENTS, UNSEEN_RELS, 24)),
        },
    }


def first_token_id(mtype: str, tok, text: str) -> int:
    if mtype == "guppy":
        ids = tok.encode(text).ids
    else:
        ids = tok.encode(text, add_special_tokens=False)
    return int(ids[0]) if ids else 0


def normalize_num_answer(raw: str) -> str:
    line = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", line)
    return m.group(1) if m else line.rstrip(".").strip()


def extract_last_state_at_layer(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    prompts: list[str],
    layer_idx: int,
    batch_size: int = 16,
) -> torch.Tensor:
    blocks = s26.get_transformer_blocks(mtype, mdl)
    if mtype == "guppy":
        cap = {}
        h = blocks[layer_idx].register_forward_hook(
            lambda _m, _i, o: cap.__setitem__("x", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())
        )
        vecs = []
        try:
            with torch.no_grad():
                for p in prompts:
                    ids = tok.encode(format_chatml(p)).ids[-cfg.max_seq_len:]
                    _ = mdl(torch.tensor([ids], dtype=torch.long))
                    vecs.append(cap["x"])
        finally:
            h.remove()
        return torch.stack(vecs, dim=0)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    seqs = [
        tok.encode(
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for p in prompts
    ]
    vecs = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i : i + batch_size]
            mlen = max(len(x) for x in chunk)
            b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            out = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True)
            hs = out.hidden_states[layer_idx + 1]
            for bi, seq in enumerate(chunk):
                vecs.append(hs[bi, len(seq) - 1].detach().float())
    return torch.stack(vecs, dim=0)


def eval_psr_operator_on_items(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    items: list[dict],
    prompt_key: str,
    layer_idx: int,
    transform_fn=None,
) -> dict:
    """
    Applies optional hidden-state transform_fn(h_last) at layer_idx ONLY on the prefill decision
    token, returning BOTH tokenizer-aware logit margin and normalized text exact_match.
    """
    blocks = s26.get_transformer_blocks(mtype, mdl)
    margins = []
    exact_hits = 0

    for item in items:
        prompt = item[prompt_key]
        gold_tid = first_token_id(mtype, tok, item["gold"])
        dist_tid = first_token_id(mtype, tok, item["distractor"])
        applied = [False]

        def hook(_m, _i, o):
            if transform_fn is None or applied[0]:
                return o
            applied[0] = True
            if isinstance(o, tuple):
                h = o[0].clone()
                h[:, -1, :] = transform_fn(h[:, -1, :].float()).to(h.dtype)
                return (h,) + o[1:]
            h = o.clone()
            h[:, -1, :] = transform_fn(h[:, -1, :].float()).to(h.dtype)
            return h

        handle = blocks[layer_idx].register_forward_hook(hook) if transform_fn is not None else None
        try:
            with torch.no_grad():
                if mtype == "guppy":
                    eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
                    ids = tok.encode(format_chatml(prompt)).ids[-max(1, cfg.max_seq_len - 8):]
                    x = torch.tensor([ids], dtype=torch.long)
                    out = mdl(x)
                    lg0 = (out[0] if isinstance(out, tuple) else out)[0, -1].float()
                    lp = torch.log_softmax(lg0, dim=-1)
                    margins.append(float((lp[gold_tid] - lp[dist_tid]).item()))
                    gen = [int(lg0.argmax().item())]
                    if gen[0] == eos_id:
                        gen = []
                    else:
                        xc = torch.cat([x, torch.tensor([[gen[0]]], dtype=torch.long)], dim=1)
                        for _ in range(5):
                            if xc.shape[1] >= cfg.max_seq_len:
                                break
                            o = mdl(xc)
                            nxt = int((o[0] if isinstance(o, tuple) else o)[0, -1].argmax().item())
                            if nxt == eos_id:
                                break
                            gen.append(nxt)
                            xc = torch.cat([xc, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                    pred_txt = normalize_num_answer(tok.decode(gen))
                else:
                    if tok.pad_token_id is None:
                        tok.pad_token_id = tok.eos_token_id
                    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
                    enc = tok(chat, return_tensors="pt")
                    out = mdl(**enc)
                    lg0 = out.logits[0, -1].float()
                    lp = torch.log_softmax(lg0, dim=-1)
                    margins.append(float((lp[gold_tid] - lp[dist_tid]).item()))
                    # Reset prefill flag for generation
                    applied[0] = False
                    g_out = mdl.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
                    pred_txt = normalize_num_answer(tok.decode(g_out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        finally:
            if handle is not None:
                handle.remove()

        if pred_txt == item["gold"]:
            exact_hits += 1

    n = max(1, len(items))
    return {
        "n": len(items),
        "tokenizer_aware_logit_margin": round(sum(margins) / n, 4),
        "normalized_exact_match": round(exact_hits / n, 4),
    }


def fit_psr_operators(h0_tr: torch.Tensor, h3_tr: torch.Tensor, k_dim: int = 24, seed: int = 42) -> dict:
    k = min(k_dim, h0_tr.shape[0] - 2, h0_tr.shape[1])
    mu0 = h0_tr.mean(dim=0, keepdim=True)
    mu3 = h3_tr.mean(dim=0, keepdim=True)
    delta_mu = (mu3 - mu0).squeeze(0)

    # Joint PCA subspace fitted on train H0 and H3
    h_joint = torch.cat([h0_tr - mu0, h3_tr - mu3], dim=0)
    _, _, vh = torch.linalg.svd(h_joint, full_matrices=False)
    basis = vh[:k].T  # (D, k)

    z0 = (h0_tr - mu0) @ basis
    z3 = (h3_tr - mu3) @ basis
    u, _, vt = torch.linalg.svd(z0.T @ z3, full_matrices=False)
    r_psr = u @ vt  # Orthogonal Procrustes in k-dim subspace: z0 @ r_psr ~ z3

    torch.manual_seed(seed + 77)
    r_rand, _ = torch.linalg.qr(torch.randn(k, k))

    def make_mean_shift():
        return lambda h: h + delta_mu.unsqueeze(0)

    def make_procrustes(rot: torch.Tensor, shift_vec: torch.Tensor):
        def fn(h: torch.Tensor) -> torch.Tensor:
            z = (h - mu0) @ basis
            z_rot = z @ rot
            return h + shift_vec.unsqueeze(0) + (z_rot - z) @ basis.T
        return fn

    return {
        "k": k,
        "mu0": mu0,
        "mu3": mu3,
        "delta_mu": delta_mu,
        "basis": basis,
        "r_psr": r_psr,
        "fn_mean_shift": make_mean_shift(),
        "fn_procrustes": make_procrustes(r_psr, delta_mu),
        "fn_random_ortho": make_procrustes(r_rand, delta_mu),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 28C (PSR-01): Intra-Model PSR-A & Cross-Model PSR-B")
    parser.add_argument("--guppy-ckpt", default=str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--out", default="reports/geo/Stage28C_PSR01_SelfRefinement.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = json.loads(p28.PREREG_PATH.read_text(encoding="utf-8"))
    assert p28.sha256_file(Path("scripts/stage28_protocol.py")) == prereg["protocol_module_sha256"]

    ds = build_psr_datasets(seed=2803)
    specs = [
        ("GuppyLM_baseline", "guppy", Path(args.guppy_ckpt)),
        ("MorbLM_v0.3c_sft", "guppy", Path(args.morblm_ckpt)),
        ("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
    ]

    psr_a_results = {}
    cached_ops = {}
    cached_cal = {}

    # ---------------- PSR-A: Intra-Model Recovery across 3 Generalization Tiers ----------------
    for lbl, mt, ref in specs:
        print(f"\n=== [PSR-A] Intra-Model Platonic Self-Refinement: {lbl} ===", flush=True)
        if mt == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
        else:
            mdl, tok = s26.load_hf_local_first(str(ref))
            cfg = None

        blocks = s26.get_transformer_blocks(mt, mdl)
        lidx = max(0, round(0.75 * (len(blocks) - 1)))

        h0_tr = extract_last_state_at_layer(mt, mdl, tok, cfg, [x["prompt_0shot"] for x in ds["train"]], lidx)
        h3_tr = extract_last_state_at_layer(mt, mdl, tok, cfg, [x["prompt_3shot"] for x in ds["train"]], lidx)
        h0_cal = extract_last_state_at_layer(mt, mdl, tok, cfg, [x["prompt_0shot"] for x in ds["calibration"]], lidx)

        ops = fit_psr_operators(h0_tr, h3_tr, k_dim=24, seed=42)
        cached_ops[lbl] = ops
        cached_cal[lbl] = h0_cal

        tier_out = {}
        for tname, titems in ds["tiers"].items():
            m_0 = eval_psr_operator_on_items(mt, mdl, tok, cfg, titems, "prompt_0shot", lidx, None)
            m_ms = eval_psr_operator_on_items(mt, mdl, tok, cfg, titems, "prompt_0shot", lidx, ops["fn_mean_shift"])
            m_pr = eval_psr_operator_on_items(mt, mdl, tok, cfg, titems, "prompt_0shot", lidx, ops["fn_procrustes"])
            m_rn = eval_psr_operator_on_items(mt, mdl, tok, cfg, titems, "prompt_0shot", lidx, ops["fn_random_ortho"])
            m_3 = eval_psr_operator_on_items(mt, mdl, tok, cfg, titems, "prompt_3shot", lidx, None)
            tier_out[tname] = {
                "zero_shot": m_0,
                "mean_shift_baseline": m_ms,
                "procrustes_psr": m_pr,
                "random_ortho_matched_norm": m_rn,
                "three_shot_ceiling": m_3,
            }
            print(
                f"  [{lbl} | {tname:32s}] EM: 0s={m_0['normalized_exact_match']:.2f} | "
                f"ms={m_ms['normalized_exact_match']:.2f} | psr={m_pr['normalized_exact_match']:.2f} | "
                f"rand={m_rn['normalized_exact_match']:.2f} | 3s={m_3['normalized_exact_match']:.2f} || "
                f"Margin: 0s={m_0['tokenizer_aware_logit_margin']:+.2f} -> psr={m_pr['tokenizer_aware_logit_margin']:+.2f}",
                flush=True,
            )

        # Aggregate across all 3 tiers for verdict
        avg_em = lambda key: sum(tier_out[t][key]["normalized_exact_match"] for t in tier_out) / len(tier_out)
        avg_mg = lambda key: sum(tier_out[t][key]["tokenizer_aware_logit_margin"] for t in tier_out) / len(tier_out)

        em_0, em_ms, em_pr, em_rn = avg_em("zero_shot"), avg_em("mean_shift_baseline"), avg_em("procrustes_psr"), avg_em("random_ortho_matched_norm")
        mg_0, mg_ms, mg_pr, mg_rn = avg_mg("zero_shot"), avg_mg("mean_shift_baseline"), avg_mg("procrustes_psr"), avg_mg("random_ortho_matched_norm")

        beats_em = (em_pr > max(em_0, em_ms, em_rn) + 0.03)
        beats_mg = (mg_pr > max(mg_0, mg_ms, mg_rn) + 0.15)
        if beats_em:
            verdict = "SUPPORTED"
            logit_only = False
        elif beats_mg:
            verdict = "INCONCLUSIVE"
            logit_only = True
        else:
            verdict = "FALSIFIED"
            logit_only = False

        psr_a_results[lbl] = {
            "verdict": verdict,
            "logit_only_gain": logit_only,
            "layer_idx": lidx,
            "mean_across_tiers": {
                "zero_shot": {"em": round(em_0, 4), "margin": round(mg_0, 4)},
                "mean_shift_baseline": {"em": round(em_ms, 4), "margin": round(mg_ms, 4)},
                "procrustes_psr": {"em": round(em_pr, 4), "margin": round(mg_pr, 4)},
                "random_ortho_matched_norm": {"em": round(em_rn, 4), "margin": round(mg_rn, 4)},
                "three_shot_ceiling": {"em": round(avg_em("three_shot_ceiling"), 4), "margin": round(avg_mg("three_shot_ceiling"), 4)},
            },
            "tiers": tier_out,
        }
        del mdl
        gc.collect()

    # ---------------- PSR-B: Cross-Model Transfer via Separate Calibration Alignment ----------------
    spec_map = {lbl: (mt, ref) for lbl, mt, ref in specs}
    cross_pairs = [
        ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-0.5B-Instruct", "MorbLM_v0.3c_sft"),
    ]
    eval_items_b = ds["tiers"]["unseen_entity_and_relation_pairs"]
    psr_b_results = {}

    for donor, recip in cross_pairs:
        pkey = f"{donor} -> {recip}"
        print(f"\n=== [PSR-B] Cross-Model Transfer (Calibration-Aligned): {pkey} ===", flush=True)
        mt, ref = spec_map[recip]
        if mt == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
        else:
            mdl, tok = s26.load_hf_local_first(str(ref))
            cfg = None

        blocks = s26.get_transformer_blocks(mt, mdl)
        lidx = max(0, round(0.75 * (len(blocks) - 1)))

        op_a, op_b = cached_ops[donor], cached_ops[recip]
        k = min(op_a["k"], op_b["k"])
        ba, bb = op_a["basis"][:, :k], op_b["basis"][:, :k]

        # Separate calibration-split coordinate alignment Q: Z_cal_B @ Q ~ Z_cal_A
        za_cal = (cached_cal[donor] - cached_cal[donor].mean(dim=0, keepdim=True)) @ ba
        zb_cal = (cached_cal[recip] - cached_cal[recip].mean(dim=0, keepdim=True)) @ bb
        sa = za_cal.std().clamp_min(1e-5)
        sb = zb_cal.std().clamp_min(1e-5)
        u, _, vt = torch.linalg.svd((zb_cal / sb).T @ (za_cal / sa), full_matrices=False)
        q_align = u @ vt  # maps B_pca -> A_pca; Q^T maps A_pca -> B_pca

        r_donor = op_a["r_psr"][:k, :k]
        r_transported = q_align @ r_donor @ q_align.T  # Conjugated rotation in B's coordinates
        shift_a_sub = op_a["delta_mu"] @ ba  # (k,)
        # Scale transported shift norm to recipient calibration std ratio
        shift_transported_full = (shift_a_sub @ q_align.T) * (sb / sa) @ bb.T
        shift_unaligned_full = shift_a_sub @ bb.T

        mu0_b = op_b["mu0"]

        def make_b_fn(rot_mat: torch.Tensor, shift_vec: torch.Tensor):
            def fn(h: torch.Tensor) -> torch.Tensor:
                z = (h - mu0_b) @ bb
                z_new = z @ rot_mat
                return h + shift_vec.unsqueeze(0) + (z_new - z) @ bb.T
            return fn

        # Baseline 1: Unaligned direct transfer (no coordinate alignment Q)
        m_unaligned = eval_psr_operator_on_items(
            mt, mdl, tok, cfg, eval_items_b, "prompt_0shot", lidx,
            make_b_fn(r_donor, shift_unaligned_full),
        )
        # Baseline 2: Coordinate-aligned shift ONLY, NO PSR rotation (R = I)
        m_aligned_nopsr = eval_psr_operator_on_items(
            mt, mdl, tok, cfg, eval_items_b, "prompt_0shot", lidx,
            make_b_fn(torch.eye(k), shift_transported_full),
        )
        # Full PSR-B: Coordinate-aligned conjugated rotation Q R_A Q^T + aligned shift
        m_aligned_psr = eval_psr_operator_on_items(
            mt, mdl, tok, cfg, eval_items_b, "prompt_0shot", lidx,
            make_b_fn(r_transported, shift_transported_full),
        )
        m_zero = eval_psr_operator_on_items(mt, mdl, tok, cfg, eval_items_b, "prompt_0shot", lidx, None)

        beats_em = m_aligned_psr["normalized_exact_match"] > max(
            m_zero["normalized_exact_match"], m_unaligned["normalized_exact_match"], m_aligned_nopsr["normalized_exact_match"]
        ) + 0.03
        beats_mg = m_aligned_psr["tokenizer_aware_logit_margin"] > max(
            m_zero["tokenizer_aware_logit_margin"], m_unaligned["tokenizer_aware_logit_margin"], m_aligned_nopsr["tokenizer_aware_logit_margin"]
        ) + 0.15

        verdict_b = "SUPPORTED" if beats_em else ("INCONCLUSIVE" if beats_mg else "FALSIFIED")
        psr_b_results[pkey] = {
            "verdict": verdict_b,
            "logit_only_gain": (not beats_em and beats_mg),
            "zero_shot": m_zero,
            "baseline_1_unaligned_direct": m_unaligned,
            "baseline_2_aligned_without_psr": m_aligned_nopsr,
            "aligned_with_psr_transfer": m_aligned_psr,
        }
        print(
            f"  ==> [{pkey}] VERDICT={verdict_b} | EM: 0s={m_zero['normalized_exact_match']:.2f} | "
            f"unaligned={m_unaligned['normalized_exact_match']:.2f} | align_no_psr={m_aligned_nopsr['normalized_exact_match']:.2f} | "
            f"align+psr={m_aligned_psr['normalized_exact_match']:.2f} || "
            f"Margin: 0s={m_zero['tokenizer_aware_logit_margin']:+.2f} | align_no_psr={m_aligned_nopsr['tokenizer_aware_logit_margin']:+.2f} | "
            f"align+psr={m_aligned_psr['tokenizer_aware_logit_margin']:+.2f}",
            flush=True,
        )
        del mdl
        gc.collect()

    report = {
        "repo_version": "v1.26.0",
        "protocol_version": "v1.26.0",
        "stage": "Stage28C_PSR01",
        "hypothesis": "HYP-GEO-MEM-001",
        "weights_modified": False,
        "psr_a_intra_model": psr_a_results,
        "psr_b_cross_model_calibration_aligned": psr_b_results,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 28C Complete [{report['wall_sec']}s] -> {out_p} ===")


if __name__ == "__main__":
    main()
