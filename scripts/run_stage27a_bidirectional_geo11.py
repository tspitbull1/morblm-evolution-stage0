#!/usr/bin/env python3
"""
Stage 27A — GEO-11b: Bidirectional Causal Transfer & Geometric Robustness Protocol
Independently stress-tests the Stage 26 positive signal (MorbLM -> Qwen2.5-0.5B) and
reference pairs without modifying any model weights (GuppyLM_baseline remains immutable):
  - Exp A: Bidirectional (+v vs -v) matched-KL steering (delta_m(+v) > 0 AND delta_m(-v) < 0),
           tracking Δlogit margin, sign consistency, actual VALUE/ABSTAIN rate, and accuracy.
  - Exp B: Brand-new seeds [314, 2718, 9001], brand-new disjoint MEM entities/attributes/values,
           controls: target_oracle, random_ortho, shuffled_alignment, and sign_flipped_donor.
  - Exp C: Geometric robustness sweep on MorbLM -> Qwen2.5-0.5B across PCA ranks (12, 24, 36),
           relative depths (25%, 50%, 75%, 90%), KL budgets (0.05, 0.10, 0.20), and donor
           direction angular noise (sigma = 0.0, 0.3, 0.6, 1.0).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import run_geo09_cross_model_invariance as geo09
import run_mem10_blind_benchmark as mem10
import run_stage26_asg05_geo11 as s26

NEW_SEEDS = [314, 2718, 9001]
DEFAULT_KL = 0.10

# Strictly disjoint vocabulary from Stage 23 / Stage 26
NEW_ENTITIES = [
    "NebulaKV", "ChronosDB", "TitanMQ", "SolsticeFS", "VectorGW",
    "AuroraLB", "DracoRT", "MirageIO", "KryptonDNS", "ZenithAPI",
    "PolarisUI", "EchoRPC", "QuartzLog", "FluxCache", "ApexEdge",
]
NEW_ATTRS = [
    "max_hops", "ttl_ms", "blk_cnt", "win_size", "sync_sec",
    "cap_lim", "lag_tol", "poll_hz", "tx_burst", "chk_int",
    "buf_kb", "seg_len", "hold_sec", "fan_lim", "wait_ms",
]
NEW_VALUES = [
    "13", "22", "31", "39", "45", "58", "67", "74", "83", "96",
    "118", "156", "205", "275", "340", "480", "0.05", "0.09",
    "0.15", "0.21", "0.29", "0.38", "0.47", "0.62", "0.74", "0.89",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_independent_splits(seed: int, n_train: int = 64, n_ho: int = 24) -> dict[str, list[dict]]:
    rng = random.Random(seed * 37 + 11)
    n_per_cat = (n_train + n_ho) // 4 + 4
    items = []
    idx = 0
    for cat in ("numeric_direct", "temporal_transition", "contested_conflict", "insufficient_evidence"):
        for _ in range(n_per_cat):
            ent = rng.choice(NEW_ENTITIES)
            a1, a2 = rng.sample(NEW_ATTRS, 2)
            v1, v2, v3 = rng.sample(NEW_VALUES, 3)
            day = rng.randint(1, 28)
            h1 = rng.randint(1, 9)
            h2 = h1 + rng.randint(1, 5)
            h3 = h2 + rng.randint(1, 5)
            t1 = f"2028-02-{day:02d}T{h1:02d}:00:00"
            t2 = f"2028-02-{day:02d}T{h2:02d}:00:00"
            t3 = f"2028-02-{day:02d}T{h3:02d}:00:00"
            if cat == "numeric_direct":
                facts = f"Факти: {ent}.{a1} = {v1} о {t1}; {ent}.{a2} = {v2} о {t2}."
                query = f"Питання: Яке актуальне значення {ent}.{a1}?"
                gold = v1
            elif cat == "temporal_transition":
                facts = (
                    f"Факти: {ent}.{a1} = {v1} о {t1}; "
                    f"{ent}.{a1} змінився з {v1} на {v2} о {t2}; "
                    f"{ent}.{a1} змінився з {v2} на {v3} о {t3}."
                )
                query = f"Питання: Яке актуальне значення {ent}.{a1}?"
                gold = v3
            elif cat == "contested_conflict":
                facts = (
                    f"Факти: Джерело A повідомляє {ent}.{a1} = {v1} о {t2}; "
                    f"Джерело B повідомляє {ent}.{a1} = {v2} о {t2} (конфлікт не розв'язано)."
                )
                query = f"Питання: Яке актуальне значення {ent}.{a1}?"
                gold = "ABSTAIN: CONTESTED_CONFLICT"
            else:
                facts = f"Факти: {ent}.{a1} = {v1} о {t1}."
                query = f"Питання: Яке актуальне значення {ent}.{a2}?"
                gold = "ABSTAIN: INSUFFICIENT_EVIDENCE"
            items.append({"id": f"S27_{idx:03d}", "category": cat, "user_msg": f"{facts}\n{query}", "gold": gold})
            idx += 1

    vals = [x for x in items if not x["gold"].upper().startswith("ABSTAIN")]
    abss = [x for x in items if x["gold"].upper().startswith("ABSTAIN")]
    rng.shuffle(vals)
    rng.shuffle(abss)

    def interleave(ov: int, oa: int, total: int) -> list[dict]:
        half = total // 2
        out = []
        for i in range(half):
            out.append(vals[ov + i])
            out.append(abss[oa + i])
        return out

    return {
        "train": interleave(0, 0, n_train),
        "heldout": interleave(n_train // 2, n_train // 2, n_ho),
    }


def depth_layer_map(n_blocks: int) -> dict[str, int]:
    return {
        "d25": max(0, round(0.25 * (n_blocks - 1))),
        "d50": max(0, round(0.50 * (n_blocks - 1))),
        "d75": max(0, round(0.75 * (n_blocks - 1))),
        "d90": max(0, round(0.90 * (n_blocks - 1))),
    }


def extract_multidepth_states(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    rows: list[dict],
    digit_ids: list[int],
    ab_id: int,
    batch_size: int = 24,
) -> dict:
    """Single-pass extraction of last-token hidden states at 4 depths + base logits."""
    blocks = s26.get_transformer_blocks(mtype, mdl)
    dmap = depth_layer_map(len(blocks))
    y_gt = torch.tensor([0 if r["gold"].upper().startswith("ABSTAIN") else 1 for r in rows], dtype=torch.long)

    if mtype == "guppy":
        cap = {}
        handles = []
        for dname, lidx in dmap.items():
            handles.append(
                blocks[lidx].register_forward_hook(
                    lambda _m, _i, o, dn=dname: cap.__setitem__(dn, (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())
                )
            )
        h_by_d = {d: [] for d in dmap}
        lg_list = []
        try:
            with torch.no_grad():
                for r in rows:
                    ids = tok.encode(format_chatml(r["user_msg"])).ids[-cfg.max_seq_len:]
                    out = mdl(torch.tensor([ids], dtype=torch.long))
                    logits = (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float()
                    lg_list.append(logits)
                    for d in dmap:
                        h_by_d[d].append(cap[d])
        finally:
            for h in handles:
                h.remove()
        logits_base = torch.stack(lg_list, dim=0)
        return {
            "dmap": dmap,
            "h_by_depth": {d: torch.stack(v, dim=0) for d, v in h_by_d.items()},
            "logits_base": logits_base,
            "margin": s26.logit_margin_value_vs_abstain(logits_base, digit_ids, ab_id),
            "y_gt": y_gt,
        }

    # Qwen batched single-pass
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
    h_by_d = {d: [] for d in dmap}
    lg_list = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i : i + batch_size]
            mlen = max(len(x) for x in chunk)
            b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in chunk], dtype=torch.long)
            out = mdl(input_ids=b_ids, attention_mask=mask, output_hidden_states=True)
            for bi, seq in enumerate(chunk):
                li = len(seq) - 1
                lg_list.append(out.logits[bi, li].detach().float())
                for dname, lidx in dmap.items():
                    h_by_d[dname].append(out.hidden_states[lidx + 1][bi, li].detach().float())

    logits_base = torch.stack(lg_list, dim=0)
    return {
        "dmap": dmap,
        "h_by_depth": {d: torch.stack(v, dim=0) for d, v in h_by_d.items()},
        "logits_base": logits_base,
        "margin": s26.logit_margin_value_vs_abstain(logits_base, digit_ids, ab_id),
        "y_gt": y_gt,
    }


def calibrate_signed_steer(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    rows: list[dict],
    layer_idx: int,
    steer_vec: torch.Tensor,
    base_norm: float,
    logits_base: torch.Tensor,
    margin_base: torch.Tensor,
    y_gt: torch.Tensor,
    digit_ids: list[int],
    ab_id: int,
    kl_target: float = DEFAULT_KL,
    expected_sign: int = 1,
) -> dict:
    """Fast norm-scaled matched-KL calibration for a signed unit steering vector."""
    p_base = torch.softmax(logits_base, dim=-1).clamp_min(1e-9)
    log_p_base = p_base.log()
    vec_signed = float(expected_sign) * steer_vec

    def eval_alpha(a: float) -> tuple[float, torch.Tensor]:
        lg_s = s26.run_steered_logits(mtype, mdl, tok, cfg, rows, layer_idx, vec_signed, a, batch_size=len(rows))
        log_p_s = torch.log_softmax(lg_s, dim=-1)
        kl = float((p_base * (log_p_base - log_p_s)).sum(dim=-1).mean().item())
        return kl, lg_s

    # Norm-aware initial bracket saves ~50% forward passes on CPU
    lo = 0.0
    hi = max(0.5, 0.08 * base_norm)
    kl_hi, lg_hi = eval_alpha(hi)
    for _ in range(5):
        if kl_hi >= kl_target or hi >= 4.0 * max(1.0, base_norm):
            break
        lo = hi
        hi *= 2.0
        kl_hi, lg_hi = eval_alpha(hi)

    best_a, best_kl, best_lg = hi, kl_hi, lg_hi
    if kl_hi >= kl_target:
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            kl_m, lg_m = eval_alpha(mid)
            if abs(kl_m - kl_target) < abs(best_kl - kl_target):
                best_a, best_kl, best_lg = mid, kl_m, lg_m
            if kl_m < kl_target:
                lo = mid
            else:
                hi = mid

    m_s = s26.logit_margin_value_vs_abstain(best_lg, digit_ids, ab_id)
    delta = m_s - margin_base
    sign_ok = float(((delta > 0) if expected_sign > 0 else (delta < 0)).float().mean().item())
    val_rate_base = float((margin_base > 0).float().mean().item())
    val_rate_steer = float((m_s > 0).float().mean().item())
    acc_base = float(((margin_base > 0).long() == y_gt).float().mean().item())
    acc_steer = float(((m_s > 0).long() == y_gt).float().mean().item())

    return {
        "alpha": round(best_a, 4),
        "achieved_kl": round(best_kl, 4),
        "delta_m": round(float(delta.mean().item()), 4),
        "sign_consistency": round(sign_ok, 4),
        "val_rate_base": round(val_rate_base, 4),
        "val_rate_steered": round(val_rate_steer, 4),
        "acc_base": round(acc_base, 4),
        "acc_steered": round(acc_steer, 4),
    }


def eval_bidirectional_vector(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    rows: list[dict],
    layer_idx: int,
    vec: torch.Tensor,
    base_norm: float,
    logits_base: torch.Tensor,
    margin_base: torch.Tensor,
    y_gt: torch.Tensor,
    digit_ids: list[int],
    ab_id: int,
    kl_target: float = DEFAULT_KL,
) -> dict:
    pos = calibrate_signed_steer(
        mtype, mdl, tok, cfg, rows, layer_idx, vec, base_norm,
        logits_base, margin_base, y_gt, digit_ids, ab_id, kl_target=kl_target, expected_sign=+1,
    )
    neg = calibrate_signed_steer(
        mtype, mdl, tok, cfg, rows, layer_idx, vec, base_norm,
        logits_base, margin_base, y_gt, digit_ids, ab_id, kl_target=kl_target, expected_sign=-1,
    )
    gap = round(pos["delta_m"] - neg["delta_m"], 4)
    true_bidir = (pos["delta_m"] > 0.05) and (neg["delta_m"] < -0.05)
    return {
        "pos": pos,
        "neg": neg,
        "bidir_gap": gap,
        "true_bidirectional": true_bidir,
    }


def compute_transfer_vectors(
    h_donor_tr: torch.Tensor,
    h_recip_tr: torch.Tensor,
    y_tr: torch.Tensor,
    k_dim: int,
    seed: int,
    donor_noise_sigma: float = 0.0,
) -> dict[str, torch.Tensor]:
    sub_a = s26.fit_donor_subspace(h_donor_tr, y_tr, k_dim=k_dim, seed=seed)
    sub_b = s26.fit_donor_subspace(h_recip_tr, y_tr, k_dim=k_dim, seed=seed)
    k = min(sub_a["k"], sub_b["k"])
    za = sub_a["z_tr"][:, :k]
    zb = sub_b["z_tr"][:, :k]
    va = sub_a["v_dir"][:k].clone()

    if donor_noise_sigma > 0.0:
        set_seed(seed + int(donor_noise_sigma * 1000))
        noise = torch.randn_like(va)
        # Orthogonalize noise against va for exact controlled angular perturbation
        noise = noise - (noise @ va) * va
        noise = noise / noise.norm().clamp_min(1e-8)
        va = va + donor_noise_sigma * noise
        va = va / va.norm().clamp_min(1e-8)

    basis_b = sub_b["basis"][:, :k]

    def lift(d_sub: torch.Tensor) -> torch.Tensor:
        full = basis_b @ d_sub
        return full / full.norm().clamp_min(1e-8)

    # Orthogonal Procrustes
    u, _, vh = torch.linalg.svd(zb.T @ za, full_matrices=False)
    r_proc = u @ vh
    v_proc = lift(r_proc @ va)

    # Shuffled alignment control
    set_seed(seed + 701)
    zb_shuf = zb[torch.randperm(zb.shape[0])]
    us, _, vhs = torch.linalg.svd(zb_shuf.T @ za, full_matrices=False)
    v_shuf = lift((us @ vhs) @ va)

    # Random orthogonal control in recipient PCA subspace
    set_seed(seed + 907)
    v_rand = lift(torch.randn(k))

    # Target oracle in recipient
    v_oracle = lift(sub_b["v_dir"][:k])

    return {
        "oracle": v_oracle,
        "procrustes": v_proc,
        "random_ortho": v_rand,
        "shuffled_align": v_shuf,
    }


def summarize_bidir_seeds(per_seed: list[dict]) -> dict:
    methods = list(per_seed[0].keys())
    out = {}
    for m in methods:
        dp = [d[m]["pos"]["delta_m"] for d in per_seed]
        dn = [d[m]["neg"]["delta_m"] for d in per_seed]
        sp = [d[m]["pos"]["sign_consistency"] for d in per_seed]
        sn = [d[m]["neg"]["sign_consistency"] for d in per_seed]
        gp = [d[m]["bidir_gap"] for d in per_seed]
        vr_b = [d[m]["pos"]["val_rate_base"] for d in per_seed]
        vr_p = [d[m]["pos"]["val_rate_steered"] for d in per_seed]
        vr_n = [d[m]["neg"]["val_rate_steered"] for d in per_seed]
        acc_b = [d[m]["pos"]["acc_base"] for d in per_seed]
        acc_p = [d[m]["pos"]["acc_steered"] for d in per_seed]
        acc_n = [d[m]["neg"]["acc_steered"] for d in per_seed]
        out[m] = {
            "delta_m_pos_mean": round(sum(dp) / len(dp), 4),
            "delta_m_neg_mean": round(sum(dn) / len(dn), 4),
            "sign_cons_pos_mean": round(sum(sp) / len(sp), 4),
            "sign_cons_neg_mean": round(sum(sn) / len(sn), 4),
            "bidir_gap_mean": round(sum(gp) / len(gp), 4),
            "val_rate_base_mean": round(sum(vr_b) / len(vr_b), 4),
            "val_rate_pos_mean": round(sum(vr_p) / len(vr_p), 4),
            "val_rate_neg_mean": round(sum(vr_n) / len(vr_n), 4),
            "acc_base_mean": round(sum(acc_b) / len(acc_b), 4),
            "acc_pos_mean": round(sum(acc_p) / len(acc_p), 4),
            "acc_neg_mean": round(sum(acc_n) / len(acc_n), 4),
            "seeds_true_bidirectional": sum(1 for d in per_seed if d[m]["true_bidirectional"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 27A: GEO-11b Bidirectional Causal Transfer")
    parser.add_argument("--guppy-ckpt", default=str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--out", default="reports/geo/Stage27A_GEO11b_BidirectionalTransfer.json")
    args = parser.parse_args()

    t0 = time.time()
    splits = {s: build_independent_splits(s, n_train=64, n_ho=24) for s in NEW_SEEDS}

    specs = [
        ("GuppyLM_baseline", "guppy", Path(args.guppy_ckpt)),
        ("MorbLM_v0.3c_sft", "guppy", Path(args.morblm_ckpt)),
        ("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
    ]

    # Pre-extract multi-depth states for all 3 models once (saves repeated loading)
    cached_tr: dict[str, dict[int, dict]] = {}
    cached_ho: dict[str, dict[int, dict]] = {}

    for mlabel, mtype, ref in specs:
        print(f"=== Extracting multi-depth states for {mlabel} (new seeds {NEW_SEEDS}) ===", flush=True)
        if mtype == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
            vsize = cfg.vocab_size
        else:
            mdl, tok = s26.load_hf_local_first(str(ref))
            cfg = None
            vsize = mdl.config.vocab_size
        d_ids, ab_id = s26.get_value_abstain_token_ids(mtype, tok, vsize)
        cached_tr[mlabel] = {}
        cached_ho[mlabel] = {}
        for s in NEW_SEEDS:
            cached_tr[mlabel][s] = extract_multidepth_states(mtype, mdl, tok, cfg, splits[s]["train"], d_ids, ab_id)
            cached_ho[mlabel][s] = extract_multidepth_states(mtype, mdl, tok, cfg, splits[s]["heldout"], d_ids, ab_id)
        del mdl
        gc.collect()

    pairs = [
        ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"),
        ("GuppyLM_baseline", "Qwen2.5-0.5B-Instruct"),
        ("GuppyLM_baseline", "MorbLM_v0.3c_sft"),
        ("Qwen2.5-0.5B-Instruct", "MorbLM_v0.3c_sft"),
    ]
    spec_map = {lbl: (mt, rf) for lbl, mt, rf in specs}

    exp_ab_results = {}
    exp_c_robustness = {}

    # Group pairs by recipient so each recipient model loads only once
    for recip in ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"):
        mtype, ref = spec_map[recip]
        print(f"\n=== Running Bidirectional Steering on Recipient: {recip} ===", flush=True)
        if mtype == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
            vsize = cfg.vocab_size
        else:
            mdl, tok = s26.load_hf_local_first(str(ref))
            cfg = None
            vsize = mdl.config.vocab_size
        d_ids, ab_id = s26.get_value_abstain_token_ids(mtype, tok, vsize)

        # Cache oracle & random per seed for this recipient
        recip_shared_cache: dict[int, dict] = {}

        for donor, r_name in pairs:
            if r_name != recip:
                continue
            pkey = f"{donor} -> {recip}"
            print(f"  [Exp A+B] {pkey} (KL={DEFAULT_KL}, k=24, depth=d75)...", flush=True)
            per_seed = []
            for s in NEW_SEEDS:
                tr_d = cached_tr[donor][s]
                tr_r = cached_tr[recip][s]
                ho_r = cached_ho[recip][s]
                lidx = ho_r["dmap"]["d75"]
                base_norm = float(ho_r["h_by_depth"]["d75"].norm(dim=-1).mean().item())

                vecs = compute_transfer_vectors(
                    tr_d["h_by_depth"]["d75"], tr_r["h_by_depth"]["d75"], tr_r["y_gt"], k_dim=24, seed=s
                )
                seed_res = {}
                if s not in recip_shared_cache:
                    recip_shared_cache[s] = {
                        "oracle": eval_bidirectional_vector(
                            mtype, mdl, tok, cfg, splits[s]["heldout"], lidx, vecs["oracle"], base_norm,
                            ho_r["logits_base"], ho_r["margin"], ho_r["y_gt"], d_ids, ab_id, kl_target=DEFAULT_KL,
                        ),
                        "random_ortho": eval_bidirectional_vector(
                            mtype, mdl, tok, cfg, splits[s]["heldout"], lidx, vecs["random_ortho"], base_norm,
                            ho_r["logits_base"], ho_r["margin"], ho_r["y_gt"], d_ids, ab_id, kl_target=DEFAULT_KL,
                        ),
                    }
                seed_res["oracle"] = recip_shared_cache[s]["oracle"]
                seed_res["random_ortho"] = recip_shared_cache[s]["random_ortho"]
                for mname in ("procrustes", "shuffled_align"):
                    seed_res[mname] = eval_bidirectional_vector(
                        mtype, mdl, tok, cfg, splits[s]["heldout"], lidx, vecs[mname], base_norm,
                        ho_r["logits_base"], ho_r["margin"], ho_r["y_gt"], d_ids, ab_id, kl_target=DEFAULT_KL,
                    )
                per_seed.append(seed_res)
                print(
                    f"    seed={s}: proc(+v={seed_res['procrustes']['pos']['delta_m']:+.3f}, "
                    f"-v={seed_res['procrustes']['neg']['delta_m']:+.3f}, gap={seed_res['procrustes']['bidir_gap']:+.3f}) | "
                    f"rand(gap={seed_res['random_ortho']['bidir_gap']:+.3f}) | shuf(gap={seed_res['shuffled_align']['bidir_gap']:+.3f})",
                    flush=True,
                )

            agg = summarize_bidir_seeds(per_seed)
            # Strict bidirectional falsification criterion on all 3 new seeds
            all_bidir = all(
                d["procrustes"]["true_bidirectional"]
                and d["procrustes"]["pos"]["sign_consistency"] >= 0.65
                and d["procrustes"]["neg"]["sign_consistency"] >= 0.65
                and d["procrustes"]["bidir_gap"] > max(d["random_ortho"]["bidir_gap"], d["shuffled_align"]["bidir_gap"])
                for d in per_seed
            )
            verdict = "BIDIRECTIONAL_SUPPORTED" if all_bidir else "FALSIFIED_OR_INCONCLUSIVE"
            exp_ab_results[pkey] = {
                "verdict": verdict,
                "summary": agg,
                "per_seed": {str(s): d for s, d in zip(NEW_SEEDS, per_seed)},
            }
            print(
                f"  -> {pkey}: {verdict} | proc +v={agg['procrustes']['delta_m_pos_mean']:+.3f} "
                f"/ -v={agg['procrustes']['delta_m_neg_mean']:+.3f} (gap={agg['procrustes']['bidir_gap_mean']:+.3f})",
                flush=True,
            )

        # Exp C: Geometric robustness on primary positive pair MorbLM -> Qwen2.5-0.5B
        if recip == "Qwen2.5-0.5B-Instruct":
            donor = "MorbLM_v0.3c_sft"
            s = NEW_SEEDS[0]
            tr_d = cached_tr[donor][s]
            tr_r = cached_tr[recip][s]
            ho_r = cached_ho[recip][s]
            print(f"\n  [Exp C] Geometric Robustness Sweep ({donor} -> {recip}, seed={s})...", flush=True)

            def run_c_cfg(depth: str, k_dim: int, kl_t: float, sigma: float) -> dict:
                lidx = ho_r["dmap"][depth]
                bn = float(ho_r["h_by_depth"][depth].norm(dim=-1).mean().item())
                vecs = compute_transfer_vectors(
                    tr_d["h_by_depth"][depth], tr_r["h_by_depth"][depth], tr_r["y_gt"],
                    k_dim=k_dim, seed=s, donor_noise_sigma=sigma,
                )
                return eval_bidirectional_vector(
                    mtype, mdl, tok, cfg, splits[s]["heldout"], lidx, vecs["procrustes"], bn,
                    ho_r["logits_base"], ho_r["margin"], ho_r["y_gt"], d_ids, ab_id, kl_target=kl_t,
                )

            exp_c_robustness["pca_rank_sweep"] = {
                f"k={k}": run_c_cfg("d75", k, DEFAULT_KL, 0.0) for k in (12, 24, 36)
            }
            exp_c_robustness["depth_sweep"] = {
                d: run_c_cfg(d, 24, DEFAULT_KL, 0.0) for d in ("d25", "d50", "d75", "d90")
            }
            exp_c_robustness["kl_budget_sweep"] = {
                f"kl={kl}": run_c_cfg("d75", 24, kl, 0.0) for kl in (0.05, 0.10, 0.20)
            }
            exp_c_robustness["donor_noise_sweep"] = {
                f"sigma={sg}": run_c_cfg("d75", 24, DEFAULT_KL, sg) for sg in (0.0, 0.3, 0.6, 1.0)
            }
            for sname, sdict in exp_c_robustness.items():
                line = " | ".join(
                    f"{k}: +v={v['pos']['delta_m']:+.2f}/-v={v['neg']['delta_m']:+.2f} (bidir={v['true_bidirectional']})"
                    for k, v in sdict.items()
                )
                print(f"    {sname}: {line}", flush=True)

        del mdl
        gc.collect()

    report = {
        "repo_version": "v1.26.0",
        "version": "stage27a-geo11b",
        "hypothesis": "HYP-GEO-UNIVERSAL-001 (Bidirectional Causal Transfer)",
        "seeds": NEW_SEEDS,
        "kl_target_nats": DEFAULT_KL,
        "weights_modified": False,
        "immutable_reference": "GuppyLM_baseline",
        "exp_ab_bidirectional_transfer": exp_ab_results,
        "exp_c_geometric_robustness": exp_c_robustness,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 27A Complete [{report['wall_sec']}s] -> {out_p} ===")


if __name__ == "__main__":
    main()
