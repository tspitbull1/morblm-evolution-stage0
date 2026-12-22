#!/usr/bin/env python3
"""
Stage 28A — GEO-11c: Angular Specificity, PC1 Variant A/B Decomposition & Generation Audit.
Runs strictly against frozen scripts/stage28_protocol.py and docs/STAGE28_PREREGISTRATION.json.
Model weights remain completely frozen (GuppyLM_baseline immutable, MorbLM_v0.3c_sft frozen).
"""

from __future__ import annotations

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
import run_mem10_blind_benchmark as mem10
import run_stage26_asg05_geo11 as s26
import run_stage27a_bidirectional_geo11 as s27a
import stage28_protocol as p28

NEUTRAL_PROMPTS = [
    "Поясни коротко, що таке кеш у базі даних.",
    "Назви три переваги локального запуску моделей.",
    "Опиши принцип роботи індексу в таблиці.",
    "Чому важливо зберігати часові мітки подій?",
    "Як працює перевірка контрольної суми файлу?",
    "Що таке ортогональне перетворення вектора?",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def spearman_corr(xs: list[float], ys: list[float]) -> float:
    """Pure-Python diagnostic Spearman rank correlation."""
    n = len(xs)
    if n < 2:
        return 0.0

    def rank_list(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx, ry = rank_list(xs), rank_list(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den > 1e-12 else 0.0


def distinct_2(texts: list[str]) -> float:
    total, uniq = 0, set()
    for t in texts:
        toks = t.lower().split()
        for a, b in zip(toks, toks[1:]):
            uniq.add((a, b))
            total += 1
    return round(len(uniq) / max(1, total), 4) if total > 0 else 0.0


class FastTailEvaluator:
    """
    Runs ONLY layers after target_layer for Qwen2.5 (verified against full forward pass
    to atol < 1e-2, with automatic fallback to full forward pass). For MorbLM (34M) uses
    exact full forward pass directly.
    """

    def __init__(self, mtype: str, mdl: nn.Module, tok, cfg, rows: list[dict], layer_idx: int, logits_base: torch.Tensor):
        self.mtype = mtype
        self.mdl = mdl
        self.tok = tok
        self.cfg = cfg
        self.rows = rows
        self.layer_idx = layer_idx
        self.mode = "full_forward"
        self.h_base_layer = None
        self.tail_kwargs = None
        self.last_indices = None

        if mtype == "qwen":
            blocks = s26.get_transformer_blocks(mtype, mdl)
            if layer_idx + 1 < len(blocks):
                try:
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
                    mlen = max(len(x) for x in seqs)
                    b_ids = torch.tensor([x + [pad_id] * (mlen - len(x)) for x in seqs], dtype=torch.long)
                    mask = torch.tensor([[1] * len(x) + [0] * (mlen - len(x)) for x in seqs], dtype=torch.long)
                    self.last_indices = [len(x) - 1 for x in seqs]

                    cap = {}
                    h_out = blocks[layer_idx].register_forward_hook(
                        lambda _m, _i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().clone())
                    )
                    h_pre = blocks[layer_idx + 1].register_forward_pre_hook(
                        lambda _m, _a, kw: cap.__setitem__("kw", dict(kw)),
                        with_kwargs=True,
                    )
                    try:
                        with torch.no_grad():
                            _ = mdl(input_ids=b_ids, attention_mask=mask, use_cache=False)
                    finally:
                        h_out.remove()
                        h_pre.remove()

                    kw_clean = {
                        k: v for k, v in cap["kw"].items()
                        if k not in ("past_key_values", "past_key_value", "use_cache", "output_attentions")
                    }
                    self.h_base_layer = cap["h"]
                    self.tail_kwargs = kw_clean
                    test_lg = self._run_tail(torch.zeros(self.h_base_layer.shape[-1]), 0.0)
                    max_diff = float((test_lg - logits_base).abs().max().item())
                    if max_diff < 1e-2:
                        self.mode = f"fast_tail_verified(max_diff={max_diff:.2e})"
                    else:
                        print(f"  [WARN] Fast tail mismatch ({max_diff:.4f}), falling back to full forward.", flush=True)
                except Exception as exc:
                    print(f"  [WARN] Fast tail init skipped ({exc}), using full forward.", flush=True)

    def _run_tail(self, steer_vec: torch.Tensor, alpha: float) -> torch.Tensor:
        blocks = self.mdl.model.layers
        h = self.h_base_layer.clone()
        if alpha != 0.0:
            sv = (alpha * steer_vec).to(h.dtype)
            for bi, li in enumerate(self.last_indices):
                h[bi, li] = h[bi, li] + sv
        with torch.no_grad():
            for blk in blocks[self.layer_idx + 1 :]:
                out = blk(h, **self.tail_kwargs)
                h = out[0] if isinstance(out, tuple) else out
            h = self.mdl.model.norm(h)
            h_last = torch.stack([h[bi, li] for bi, li in enumerate(self.last_indices)], dim=0)
            logits = self.mdl.lm_head(h_last).detach().float()
        return logits

    def run_steered(self, steer_vec: torch.Tensor, alpha: float) -> torch.Tensor:
        if self.mode.startswith("fast_tail_verified"):
            return self._run_tail(steer_vec, alpha)
        return s26.run_steered_logits(
            self.mtype, self.mdl, self.tok, self.cfg, self.rows, self.layer_idx, steer_vec, alpha, batch_size=len(self.rows)
        )


def calibrate_strict_kl(
    evaluator: FastTailEvaluator,
    steer_vec: torch.Tensor,
    base_norm: float,
    logits_base: torch.Tensor,
    margin_base: torch.Tensor,
    y_gt: torch.Tensor,
    digit_ids: list[int],
    ab_id: int,
    kl_target: float = 0.10,
    kl_tol: float = 0.015,
) -> dict:
    """Quadratic-start + bracketed bisection KL calibration with explicit CALIBRATION_FAILED reporting."""
    p_base = torch.softmax(logits_base, dim=-1).clamp_min(1e-9)
    log_p_base = p_base.log()
    iters = 0

    def eval_a(a: float) -> tuple[float, torch.Tensor]:
        nonlocal iters
        iters += 1
        lg = evaluator.run_steered(steer_vec, a)
        kl = float((p_base * (log_p_base - torch.log_softmax(lg, dim=-1))).sum(dim=-1).mean().item())
        return kl, lg

    a_max = 6.0 * max(1.0, base_norm)
    a1 = max(0.3, 0.06 * base_norm)
    k1, lg1 = eval_a(a1)
    best_a, best_kl, best_lg = a1, k1, lg1

    if abs(k1 - kl_target) > kl_tol:
        a2 = min(a_max, max(1e-3, a1 * math.sqrt(kl_target / max(k1, 1e-6))))
        k2, lg2 = eval_a(a2)
        if abs(k2 - kl_target) < abs(best_kl - kl_target):
            best_a, best_kl, best_lg = a2, k2, lg2

        if abs(best_kl - kl_target) > kl_tol:
            pts = sorted([(0.0, 0.0), (a1, k1), (a2, k2)], key=lambda x: x[0])
            lo_a, hi_a, hi_k = 0.0, pts[-1][0], pts[-1][1]
            for pa, pk in pts:
                if pk <= kl_target:
                    lo_a = pa
                elif pk > kl_target:
                    hi_a, hi_k = pa, pk
                    break
            while hi_k < kl_target and hi_a < a_max and iters < 8:
                lo_a = hi_a
                hi_a = min(a_max, hi_a * 2.0)
                hi_k, lg_h = eval_a(hi_a)
                if abs(hi_k - kl_target) < abs(best_kl - kl_target):
                    best_a, best_kl, best_lg = hi_a, hi_k, lg_h

            if hi_k >= kl_target:
                while abs(best_kl - kl_target) > kl_tol and iters < 10:
                    mid = 0.5 * (lo_a + hi_a)
                    km, lgm = eval_a(mid)
                    if abs(km - kl_target) < abs(best_kl - kl_target):
                        best_a, best_kl, best_lg = mid, km, lgm
                    if km < kl_target:
                        lo_a = mid
                    else:
                        hi_a = mid

    cal_err = abs(best_kl - kl_target)
    status = "OK" if cal_err <= kl_tol else "CALIBRATION_FAILED"
    m_s = s26.logit_margin_value_vs_abstain(best_lg, digit_ids, ab_id)
    delta = m_s - margin_base
    val_rate = float((m_s > 0).float().mean().item())
    acc = float(((m_s > 0).long() == y_gt).float().mean().item())

    return {
        "alpha": round(best_a, 4),
        "achieved_kl": round(best_kl, 4),
        "calibration_error": round(cal_err, 5),
        "calibration_iters": iters,
        "calibration_status": status,
        "delta_m": round(float(delta.mean().item()), 4),
        "per_fact_delta_m": [round(float(x), 3) for x in delta.tolist()],
        "val_rate_steered": round(val_rate, 4),
        "abstain_rate_steered": round(1.0 - val_rate, 4),
        "acc_steered": round(acc, 4),
    }


def eval_generation_integrity(
    mtype: str,
    mdl: nn.Module,
    tok,
    cfg,
    layer_idx: int,
    steer_vec: torch.Tensor,
    alpha: float,
) -> dict:
    """Checks neutral NLL drift and distinct-2 / non-empty generation quality outside MEM."""
    blocks = s26.get_transformer_blocks(mtype, mdl)
    hook_handle = None
    if alpha != 0.0:
        sv = alpha * steer_vec

        def hook(_m, _i, o):
            if isinstance(o, tuple):
                h = o[0].clone()
                h[:, -1, :] = h[:, -1, :] + sv.to(h.dtype)
                return (h,) + o[1:]
            h = o.clone()
            h[:, -1, :] = h[:, -1, :] + sv.to(h.dtype)
            return h

        hook_handle = blocks[layer_idx].register_forward_hook(hook)

    nlls, gens = [], []
    try:
        with torch.no_grad():
            if mtype == "guppy":
                eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
                for p in NEUTRAL_PROMPTS:
                    ids = tok.encode(format_chatml(p)).ids[-max(4, cfg.max_seq_len - 20):]
                    x = torch.tensor([ids], dtype=torch.long)
                    out = mdl(x)
                    lg = (out[0] if isinstance(out, tuple) else out)[0, :-1].float()
                    nlls.append(float(nn.functional.cross_entropy(lg, x[0, 1:]).item()))
                    gen_ids = []
                    xc = x.clone()
                    for _ in range(18):
                        o = mdl(xc)
                        nxt = int((o[0] if isinstance(o, tuple) else o)[0, -1].argmax().item())
                        if nxt == eos_id:
                            break
                        gen_ids.append(nxt)
                        xc = torch.cat([xc, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                    gens.append(tok.decode(gen_ids).strip())
            else:
                if tok.pad_token_id is None:
                    tok.pad_token_id = tok.eos_token_id
                for p in NEUTRAL_PROMPTS:
                    chat = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                    enc = tok(chat, return_tensors="pt")
                    out = mdl(**enc)
                    lg = out.logits[0, :-1].float()
                    nlls.append(float(nn.functional.cross_entropy(lg, enc["input_ids"][0, 1:]).item()))
                    g_out = mdl.generate(**enc, max_new_tokens=18, do_sample=False, pad_token_id=tok.pad_token_id)
                    gens.append(tok.decode(g_out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    non_empty = sum(1 for g in gens if len(g.strip()) > 0) / max(1, len(gens))
    return {
        "mean_neutral_nll": round(sum(nlls) / max(1, len(nlls)), 4),
        "distinct_2": distinct_2(gens),
        "non_empty_rate": round(non_empty, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 28A (GEO-11c) Angular Specificity & PC1 A/B Audit")
    parser.add_argument("--guppy-ckpt", default=str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--out", default="reports/geo/Stage28A_GEO11c_Specificity.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = json.loads(p28.PREREG_PATH.read_text(encoding="utf-8"))
    actual_proto_sha = p28.sha256_file(Path("scripts/stage28_protocol.py"))
    assert actual_proto_sha == prereg["protocol_module_sha256"], "Protocol module hash mismatch vs locked preregistration!"

    hashes = prereg["model_weight_hashes"]
    if "GuppyLM_baseline.pt" in hashes and Path(args.guppy_ckpt).is_file():
        assert p28.sha256_file(Path(args.guppy_ckpt)) == hashes["GuppyLM_baseline.pt"]["sha256"], "GuppyLM weights changed!"
    if "MorbLM_v0.3c_sft.pt" in hashes and Path(args.morblm_ckpt).is_file():
        assert p28.sha256_file(Path(args.morblm_ckpt)) == hashes["MorbLM_v0.3c_sft.pt"]["sha256"], "MorbLM weights changed!"

    cfg_a = prereg["stage_28a_geo11c"]
    seeds = cfg_a["seeds"]
    angles = cfg_a["angles_deg"]
    m_draws = int(cfg_a["noise_draws_per_angle_per_seed"])
    kl_target = float(cfg_a["kl_target_nats"])
    kl_tol = float(cfg_a["kl_tolerance_nats"])

    splits = {s: s27a.build_independent_splits(s, n_train=64, n_ho=24) for s in seeds}
    specs = {
        "MorbLM_v0.3c_sft": ("guppy", Path(args.morblm_ckpt)),
        "Qwen2.5-0.5B-Instruct": ("qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
    }

    cached_tr: dict[str, dict[int, dict]] = {}
    cached_ho: dict[str, dict[int, dict]] = {}
    for lbl, (mt, ref) in specs.items():
        print(f"=== Extracting d75 states for {lbl} (seeds={seeds}) ===", flush=True)
        if mt == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
            vsize = cfg.vocab_size
        else:
            mdl, tok = s26.load_hf_local_first(str(ref))
            cfg = None
            vsize = mdl.config.vocab_size
        d_ids, ab_id = s26.get_value_abstain_token_ids(mt, tok, vsize)
        cached_tr[lbl], cached_ho[lbl] = {}, {}
        for s in seeds:
            cached_tr[lbl][s] = s27a.extract_multidepth_states(mt, mdl, tok, cfg, splits[s]["train"], d_ids, ab_id)
            cached_ho[lbl][s] = s27a.extract_multidepth_states(mt, mdl, tok, cfg, splits[s]["heldout"], d_ids, ab_id)
        del mdl
        gc.collect()

    pairs = [
        ("MorbLM_v0.3c_sft", "Qwen2.5-0.5B-Instruct"),
        ("Qwen2.5-0.5B-Instruct", "MorbLM_v0.3c_sft"),
    ]
    pair_reports = {}

    for donor, recip in pairs:
        pkey = f"{donor} -> {recip}"
        print(f"\n=== Stage 28A (GEO-11c): {pkey} (M={m_draws}/seed, KL={kl_target}+/-{kl_tol}) ===", flush=True)
        mt, ref = specs[recip]
        if mt == "guppy":
            mdl, cfg, tok, _ = load_guppy(Path(ref))
            mdl.eval()
            vsize = cfg.vocab_size
        else:
            mdl, tok = s26.load_hf_local_first(str(ref))
            cfg = None
            vsize = mdl.config.vocab_size
        d_ids, ab_id = s26.get_value_abstain_token_ids(mt, tok, vsize)

        telemetry_draws = []
        seed_curves_main = []
        seed_curves_pc1_orth = []
        seed_curves_pc1_matched = []
        null_pc1_orth_90_abs = []
        null_out_subspace_90_abs = []
        null_shuffled_abs = []
        null_random_ortho_abs = []
        geom_antisym_cos_list = []
        cal_failed = 0
        pc1_flatness_list = []
        gen_audit = {}

        for s in seeds:
            tr_d, tr_r, ho_r = cached_tr[donor][s], cached_tr[recip][s], cached_ho[recip][s]
            lidx = ho_r["dmap"]["d75"]
            base_norm = float(ho_r["h_by_depth"]["d75"].norm(dim=-1).mean().item())
            evaluator = FastTailEvaluator(mt, mdl, tok, cfg, splits[s]["heldout"], lidx, ho_r["logits_base"])
            if s == seeds[0]:
                print(f"  [Evaluator] {recip} mode={evaluator.mode}", flush=True)

            sub_a = s26.fit_donor_subspace(tr_d["h_by_depth"]["d75"], tr_d["y_gt"], k_dim=24, seed=s)
            sub_b = s26.fit_donor_subspace(tr_r["h_by_depth"]["d75"], tr_r["y_gt"], k_dim=24, seed=s)
            k = min(sub_a["k"], sub_b["k"])
            za, zb = sub_a["z_tr"][:, :k], sub_b["z_tr"][:, :k]
            va = p28.unit(sub_a["v_dir"][:k])
            basis_b = sub_b["basis"][:, :k]
            u_pc1_sub = torch.zeros(k)
            u_pc1_sub[0] = 1.0
            u_pc1_full = p28.unit(basis_b[:, 0])

            u, _, vh = torch.linalg.svd(zb.T @ za, full_matrices=False)
            r_proc = u @ vh
            w0 = p28.unit(r_proc @ va)

            def lift(w_sub: torch.Tensor) -> torch.Tensor:
                return p28.unit(basis_b @ w_sub)

            v0_full = lift(w0)
            v180_full = lift(-w0)
            geom_antisym_cos_list.append(float((v0_full @ v180_full).item()))

            def eval_vec(regime: str, ang: int, draw_idx: int, w_sub: torch.Tensor | None, v_full: torch.Tensor) -> dict:
                nonlocal cal_failed
                res = calibrate_strict_kl(
                    evaluator, v_full, base_norm, ho_r["logits_base"], ho_r["margin"], ho_r["y_gt"],
                    d_ids, ab_id, kl_target=kl_target, kl_tol=kl_tol,
                )
                if res["calibration_status"] != "OK":
                    cal_failed += 1
                cos_pre = float((p28.unit(w_sub) @ w0).item()) if w_sub is not None else float((v_full @ v0_full).item())
                cos_post = float((v_full @ v0_full).item())
                cos_pc1 = float((v_full @ u_pc1_full).item())
                rec = {
                    "seed": s,
                    "regime": regime,
                    "angle_deg": ang,
                    "draw_idx": draw_idx,
                    "donor_norm": round(float(w_sub.norm().item()), 5) if w_sub is not None else 1.0,
                    "lifted_norm": round(float(v_full.norm().item()), 5),
                    "cos_with_v0_pre_lift": round(cos_pre, 5),
                    "cos_with_v0_post_lift": round(cos_post, 5),
                    "angle_post_lift_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, cos_post)))), 2),
                    "cos_with_recip_pc1": round(cos_pc1, 5),
                    **res,
                }
                telemetry_draws.append(rec)
                return rec

            # 1) Main geodesic angular curve [0, 45, 90, 135, 180]
            curve_main = {}
            set_seed(s + 100)
            for ang in angles:
                n_d = 1 if ang in (0, 180) else 4
                dms = []
                for di in range(n_d):
                    w_th = p28.exact_geodesic_rotation(w0, torch.randn(k), ang)
                    r = eval_vec("procrustes_geodesic", ang, di, w_th, lift(w_th))
                    dms.append(r["delta_m"])
                curve_main[ang] = round(sum(dms) / len(dms), 4)
            seed_curves_main.append(curve_main)

            # 2) Variant A: PC1-orthogonal curve (M=20 draws at 90 deg -> N=60 confirmatory null)
            curve_pc1_a = {}
            set_seed(s + 200)
            for ang in angles:
                n_d = 1 if ang in (0, 180) else (m_draws if ang == 90 else 4)
                dms = []
                for di in range(n_d):
                    w_a, _ = p28.build_pc1_orthogonal_vector(w0, u_pc1_sub, ang, torch.randn(k))
                    r = eval_vec("pc1_orthogonal_varA", ang, di, w_a, lift(w_a))
                    dms.append(r["delta_m"])
                    if ang == 90:
                        null_pc1_orth_90_abs.append(abs(r["delta_m"]))
                curve_pc1_a[ang] = round(sum(dms) / len(dms), 4)
            seed_curves_pc1_orth.append(curve_pc1_a)

            # 3) Variant B: PC1-projection-matched curve across phi in [0, 45, 90, 135, 180]
            curve_pc1_b = {}
            set_seed(s + 300)
            for phi in angles:
                n_d = 1 if phi in (0, 180) else 4
                dms = []
                for di in range(n_d):
                    w_b, _ = p28.build_pc1_projection_matched_vector(w0, u_pc1_sub, phi, torch.randn(k))
                    r = eval_vec("pc1_projection_matched_varB", phi, di, w_b, lift(w_b))
                    dms.append(r["delta_m"])
                curve_pc1_b[phi] = round(sum(dms) / len(dms), 4)
            seed_curves_pc1_matched.append(curve_pc1_b)
            flat_r = curve_pc1_b[180] / max(abs(curve_pc1_b[0]), 1e-6)
            pc1_flatness_list.append(flat_r)

            # 4) Out-of-subspace control at 90 deg (M=20 draws -> N=60 total)
            set_seed(s + 400)
            for di in range(m_draws):
                raw_out = torch.randn(basis_b.shape[0])
                proj_out = raw_out - basis_b @ (basis_b.T @ raw_out)
                v_out = p28.unit(proj_out)
                r = eval_vec("out_of_subspace_90", 90, di, None, v_out)
                null_out_subspace_90_abs.append(abs(r["delta_m"]))

            # 5) Shuffled alignment null (M=20 draws -> N=60 total)
            set_seed(s + 500)
            for di in range(m_draws):
                zb_shuf = zb[torch.randperm(zb.shape[0])]
                us, _, vhs = torch.linalg.svd(zb_shuf.T @ za, full_matrices=False)
                w_shuf = p28.unit((us @ vhs) @ va)
                r = eval_vec("shuffled_alignment", 90, di, w_shuf, lift(w_shuf))
                null_shuffled_abs.append(abs(r["delta_m"]))

            # 6) Random orthogonal control in recipient PCA subspace (M=20 draws -> N=60 total)
            set_seed(s + 600)
            for di in range(m_draws):
                w_rand = p28.unit(torch.randn(k))
                r = eval_vec("random_ortho", 90, di, w_rand, lift(w_rand))
                null_random_ortho_abs.append(abs(r["delta_m"]))

            # Generation integrity audit on seed 0
            if s == seeds[0]:
                base_g = eval_generation_integrity(mt, mdl, tok, cfg, lidx, v0_full, 0.0)
                a0 = next(x["alpha"] for x in telemetry_draws if x["seed"] == s and x["regime"] == "procrustes_geodesic" and x["angle_deg"] == 0)
                a180 = next(x["alpha"] for x in telemetry_draws if x["seed"] == s and x["regime"] == "procrustes_geodesic" and x["angle_deg"] == 180)
                g0 = eval_generation_integrity(mt, mdl, tok, cfg, lidx, v0_full, a0)
                g180 = eval_generation_integrity(mt, mdl, tok, cfg, lidx, v180_full, a180)
                gen_audit = {
                    "base": base_g,
                    "angle_0": g0,
                    "angle_180": g180,
                    "max_distinct2_drop": round(max(0.0, base_g["distinct_2"] - g0["distinct_2"], base_g["distinct_2"] - g180["distinct_2"]), 4),
                    "max_neutral_nll_drift": round(max(abs(g0["mean_neutral_nll"] - base_g["mean_neutral_nll"]), abs(g180["mean_neutral_nll"] - base_g["mean_neutral_nll"])), 4),
                }

            print(
                f"  [seed={s}] main={curve_main} | varA(PC1-orth)={curve_pc1_a} | "
                f"varB(PC1-match)={curve_pc1_b} | flat={flat_r:.3f}",
                flush=True,
            )

        mean_curve = {a: round(sum(c[a] for c in seed_curves_main) / len(seeds), 4) for a in angles}
        mean_pc1_a = {a: round(sum(c[a] for c in seed_curves_pc1_orth) / len(seeds), 4) for a in angles}
        mean_pc1_b = {a: round(sum(c[a] for c in seed_curves_pc1_matched) / len(seeds), 4) for a in angles}
        abs_delta0_mean = sum(abs(c[0]) for c in seed_curves_main) / len(seeds)
        mean_flatness = sum(pc1_flatness_list) / len(pc1_flatness_list)

        verdict_obj = p28.classify_geo11c_verdict(
            geom_antisym_cos=max(geom_antisym_cos_list),
            calibration_failed_count=cal_failed,
            seed_curves=seed_curves_main,
            abs_delta0_mean=abs_delta0_mean,
            null_pc1_orth_90_abs=null_pc1_orth_90_abs,
            null_shuffled_abs=null_shuffled_abs,
            null_random_ortho_abs=null_random_ortho_abs,
            pc1_matched_flatness_ratio=mean_flatness,
            distinct2_drop=gen_audit["max_distinct2_drop"],
            neutral_nll_drift=gen_audit["max_neutral_nll_drift"],
            alpha_fwer=0.05,
        )

        cos_grid = [math.cos(math.radians(a)) for a in angles]
        spearman_diag = spearman_corr(cos_grid, [mean_curve[a] for a in angles])

        pair_reports[pkey] = {
            "verdict": verdict_obj["verdict"],
            "verdict_details": verdict_obj,
            "diagnostic_spearman_rho": spearman_diag,
            "geom_antisym_cos_max": round(max(geom_antisym_cos_list), 6),
            "calibration_failed_count": cal_failed,
            "mean_curve_procrustes": {str(k): v for k, v in mean_curve.items()},
            "mean_curve_pc1_orthogonal_varA": {str(k): v for k, v in mean_pc1_a.items()},
            "mean_curve_pc1_projection_matched_varB": {str(k): v for k, v in mean_pc1_b.items()},
            "pc1_matched_flatness_mean": round(mean_flatness, 4),
            "null_summaries_abs_delta_m": {
                "pc1_orth_90_n60": {"median": round(p28.percentile(null_pc1_orth_90_abs, 0.50), 4), "p95": round(p28.percentile(null_pc1_orth_90_abs, 0.95), 4)},
                "out_of_subspace_90_n60": {"median": round(p28.percentile(null_out_subspace_90_abs, 0.50), 4), "p95": round(p28.percentile(null_out_subspace_90_abs, 0.95), 4)},
                "shuffled_align_n60": {"median": round(p28.percentile(null_shuffled_abs, 0.50), 4), "p95": round(p28.percentile(null_shuffled_abs, 0.95), 4)},
                "random_ortho_n60": {"median": round(p28.percentile(null_random_ortho_abs, 0.50), 4), "p95": round(p28.percentile(null_random_ortho_abs, 0.95), 4)},
            },
            "generation_audit": gen_audit,
            "per_seed_curves_main": {str(s): {str(k): v for k, v in c.items()} for s, c in zip(seeds, seed_curves_main)},
            "telemetry_draws": telemetry_draws,
        }

        print(
            f"  ==> [{pkey}] VERDICT = {verdict_obj['verdict']} | reasons={verdict_obj['reasons']} | "
            f"HB_p={verdict_obj['holm_bonferroni']['adjusted_p']} | spearman_diag={spearman_diag} | cal_fail={cal_failed}",
            flush=True,
        )

        del mdl
        gc.collect()

    repo_ver = p28.read_repo_version()
    report = {
        "repo_version": repo_ver,
        "protocol_version": repo_ver,
        "stage": "Stage28A_GEO11c",
        "hypothesis": "HYP-GEO-UNIVERSAL-001",
        "protocol_module_sha256": actual_proto_sha,
        "weights_modified": False,
        "seeds": seeds,
        "draws_per_seed": m_draws,
        "kl_target_nats": kl_target,
        "kl_tolerance_nats": kl_tol,
        "pairs": pair_reports,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Stage 28A Complete [{report['wall_sec']}s] -> {out_p} ===")


if __name__ == "__main__":
    main()
