#!/usr/bin/env python3
"""
Stage 14.4 (PPI-04) — Autonomous Organ Compiler (End-to-End, 2 Functions)
Runs a fully automated pipeline without manual weight engineering for two tasks:
  1. mem10_abstain       (MEM-10 ABSTAIN vs ANSWERABLE)
  2. reasoning_vs_facts  (stage5_reasoning_v1 vs stage2_v1)

Pipeline per function:
  Discover top-K SAE features -> Causal ablation KL check -> Extract standalone organ ->
  Serialize to compact text spec -> Reconstruct from spec (100% SHA-256 match) ->
  Validate on 3 unseen blind seeds (GuppyLM) -> Unsupervised Socket transfer to MorbLM_v0.4b.
"""

import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_fgl01_sae import SparseAutoencoder
from scripts.run_fgl03_causal_steering import compare_logits, run_with_sae_intervention
from scripts.run_mem10_blind_benchmark import build_blind_suite
from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan, fit_organ
from scripts.run_stage14_3_cross_model_transfer import eval_organ, fit_socket
from scripts.train_gor_organ import load_jsonl


def extract_texts_acts(model, texts: list[str], tok, cfg, layer_idx: int) -> tuple[torch.Tensor, list[list[int]]]:
    acts, pids = [], []

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[:, -1, :].detach().float().cpu())

    h_reg = model.blocks[layer_idx].register_forward_hook(hook)
    with torch.no_grad():
        for t in texts:
            ids = tok.encode(format_chatml(t)).ids[-cfg.max_seq_len:]
            pids.append(ids)
            model(torch.tensor([ids], dtype=torch.long))
    h_reg.remove()
    return torch.cat(acts, dim=0), pids


def organ_sha256(organ: ExtractedFeatureOrgan) -> str:
    h = hashlib.sha256()
    for name, tensor in organ.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def compile_spec(task_name: str, feature_ids: list[int], organ: ExtractedFeatureOrgan) -> str:
    """Serializes the compiled organ into a portable text specification."""
    payload = {
        "task": task_name,
        "feature_ids": feature_ids,
        "head_weight": [round(float(v), 6) for v in organ.head.weight.detach().view(-1).tolist()],
        "head_bias": round(float(organ.head.bias.detach().item()), 6),
    }
    return json.dumps(payload, separators=(",", ":"))


def reconstruct_organ_from_spec(spec_str: str, sae: SparseAutoencoder) -> ExtractedFeatureOrgan:
    spec = json.loads(spec_str)
    fids = spec["feature_ids"]
    organ = ExtractedFeatureOrgan(
        sae.b_dec.data, sae.encoder.weight.data[fids], sae.encoder.bias.data[fids]
    )
    with torch.no_grad():
        organ.head.weight.copy_(torch.tensor([spec["head_weight"]], dtype=torch.float32))
        organ.head.bias.copy_(torch.tensor([spec["head_bias"]], dtype=torch.float32))
    organ.eval()
    return organ


def run_compiler_for_task(
    task_name: str,
    tr_texts: list[str], y_tr: torch.Tensor,
    blind_splits: dict[str, tuple[list[str], torch.Tensor]],
    guppy, morb, sae, tok, cfg, layer_idx: int,
) -> dict:
    # 1. Extract train activations on GuppyLM and MorbLM (unsupervised anchor alignment)
    xg_tr, pids_tr = extract_texts_acts(guppy, tr_texts, tok, cfg, layer_idx)
    xm_tr, _ = extract_texts_acts(morb, tr_texts, tok, cfg, layer_idx)

    # 2. Automatic feature discovery (top-5 pos + top-5 neg)
    with torch.no_grad():
        _, z_tr = sae(xg_tr)
        diff = z_tr[y_tr == 1].mean(dim=0) - z_tr[y_tr == 0].mean(dim=0)
        pos_ids = torch.topk(diff, k=5).indices.tolist()
        neg_ids = torch.topk(-diff, k=5).indices.tolist()
        fids = pos_ids + neg_ids
        live_pool = [i for i in torch.where((z_tr > 1e-4).float().mean(dim=0) > 0.05)[0].tolist() if i not in fids]
        ctrl_ids = random.Random(42).sample(live_pool, k=5)

    # 3. Causal check (ablation 0x of pos_ids vs ctrl_ids on positive prompts)
    pos_pids = [p for p, y in zip(pids_tr, y_tr.tolist()) if y == 1][:20]
    base_lg = run_with_sae_intervention(guppy, sae, layer_idx, pos_pids, [], 1.0)
    abl_pos = compare_logits(base_lg, run_with_sae_intervention(guppy, sae, layer_idx, pos_pids, pos_ids, 0.0))
    abl_ctrl = compare_logits(base_lg, run_with_sae_intervention(guppy, sae, layer_idx, pos_pids, ctrl_ids, 0.0))
    causal_ratio = round(abl_pos["kl_div"] / max(abl_ctrl["kl_div"], 1e-8), 2)

    # 4. Extract & fit organ, then quantize head to 6 decimals before hashing so spec round-trip is exact
    organ = ExtractedFeatureOrgan(sae.b_dec.data, sae.encoder.weight.data[fids], sae.encoder.bias.data[fids])
    fit_organ(organ, xg_tr, y_tr, seed=42)
    with torch.no_grad():
        organ.head.weight.copy_(torch.tensor([[round(float(v), 6) for v in organ.head.weight.view(-1).tolist()]]))
        organ.head.bias.copy_(torch.tensor([round(float(organ.head.bias.item()), 6)]))

    sha_orig = organ_sha256(organ)
    spec_str = compile_spec(task_name, fids, organ)
    reconstructed = reconstruct_organ_from_spec(spec_str, sae)
    sha_rec = organ_sha256(reconstructed)
    sha_match = (sha_orig == sha_rec)

    # 5. Unsupervised Socket MorbLM -> GuppyLM
    sock_morb = fit_socket(xm_tr, xg_tr, seed=42)

    # 6. Evaluate reconstructed organ on blind splits (GuppyLM & MorbLM)
    guppy_accs, morb_accs = {}, {}
    for split_name, (bl_texts, y_bl) in blind_splits.items():
        xg_bl, _ = extract_texts_acts(guppy, bl_texts, tok, cfg, layer_idx)
        xm_bl, _ = extract_texts_acts(morb, bl_texts, tok, cfg, layer_idx)
        guppy_accs[split_name] = eval_organ(reconstructed, xg_bl, y_bl)
        with torch.no_grad():
            morb_accs[split_name] = eval_organ(reconstructed, sock_morb(xm_bl), y_bl)

    g_mean = round(statistics.mean(guppy_accs.values()), 4)
    m_mean = round(statistics.mean(morb_accs.values()), 4)
    passed = sha_match and causal_ratio >= 2.0 and g_mean >= 0.85 and m_mean >= 0.80

    return {
        "discovered_feature_ids": fids,
        "causal_ablation_kl_ratio": causal_ratio,
        "spec_bytes": len(spec_str.encode("utf-8")),
        "sha256_match": sha_match,
        "guppy_blind_mean": g_mean,
        "morb_socket_transfer_mean": m_mean,
        "guppy_per_split": guppy_accs,
        "morb_per_split": morb_accs,
        "verdict": "PASS" if passed else "FAIL",
    }


def main() -> None:
    t0 = time.time()
    guppy_p = Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"
    morb_p = Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt"
    sae_p = Path.home() / "CGE_DATA/validated_models/FGL01_sae_guppy_L5_4x.pt"

    guppy, cfg, tok, *_ = load_guppy(str(guppy_p))
    morb, _, _, *_ = load_guppy(str(morb_p))
    for m in (guppy, morb):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    ckpt = torch.load(str(sae_p), map_location="cpu", weights_only=False)
    layer_idx = int(ckpt["layer"])
    sae = SparseAutoencoder(d_model=int(ckpt["d_model"]), expansion=int(ckpt["expansion"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()

    # Task 1: MEM-10 ABSTAIN vs ANSWERABLE
    abstain_cats = {"insufficient_evidence", "contested_conflict"}
    tr1 = build_blind_suite(n_per_cat=20, seed=202601)
    tr1_texts = [it["user_msg"] for it in tr1]
    y1_tr = torch.tensor([1 if it["category"] in abstain_cats else 0 for it in tr1], dtype=torch.long)
    bl1 = {}
    for sd in (202612, 202677, 202699):
        s = build_blind_suite(n_per_cat=15, seed=sd)
        bl1[str(sd)] = ([it["user_msg"] for it in s], torch.tensor([1 if it["category"] in abstain_cats else 0 for it in s], dtype=torch.long))

    res1 = run_compiler_for_task("mem10_abstain", tr1_texts, y1_tr, bl1, guppy, morb, sae, tok, cfg, layer_idx)
    print(f"[mem10_abstain     ] verdict={res1['verdict']} | sha={res1['sha256_match']} | causal={res1['causal_ablation_kl_ratio']}x | guppy={res1['guppy_blind_mean']} | morb={res1['morb_socket_transfer_mean']}")

    # Task 2: stage5_reasoning_v1 vs stage2_v1 (facts)
    r_tr = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage5_reasoning_v1/train.jsonl"))[:40]]
    f_tr = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage2_v1/train.jsonl"))[:40]]
    tr2_texts = r_tr + f_tr
    y2_tr = torch.tensor([1] * len(r_tr) + [0] * len(f_tr), dtype=torch.long)

    r_bl = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage5_reasoning_v1/blind.jsonl"))[:60]]
    f_bl = [r["messages"][1]["content"] for r in load_jsonl(Path("datasets/stage2_v1/blind.jsonl"))[:60]]
    bl2 = {
        "chunk0": (r_bl[0:20] + f_bl[0:20], torch.tensor([1] * 20 + [0] * 20, dtype=torch.long)),
        "chunk1": (r_bl[20:40] + f_bl[20:40], torch.tensor([1] * 20 + [0] * 20, dtype=torch.long)),
        "chunk2": (r_bl[40:60] + f_bl[40:60], torch.tensor([1] * 20 + [0] * 20, dtype=torch.long)),
    }

    res2 = run_compiler_for_task("reasoning_vs_facts", tr2_texts, y2_tr, bl2, guppy, morb, sae, tok, cfg, layer_idx)
    print(f"[reasoning_vs_facts] verdict={res2['verdict']} | sha={res2['sha256_match']} | causal={res2['causal_ablation_kl_ratio']}x | guppy={res2['guppy_blind_mean']} | morb={res2['morb_socket_transfer_mean']}")

    overall = "PASS" if (res1["verdict"] == "PASS" and res2["verdict"] == "PASS") else "FAIL"
    report = {
        "repo_version": "v1.26.0",
        "experiment": "Stage 14.4 (PPI-04) — Autonomous Organ Compiler (End-to-End, 2 Functions)",
        "tasks": {"mem10_abstain": res1, "reasoning_vs_facts": res2},
        "overall_verdict": overall,
        "wall_sec": round(time.time() - t0, 2),
    }
    out = Path("reports/stage14_4_organ_compiler.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Overall Verdict: {overall} | Saved: {out} [{report['wall_sec']}s]")


if __name__ == "__main__":
    main()
