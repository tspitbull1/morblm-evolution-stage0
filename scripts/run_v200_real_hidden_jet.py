#!/usr/bin/env python3
"""
v1.20 — Real Hidden-State JET Probe (Batched Extraction):
Compares 1st-order linear vs low-rank 2nd-order bilinear cross-term (h_q ⊗ h_f),
parameter-matched marginal quadratic control, random-feature control, and permutation control
across real transformer layers of Qwen2.5 and MorbLM.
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


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_labels(rows: list[dict]) -> tuple[list[int], list[str], list[int]]:
    y_dec, attr_keys, y_present = [], [], []
    for r in rows:
        u_msg = r["messages"][1]["content"]
        gold = r["messages"][2]["content"].strip()
        y_dec.append(0 if gold.upper().startswith("ABSTAIN") else 1)

        parts = u_msg.split("Питання:", 1)
        facts_txt = parts[0]
        q_txt = parts[1] if len(parts) > 1 else u_msg

        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)", q_txt)
        if m:
            attr = m.group(2)
        else:
            m2 = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", q_txt)
            attr = m2[-1] if m2 else "unknown"
        attr_keys.append(attr)
        y_present.append(1 if re.search(rf"\b{re.escape(attr)}\b", facts_txt) else 0)
    return y_dec, attr_keys, y_present


def balanced_accuracy_binary(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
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
    wins = 0.0
    for ps in pos_s:
        for ns in neg_s:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos_s) * len(neg_s))


def multiclass_balanced_acc(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int) -> float:
    recalls = []
    for c in range(num_classes):
        mask = (y_true == c)
        if mask.any():
            recalls.append(float((y_pred[mask] == c).float().mean().item()))
    return sum(recalls) / max(1, len(recalls))


def extract_qwen_states(
    model_name: str,
    splits: dict[str, list[dict]],
    batch_size: int = 16,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Batched right-padded extraction returning {split: (Hq [L, N, D], Hf [L, N, D])}."""
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    mdl.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    out_splits = {}
    with torch.no_grad():
        for sname, rows in splits.items():
            encoded_items = []
            for r in rows:
                sys_msg = r["messages"][0]["content"]
                u_msg = r["messages"][1]["content"]
                parts = u_msg.split("Питання:", 1)
                facts_txt = parts[0].strip()
                query_txt = ("Питання:" + parts[1]).strip() if len(parts) > 1 else u_msg.strip()

                msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": u_msg},
                ]
                full_prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prefix_prompt = tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": ""}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                sys_len = max(1, len(tok.encode(prefix_prompt, add_special_tokens=False)) - 2)
                full_ids = tok.encode(full_prompt, add_special_tokens=False)
                q_tok_len = max(1, len(tok.encode(query_txt, add_special_tokens=False)))
                f_tok_len = max(1, len(tok.encode(facts_txt, add_special_tokens=False)))

                user_end = max(sys_len + 2, len(full_ids) - 3)
                q_start = max(sys_len + 1, user_end - q_tok_len)
                f_start = max(sys_len, q_start - f_tok_len)
                encoded_items.append((full_ids, f_start, q_start, user_end))

            hq_list, hf_list = [], []
            for i in range(0, len(encoded_items), batch_size):
                chunk = encoded_items[i : i + batch_size]
                max_len = max(len(x[0]) for x in chunk)
                batch_ids = torch.tensor(
                    [x[0] + [pad_id] * (max_len - len(x[0])) for x in chunk],
                    dtype=torch.long,
                )
                attn_mask = torch.tensor(
                    [[1] * len(x[0]) + [0] * (max_len - len(x[0])) for x in chunk],
                    dtype=torch.long,
                )
                hs = mdl(input_ids=batch_ids, attention_mask=attn_mask, output_hidden_states=True).hidden_states

                for b_idx, (_, f_start, q_start, user_end) in enumerate(chunk):
                    layer_hq, layer_hf = [], []
                    for h in hs:
                        h0 = h[b_idx]
                        hf_vec = h0[f_start:q_start].mean(dim=0) if q_start > f_start else h0[max(0, q_start - 1)]
                        hq_vec = h0[q_start:user_end].mean(dim=0) if user_end > q_start else h0[user_end - 1]
                        layer_hf.append(hf_vec)
                        layer_hq.append(hq_vec)
                    hq_list.append(torch.stack(layer_hq, dim=0))
                    hf_list.append(torch.stack(layer_hf, dim=0))

            out_splits[sname] = (torch.stack(hq_list, dim=1), torch.stack(hf_list, dim=1))
    return out_splits


def extract_morblm_states(ckpt_path: Path, splits: dict[str, list[dict]]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    mdl, cfg, tok, _ = load_guppy(ckpt_path)
    mdl.eval()

    block_list = None
    best_len = 0
    for _, mod in mdl.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len = len(mod)
            block_list = mod
    assert block_list is not None and best_len > 0, "Could not locate transformer blocks in MorbLM"

    captured = []
    handles = []

    def make_hook():
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured.append(t[0].detach())
        return hook

    for blk in block_list:
        handles.append(blk.register_forward_hook(make_hook()))

    out_splits = {}
    try:
        with torch.no_grad():
            for sname, rows in splits.items():
                hq_list, hf_list = [], []
                for r in rows:
                    u_msg = r["messages"][1]["content"]
                    parts = u_msg.split("Питання:", 1)
                    query_txt = ("Питання:" + parts[1]).strip() if len(parts) > 1 else u_msg.strip()

                    p_ids = tok.encode(format_chatml(u_msg)).ids[-cfg.max_seq_len:]
                    q_len = min(max(1, len(tok.encode(query_txt).ids)), max(1, len(p_ids) - 2))
                    q_start = max(1, len(p_ids) - q_len - 2)
                    f_start = 1

                    captured.clear()
                    _ = mdl(torch.tensor([p_ids], dtype=torch.long))

                    layer_hq, layer_hf = [], []
                    for h0 in captured:
                        hf_vec = h0[f_start:q_start].mean(dim=0) if q_start > f_start else h0[0]
                        hq_vec = h0[q_start:-1].mean(dim=0) if h0.shape[0] - 1 > q_start else h0[-1]
                        layer_hf.append(hf_vec)
                        layer_hq.append(hq_vec)
                    hq_list.append(torch.stack(layer_hq, dim=0))
                    hf_list.append(torch.stack(layer_hf, dim=0))
                out_splits[sname] = (torch.stack(hq_list, dim=1), torch.stack(hf_list, dim=1))
    finally:
        for h in handles:
            h.remove()

    return out_splits


class JetProbe(nn.Module):
    def __init__(self, d_in: int, num_classes: int, mode: str, rank: int = 32):
        super().__init__()
        self.mode = mode
        self.linear = nn.Linear(2 * d_in, num_classes)
        if mode in ("2nd_order_bilinear", "marginal_quadratic_control", "random_matched_control", "permutation_control"):
            self.u_proj = nn.Linear(d_in, rank, bias=False)
            self.v_proj = nn.Linear(d_in, rank, bias=False)
            self.inter_head = nn.Linear(rank, num_classes, bias=False)
            nn.init.normal_(self.u_proj.weight, std=1.0 / math.sqrt(d_in))
            nn.init.normal_(self.v_proj.weight, std=1.0 / math.sqrt(d_in))
            nn.init.zeros_(self.inter_head.weight)

    def forward(self, hq: torch.Tensor, hf: torch.Tensor) -> torch.Tensor:
        base = self.linear(torch.cat([hq, hf], dim=-1))
        if self.mode == "1st_order_linear":
            return base
        u = self.u_proj(hq)
        v = self.v_proj(hf)
        if self.mode == "marginal_quadratic_control":
            quad = (u * u) + (v * v)
            return base + self.inter_head(quad)
        cross = u * v
        return base + self.inter_head(cross)


def standardize(tr: torch.Tensor, va: torch.Tensor, ho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = tr.mean(dim=0, keepdim=True)
    std = tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    return (tr - mean) / std, (va - mean) / std, (ho - mean) / std


def fit_and_eval_probe(
    mode: str,
    hq_tr: torch.Tensor,
    hf_tr: torch.Tensor,
    y_tr: torch.Tensor,
    hq_va: torch.Tensor,
    hf_va: torch.Tensor,
    y_va: torch.Tensor,
    hq_ho: torch.Tensor,
    hf_ho: torch.Tensor,
    y_ho: torch.Tensor,
    num_classes: int,
    rank: int = 32,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    if mode == "random_matched_control":
        hq_tr = torch.randn_like(hq_tr)
        hf_tr = torch.randn_like(hf_tr)
        hq_va = torch.randn_like(hq_va)
        hf_va = torch.randn_like(hf_va)
        hq_ho = torch.randn_like(hq_ho)
        hf_ho = torch.randn_like(hf_ho)

    hq_tr, hq_va, hq_ho = standardize(hq_tr, hq_va, hq_ho)
    hf_tr, hf_va, hf_ho = standardize(hf_tr, hf_va, hf_ho)

    if mode == "permutation_control":
        perm_y = torch.randperm(y_tr.shape[0])
        perm_f = torch.randperm(hf_tr.shape[0])
        y_tr = y_tr[perm_y]
        hf_tr = hf_tr[perm_f]

    d_in = hq_tr.shape[1]
    best_val_score = -1.0
    best_ho_metrics = {}

    for wd in (1e-2, 1e-1, 5e-1):
        set_seed(seed)
        probe = JetProbe(d_in=d_in, num_classes=num_classes, mode=mode, rank=rank)
        opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=wd)

        counts = torch.bincount(y_tr, minlength=num_classes).float().clamp_min(1.0)
        weights = (counts.sum() / (num_classes * counts))
        criterion = nn.CrossEntropyLoss(weight=weights)

        probe.train()
        for _ in range(140):
            opt.zero_grad()
            logits = probe(hq_tr, hf_tr)
            loss = criterion(logits, y_tr)
            loss.backward()
            opt.step()

        probe.eval()
        with torch.no_grad():
            va_logits = probe(hq_va, hf_va)
            ho_logits = probe(hq_ho, hf_ho)
            va_pred = va_logits.argmax(dim=-1)
            ho_pred = ho_logits.argmax(dim=-1)

            if num_classes == 2:
                va_bal = balanced_accuracy_binary(y_va, va_pred)
                ho_bal = balanced_accuracy_binary(y_ho, ho_pred)
                ho_probs = torch.softmax(ho_logits, dim=-1)[:, 1]
                ho_auc = binary_auroc(y_ho, ho_probs)
                ho_raw = float((ho_pred == y_ho).float().mean().item())
                cand = {
                    "val_bal_acc": round(va_bal, 4),
                    "heldout_bal_acc": round(ho_bal, 4),
                    "heldout_auroc": round(ho_auc, 4),
                    "heldout_raw_acc": round(ho_raw, 4),
                    "weight_decay": wd,
                }
            else:
                va_bal = multiclass_balanced_acc(y_va, va_pred, num_classes)
                ho_bal = multiclass_balanced_acc(y_ho, ho_pred, num_classes)
                ho_raw = float((ho_pred == y_ho).float().mean().item())
                cand = {
                    "val_bal_acc": round(va_bal, 4),
                    "heldout_bal_acc": round(ho_bal, 4),
                    "heldout_raw_acc": round(ho_raw, 4),
                    "weight_decay": wd,
                }

        if va_bal > best_val_score:
            best_val_score = va_bal
            best_ho_metrics = cand

    return best_ho_metrics


def analyze_model(
    model_label: str,
    states: dict[str, tuple[torch.Tensor, torch.Tensor]],
    labels: dict[str, tuple[list[int], list[str], list[int]]],
    rank: int = 32,
) -> dict:
    hq_tr_all, hf_tr_all = states["train"]
    hq_va_all, hf_va_all = states["validation"]
    hq_ho_all, hf_ho_all = states["heldout"]
    num_layers = hq_tr_all.shape[0]

    ydec_tr, attr_tr, ypres_tr = labels["train"]
    ydec_va, attr_va, ypres_va = labels["validation"]
    ydec_ho, attr_ho, ypres_ho = labels["heldout"]

    shared_attrs = sorted(set(attr_tr) & set(attr_va) & set(attr_ho))
    if len(shared_attrs) >= 4:
        slot_task_name = f"shared_attribute_id ({len(shared_attrs)} classes)"
        a2i = {a: i for i, a in enumerate(shared_attrs)}
        tr_idx = [i for i, a in enumerate(attr_tr) if a in a2i]
        va_idx = [i for i, a in enumerate(attr_va) if a in a2i]
        ho_idx = [i for i, a in enumerate(attr_ho) if a in a2i]
        yslot_tr = torch.tensor([a2i[attr_tr[i]] for i in tr_idx], dtype=torch.long)
        yslot_va = torch.tensor([a2i[attr_va[i]] for i in va_idx], dtype=torch.long)
        yslot_ho = torch.tensor([a2i[attr_ho[i]] for i in ho_idx], dtype=torch.long)
        slot_num_classes = len(shared_attrs)
    else:
        slot_task_name = "in_context_slot_binding (binary)"
        tr_idx = list(range(len(ypres_tr)))
        va_idx = list(range(len(ypres_va)))
        ho_idx = list(range(len(ypres_ho)))
        yslot_tr = torch.tensor(ypres_tr, dtype=torch.long)
        yslot_va = torch.tensor(ypres_va, dtype=torch.long)
        yslot_ho = torch.tensor(ypres_ho, dtype=torch.long)
        slot_num_classes = 2

    modes = [
        "1st_order_linear",
        "2nd_order_bilinear",
        "marginal_quadratic_control",
        "random_matched_control",
        "permutation_control",
    ]

    layer_indices = sorted(set(list(range(0, num_layers, 2)) + [num_layers - 1]))
    per_layer = []

    for l_idx in layer_indices:
        dec_res = {}
        slot_res = {}
        for m in modes:
            dec_res[m] = fit_and_eval_probe(
                m,
                hq_tr_all[l_idx], hf_tr_all[l_idx], torch.tensor(ydec_tr, dtype=torch.long),
                hq_va_all[l_idx], hf_va_all[l_idx], torch.tensor(ydec_va, dtype=torch.long),
                hq_ho_all[l_idx], hf_ho_all[l_idx], torch.tensor(ydec_ho, dtype=torch.long),
                num_classes=2, rank=rank, seed=42 + l_idx,
            )
            slot_res[m] = fit_and_eval_probe(
                m,
                hq_tr_all[l_idx][tr_idx], hf_tr_all[l_idx][tr_idx], yslot_tr,
                hq_va_all[l_idx][va_idx], hf_va_all[l_idx][va_idx], yslot_va,
                hq_ho_all[l_idx][ho_idx], hf_ho_all[l_idx][ho_idx], yslot_ho,
                num_classes=slot_num_classes, rank=rank, seed=142 + l_idx,
            )
        per_layer.append({
            "layer": l_idx,
            "decision_value_vs_abstain": dec_res,
            "slot_binding": slot_res,
        })

    best_dec_layer = max(per_layer, key=lambda x: x["decision_value_vs_abstain"]["2nd_order_bilinear"]["val_bal_acc"])
    best_slot_layer = max(per_layer, key=lambda x: x["slot_binding"]["2nd_order_bilinear"]["val_bal_acc"])

    return {
        "model": model_label,
        "num_layers_total": num_layers,
        "hidden_dim": int(hq_tr_all.shape[-1]),
        "rank": rank,
        "slot_task": slot_task_name,
        "best_decision_layer": best_dec_layer["layer"],
        "best_decision_summary": best_dec_layer["decision_value_vs_abstain"],
        "best_slot_layer": best_slot_layer["layer"],
        "best_slot_summary": best_slot_layer["slot_binding"],
        "layers": per_layer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.20 Real Hidden-State JET Probe")
    parser.add_argument("--corpus-dir", default="data/mem_corpus_v1_14_0")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--max-train", type=int, default=240)
    parser.add_argument("--max-eval", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--out", default="reports/jet/Stage20_JET200_RealHiddenStates.json")
    args = parser.parse_args()

    t0 = time.time()
    cdir = Path(args.corpus_dir)
    splits = {
        "train": load_jsonl(cdir / "train.jsonl")[:args.max_train],
        "validation": load_jsonl(cdir / "validation.jsonl")[:args.max_eval],
        "heldout": load_jsonl(cdir / "heldout.jsonl")[:args.max_eval],
    }
    labels = {k: parse_labels(v) for k, v in splits.items()}

    qwen_short = args.qwen_model.split("/")[-1]
    report = {
        "version": "v1.20.0",
        "corpus": str(cdir),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "rank": args.rank,
        "models": {},
    }

    print(f"Extracting hidden states for {args.qwen_model} (batch_size={args.batch_size})...")
    q_states = extract_qwen_states(args.qwen_model, splits, batch_size=args.batch_size)
    print(f"Probing {qwen_short} layers...")
    report["models"][qwen_short] = analyze_model(qwen_short, q_states, labels, rank=args.rank)

    if args.morblm_ckpt.strip():
        m_ckpt = Path(args.morblm_ckpt.strip())
        if m_ckpt.is_file():
            print(f"Extracting hidden states for {m_ckpt.name}...")
            m_states = extract_morblm_states(m_ckpt, splits)
            print(f"Probing {m_ckpt.name} layers...")
            report["models"]["MorbLM_v0.3c_sft"] = analyze_model("MorbLM_v0.3c_sft", m_states, labels, rank=args.rank)

    report["wall_sec"] = round(time.time() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== v1.20 Real Hidden-State JET Summary [{report['wall_sec']}s] ===")
    for mname, mres in report["models"].items():
        dl = mres["best_decision_layer"]
        ds = mres["best_decision_summary"]
        sl = mres["best_slot_layer"]
        ss = mres["best_slot_summary"]
        print(f"\n[{mname}] (hidden_dim={mres['hidden_dim']}, rank={mres['rank']})")
        print(f"  1) Decision VALUE vs ABSTAIN (best layer={dl}) — Heldout Balanced Acc / AUROC:")
        for k in ("1st_order_linear", "2nd_order_bilinear", "marginal_quadratic_control", "random_matched_control", "permutation_control"):
            print(f"     {k:28s}: bal_acc={ds[k]['heldout_bal_acc']:.4f} | auroc={ds[k]['heldout_auroc']:.4f}")
        print(f"  2) Slot Binding [{mres['slot_task']}] (best layer={sl}) — Heldout Balanced Acc:")
        for k in ("1st_order_linear", "2nd_order_bilinear", "marginal_quadratic_control", "random_matched_control", "permutation_control"):
            print(f"     {k:28s}: bal_acc={ss[k]['heldout_bal_acc']:.4f}")

    print(f"\nReport saved to: {out_p}")


if __name__ == "__main__":
    main()
