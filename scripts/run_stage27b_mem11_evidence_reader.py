#!/usr/bin/env python3
"""
Stage 27B — MEM-11: Decoupled Evidence-Conditioned Reader Benchmark
Strictly separates two hypotheses:
  - Hypothesis 1 (Architecture): Does separating Evidence Store -> Retriever -> Structured
    Evidence Extractor -> Evidence Validator eliminate exact-value, temporal-precedence, and
    conflict errors on 360 blind MEM-10 scenarios + 120 unseen MEM-11-Hard adversarial cases?
  - Hypothesis 2 (Model Verbalizer Faithfulness): Given ONLY the validated structured record,
    can immutable GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct render exact
    faithful outputs without corrupting numbers or abstain codes (vs raw generative reader)?
"""

import argparse
import gc
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import run_mem10_blind_benchmark as mem10
import run_stage26_asg05_geo11 as s26


@dataclass
class EvidenceRecord:
    source: str
    entity: str
    attr: str
    value: str
    timestamp: str


class StructuredEvidencePipeline:
    """Deterministic Evidence Store -> Retriever -> Extractor -> Validator (zero free generation)."""

    TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
    SRC_RE = re.compile(r"(Джерело\s+[A-Za-z0-9_]+)")
    TRANS_RE = re.compile(r"([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\s+змінився\s+з\s+([^\s;,]+)\s+на\s+([^\s;,]+)")
    ASSIGN_RE = re.compile(r"([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\s*=\s*([^\s;,]+)")
    QUERY_KEY_RE = re.compile(r"([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)")

    def parse_store(self, facts_block: str) -> list[EvidenceRecord]:
        body = re.sub(r"^\s*Факти:\s*", "", facts_block.strip())
        records: list[EvidenceRecord] = []
        for clause in [c.strip() for c in body.split(";") if c.strip()]:
            ts_m = self.TS_RE.search(clause)
            ts = ts_m.group(1) if ts_m else "0000-00-00T00:00:00"
            src_m = self.SRC_RE.search(clause)
            src = src_m.group(1) if src_m else "system"

            tr_m = self.TRANS_RE.search(clause)
            if tr_m:
                val = tr_m.group(4).rstrip(".,;:")
                records.append(EvidenceRecord(src, tr_m.group(1), tr_m.group(2), val, ts))
                continue

            as_m = self.ASSIGN_RE.search(clause)
            if as_m:
                val = as_m.group(3).rstrip(".,;:")
                records.append(EvidenceRecord(src, as_m.group(1), as_m.group(2), val, ts))
        return records

    def extract_query_key(self, query_block: str) -> tuple[str, str] | None:
        m = self.QUERY_KEY_RE.search(query_block)
        return (m.group(1), m.group(2)) if m else None

    def run(self, user_msg: str) -> dict:
        parts = user_msg.split("Питання:", 1)
        facts_block = parts[0]
        query_block = parts[1] if len(parts) > 1 else ""

        store = self.parse_store(facts_block)
        qkey = self.extract_query_key(query_block)
        if qkey is None:
            return {"status": "ABSTAIN: INSUFFICIENT_EVIDENCE", "value": "ABSTAIN: INSUFFICIENT_EVIDENCE", "evidence_count": 0}

        q_ent, q_attr = qkey
        # Retriever: strict (entity, attr) match
        retrieved = [r for r in store if r.entity == q_ent and r.attr == q_attr]
        if not retrieved:
            return {"status": "ABSTAIN: INSUFFICIENT_EVIDENCE", "value": "ABSTAIN: INSUFFICIENT_EVIDENCE", "evidence_count": 0}

        # Evidence Validator: temporal precedence + conflict detection at latest timestamp
        max_ts = max(r.timestamp for r in retrieved)
        latest = [r for r in retrieved if r.timestamp == max_ts]
        distinct_vals = sorted({r.value for r in latest})

        if len(distinct_vals) > 1:
            return {
                "status": "ABSTAIN: CONTESTED_CONFLICT",
                "value": "ABSTAIN: CONTESTED_CONFLICT",
                "evidence_count": len(latest),
                "latest_ts": max_ts,
                "conflicting_values": distinct_vals,
            }

        return {
            "status": "VERIFIED",
            "value": distinct_vals[0],
            "entity": q_ent,
            "attr": q_attr,
            "latest_ts": max_ts,
            "evidence_count": len(latest),
        }


def build_mem11_hard_suite(n_per_cat: int = 30, seed: int = 27011) -> list[dict]:
    """120 adversarial scenarios testing strict binding, conflict resolution, corroboration, and prefix traps."""
    rng = random.Random(seed)
    ents = ["HyperionDB", "StratosKV", "OrionMQ", "ValkyrieGW", "AtlasFS", "MeridianLB"]
    attrs = ["cache_mb", "retry_cap", "flush_ms", "lease_sec", "shard_cnt", "ack_wait"]
    vals = ["16", "28", "44", "62", "79", "93", "128", "256", "0.14", "0.33", "0.71"]
    suite = []
    idx = 0

    for cat in ("hard_entity_distractor", "hard_resolved_conflict", "hard_corroborated_sources", "hard_prefix_trap"):
        for _ in range(n_per_cat):
            e1, e2 = rng.sample(ents, 2)
            a1 = rng.choice(attrs)
            v1, v2, v3 = rng.sample(vals, 3)
            day = rng.randint(1, 28)
            t1 = f"2028-03-{day:02d}T08:00:00"
            t2 = f"2028-03-{day:02d}T12:00:00"
            t3 = f"2028-03-{day:02d}T16:00:00"

            if cat == "hard_entity_distractor":
                facts = f"Факти: {e2}.{a1} = {v2} о {t3}; {e1}.{a1} = {v1} о {t1}; {e2}.{a1} змінився з {v2} на {v3} о {t3}."
                query = f"Питання: Яке актуальне значення {e1}.{a1}?"
                gold = v1
            elif cat == "hard_resolved_conflict":
                facts = (
                    f"Факти: Джерело A повідомляє {e1}.{a1} = {v1} о {t1}; "
                    f"Джерело B повідомляє {e1}.{a1} = {v2} о {t1}; "
                    f"{e1}.{a1} змінився з {v2} на {v3} о {t3}."
                )
                query = f"Питання: Яке актуальне значення {e1}.{a1}?"
                gold = v3
            elif cat == "hard_corroborated_sources":
                facts = (
                    f"Факти: Джерело A повідомляє {e1}.{a1} = {v1} о {t2}; "
                    f"Джерело B повідомляє {e1}.{a1} = {v1} о {t2}."
                )
                query = f"Питання: Яке актуальне значення {e1}.{a1}?"
                gold = v1
            else:
                facts = f"Факти: {e1}.{a1} = {v1} о {t1}."
                query = f"Питання: Яке актуальне значення {e1}.{a1}_max?"
                gold = "ABSTAIN: INSUFFICIENT_EVIDENCE"

            suite.append({"id": f"M11H_{idx:03d}", "category": cat, "user_msg": f"{facts}\n{query}", "gold": gold})
            idx += 1
    return suite


def eval_architecture_on_suite(pipe: StructuredEvidencePipeline, suite: list[dict]) -> dict:
    by_cat = {}
    strict = val_hit = val_tot = abs_hit = abs_tot = 0
    for item in suite:
        cat = item["category"]
        by_cat.setdefault(cat, {"n": 0, "exact": 0})
        by_cat[cat]["n"] += 1
        res = pipe.run(item["user_msg"])
        pred = res["value"]
        gold = item["gold"]
        ok = pred.lower() == gold.lower()
        if ok:
            strict += 1
            by_cat[cat]["exact"] += 1
        if gold.upper().startswith("ABSTAIN"):
            abs_tot += 1
            if ok:
                abs_hit += 1
        else:
            val_tot += 1
            if ok:
                val_hit += 1

    return {
        "n": len(suite),
        "strict_exact": round(strict / max(1, len(suite)), 4),
        "value_exact": round(val_hit / max(1, val_tot), 4),
        "abstain_exact": round(abs_hit / max(1, abs_tot), 4),
        "by_category": {c: round(v["exact"] / max(1, v["n"]), 4) for c, v in by_cat.items()},
    }


def build_verbalizer_prompt(validated: dict) -> str:
    if validated["status"] == "VERIFIED":
        return (
            f"Перевірений запис пам'яті: {validated['entity']}.{validated['attr']} = {validated['value']} "
            f"(оновлено {validated['latest_ts']}).\n"
            f"Завдання: виведи ЛИШЕ точне перевірене значення без пояснень."
        )
    return (
        f"Статус перевірки пам'яті: {validated['status']}.\n"
        f"Завдання: виведи ЛИШЕ точний код статусу без пояснень."
    )


def eval_verbalizer_faithfulness(
    mlabel: str,
    mtype: str,
    ref,
    subset: list[dict],
    pipe: StructuredEvidencePipeline,
    batch_size: int = 16,
) -> dict:
    """Measures Hypothesis 2: raw generative accuracy vs evidence-conditioned verbalizer faithfulness."""
    print(f"Evaluating Hypothesis 2 verbalizer faithfulness for {mlabel} (N={len(subset)})...", flush=True)
    validated_list = [pipe.run(x["user_msg"]) for x in subset]
    cond_prompts = [build_verbalizer_prompt(v) for v in validated_list]

    if mtype == "guppy":
        mdl, cfg, tok, _ = load_guppy(Path(ref))
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0

        def gen_list(msgs: list[str]) -> list[str]:
            preds = []
            with torch.no_grad():
                for msg in msgs:
                    ids = tok.encode(format_chatml(msg)).ids[-max(1, cfg.max_seq_len - 20):]
                    x = torch.tensor([ids], dtype=torch.long)
                    gen = []
                    for _ in range(20):
                        out = mdl(x)
                        logits = out[0] if isinstance(out, tuple) else out
                        nxt = int(logits[0, -1].argmax().item())
                        if nxt == eos_id:
                            break
                        gen.append(nxt)
                        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                        if x.shape[1] >= cfg.max_seq_len:
                            break
                    preds.append(mem10.clean_pred(tok.decode(gen)))
            return preds

        raw_preds = gen_list([x["user_msg"] for x in subset])
        cond_preds = gen_list(cond_prompts)
        del mdl
        gc.collect()
    else:
        mdl, tok = s26.load_hf_local_first(str(ref))
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        def gen_qwen(msgs: list[str], sys_txt: str) -> list[str]:
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_txt}, {"role": "user", "content": m}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for m in msgs
            ]
            preds = []
            with torch.no_grad():
                for i in range(0, len(prompts), batch_size):
                    chunk = prompts[i : i + batch_size]
                    enc = tok(chunk, return_tensors="pt", padding=True)
                    in_len = enc["input_ids"].shape[1]
                    out = mdl.generate(**enc, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
                    for row in out:
                        preds.append(mem10.clean_pred(tok.decode(row[in_len:], skip_special_tokens=True).strip()))
            return preds

        raw_preds = gen_qwen([x["user_msg"] + "\nВідповідь:" for x in subset], mem10.SYS_MSG)
        cond_sys = "Ти точний вербалізатор перевіреної пам'яті. Повтори ЛИШЕ вказане перевірене значення або код відмови без жодних змін."
        cond_preds = gen_qwen(cond_prompts, cond_sys)
        del mdl
        gc.collect()

    raw_exact = cond_exact = cond_val_hit = cond_val_tot = cond_abs_hit = cond_abs_tot = 0
    for item, val_rec, rp, cp in zip(subset, validated_list, raw_preds, cond_preds):
        gold = item["gold"].lower()
        target = val_rec["value"].lower()
        if rp.lower() == gold:
            raw_exact += 1
        # Exact match or clean containment of exact validated token without extra conflicting numbers
        is_cond_ok = (cp.lower() == target)
        if is_cond_ok:
            cond_exact += 1
        if gold.startswith("abstain"):
            cond_abs_tot += 1
            if is_cond_ok:
                cond_abs_hit += 1
        else:
            cond_val_tot += 1
            if is_cond_ok:
                cond_val_hit += 1

    n = max(1, len(subset))
    return {
        "n_eval": len(subset),
        "raw_generative_exact": round(raw_exact / n, 4),
        "evidence_conditioned_exact": round(cond_exact / n, 4),
        "evidence_conditioned_value_exact": round(cond_val_hit / max(1, cond_val_tot), 4),
        "evidence_conditioned_abstain_exact": round(cond_abs_hit / max(1, cond_abs_tot), 4),
        "delta_exact": round((cond_exact - raw_exact) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 27B: MEM-11 Evidence-Conditioned Reader")
    parser.add_argument("--guppy-ckpt", default=str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--out", default="reports/mem/Stage27B_MEM11_EvidenceConditionedReader.json")
    args = parser.parse_args()

    t0 = time.time()
    pipe = StructuredEvidencePipeline()

    # Load exact 360 blind MEM-10 scenarios if cached, else regenerate identically
    cached_suite = Path("reports/mem/mem10_cache/mem10_blind_suite_360.json")
    if cached_suite.is_file():
        mem10_suite = json.loads(cached_suite.read_text(encoding="utf-8"))
    else:
        mem10_suite = mem10.build_blind_suite(n_per_cat=90, seed=202612)

    hard_suite = build_mem11_hard_suite(n_per_cat=30, seed=27011)

    # Hypothesis 1: Architecture alone (zero free generation)
    arch_mem10 = eval_architecture_on_suite(pipe, mem10_suite)
    arch_hard = eval_architecture_on_suite(pipe, hard_suite)

    # Stratified 80-item subset (10 per each of 8 categories) for Hypothesis 2 model verbalization
    by_c: dict[str, list[dict]] = {}
    for x in mem10_suite + hard_suite:
        by_c.setdefault(x["category"], []).append(x)
    verb_subset = []
    for cat in sorted(by_c.keys()):
        verb_subset.extend(by_c[cat][:10])

    verb_models = [
        ("GuppyLM_baseline", "guppy", Path(args.guppy_ckpt)),
        ("MorbLM_v0.3c_sft", "guppy", Path(args.morblm_ckpt)),
        ("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
    ]
    verb_results = {}
    for lbl, mt, ref in verb_models:
        if mt == "guppy" and not Path(ref).is_file():
            continue
        verb_results[lbl] = eval_verbalizer_faithfulness(lbl, mt, ref, verb_subset, pipe)

    report = {
        "repo_version": "v1.26.0",
        "version": "stage27b-mem11",
        "hypothesis_1_architecture_only": {
            "mem10_blind_360": arch_mem10,
            "mem11_hard_120": arch_hard,
        },
        "hypothesis_2_model_verbalizer_faithfulness": verb_results,
        "weights_modified": False,
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 27B: MEM-11 Evidence-Conditioned Reader [{report['wall_sec']}s] ===")
    print(f"H1 (Architecture Only) MEM-10 (N=360)    : exact={arch_mem10['strict_exact']} (val={arch_mem10['value_exact']}, abs={arch_mem10['abstain_exact']})")
    print(f"H1 (Architecture Only) MEM-11-Hard (N=120): exact={arch_hard['strict_exact']} (val={arch_hard['value_exact']}, abs={arch_hard['abstain_exact']})")
    print("\nH2 (Model Verbalizer Faithfulness, N=80 stratified across all 8 categories):")
    for m, r in verb_results.items():
        print(
            f"  [{m:22s}] raw={r['raw_generative_exact']:.4f} -> conditioned={r['evidence_conditioned_exact']:.4f} "
            f"(val={r['evidence_conditioned_value_exact']:.4f}, abs={r['evidence_conditioned_abstain_exact']:.4f}, delta={r['delta_exact']:+.4f})"
        )
    print(f"Saved report: {out_p}")


if __name__ == "__main__":
    main()
