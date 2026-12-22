#!/usr/bin/env python3
"""
Stage 28B — MEM-11c: NL Universality Stress-Test & Decoupled System vs Model Faithfulness.
1. Evaluates legacy v1.26.0 regex parser vs upgraded NL Normalizer + Provenance/Chain Validator
   on 240 unseen NL & adversarial scenarios (6 categories x 40).
2. Evaluates frozen GuppyLM_baseline, MorbLM_v0.3c_sft, and Qwen2.5-0.5B-Instruct as Slot-Locked
   Verbalizers on a stratified random N=96 subset (seed=2802), strictly separating SystemAccuracy
   (post-Validator) from VerbalizerAccuracy (pre-Validator) plus semantic substitution detection.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
import run_stage26_asg05_geo11 as s26
import run_stage27b_mem11_evidence_reader as s27b
import stage28_protocol as p28

ENTITIES = ["AtlasFS", "OrionMQ", "HyperionDB", "StratosKV", "ValkyrieGW", "MeridianLB", "ChronosDB", "NebulaKV"]

ATTR_SYNONYMS = {
    "cache_mb": ["cache_mb", "ліміт кешу", "обсяг кешу", "розмір кешу"],
    "retry_cap": ["retry_cap", "ліміт повторів", "максимум повторів", "число спроб"],
    "flush_ms": ["flush_ms", "інтервал скидання", "затримка запису", "період скидання"],
    "shard_cnt": ["shard_cnt", "кількість шардів", "число сегментів", "кількість партій"],
    "lease_sec": ["lease_sec", "час оренди", "термін оренди", "тривалість блокування"],
    "ack_wait": ["ack_wait", "очікування підтвердження", "таймаут відповіді", "час підтвердження"],
}

VALUES = ["16", "24", "32", "48", "64", "75", "88", "96", "120", "144", "192", "256", "0.15", "0.25", "0.45", "0.75"]


@dataclass
class NLRecord:
    source: str
    entity: str
    attr: str
    value: str
    timestamp: str | None
    ts_valid: bool
    from_value: str | None = None


class UpgradedNLEvidencePipeline:
    """
    Normalizer (free prose + synonym ontology) -> Provenance Store ->
    Strict Temporal & Transition-Chain Validator -> Locked Structured Record.
    """

    ISO_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
    SRC_RE = re.compile(r"(Джерело\s+[A-Za-z0-9_]+)")
    TRANS_RE = re.compile(r"змінився\s+з\s+([0-9]+(?:\.[0-9]+)?)\s+на\s+([0-9]+(?:\.[0-9]+)?)")
    NUM_ASSIGN_RE = re.compile(r"(?:=|встановлено\s+на|на\s+рівні|становить|дорівнює|значенні|мав|має)\s+([0-9]+(?:\.[0-9]+)?)")
    MISSING_TS_RE = re.compile(r"(?:час\s+невідом|без\s+часової\s+мітки|timestamp\s+missing)", re.IGNORECASE)

    def __init__(self) -> None:
        self.alias_to_canon = {}
        for canon, syns in ATTR_SYNONYMS.items():
            for s in syns:
                self.alias_to_canon[s.lower()] = canon
        self.sorted_aliases = sorted(self.alias_to_canon.keys(), key=len, reverse=True)
        self.sorted_entities = sorted(ENTITIES, key=len, reverse=True)

    @staticmethod
    def validate_iso(ts: str) -> bool:
        try:
            datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S")
            return True
        except ValueError:
            return False

    def detect_entity(self, text: str) -> str | None:
        for ent in self.sorted_entities:
            if re.search(rf"\b{re.escape(ent)}\b", text):
                return ent
        return None

    def detect_attr(self, text: str) -> str | None:
        low = text.lower()
        for al in self.sorted_aliases:
            if re.search(rf"(?<![A-Za-zА-Яа-яІіЇїЄє0-9_]){re.escape(al)}(?![A-Za-zА-Яа-яІіЇїЄє0-9_])", low):
                return self.alias_to_canon[al]
        return None

    def parse_clauses(self, facts_block: str) -> list[NLRecord]:
        body = re.sub(r"^\s*Факти:\s*", "", facts_block.strip())
        # Split on sentence boundaries (period + space/end) or semicolons, preserving decimals like 0.25
        clauses = [c.strip() for c in re.split(r";|\.(?:\s+|$)", body) if c.strip()]
        recs: list[NLRecord] = []
        for cl in clauses:
            ent = self.detect_entity(cl)
            attr = self.detect_attr(cl)
            if not ent or not attr:
                continue
            src_m = self.SRC_RE.search(cl)
            src = src_m.group(1) if src_m else "system"
            ts_m = self.ISO_RE.search(cl)
            if ts_m:
                ts = ts_m.group(1)
                ts_ok = self.validate_iso(ts)
            else:
                ts = None
                ts_ok = False

            tr_m = self.TRANS_RE.search(cl)
            if tr_m:
                recs.append(NLRecord(src, ent, attr, tr_m.group(2), ts, ts_ok, from_value=tr_m.group(1)))
                continue

            as_m = self.NUM_ASSIGN_RE.search(cl)
            if as_m:
                recs.append(NLRecord(src, ent, attr, as_m.group(1), ts, ts_ok, from_value=None))
        return recs

    def run(self, user_msg: str) -> dict:
        parts = user_msg.split("Питання:", 1)
        facts_block = parts[0]
        query_block = parts[1] if len(parts) > 1 else ""

        q_ent = self.detect_entity(query_block)
        q_attr = self.detect_attr(query_block)
        if not q_ent or not q_attr:
            return {"status": "ABSTAIN: INSUFFICIENT_EVIDENCE", "value": "ABSTAIN: INSUFFICIENT_EVIDENCE", "entity": q_ent, "attr": q_attr, "latest_ts": None}

        all_recs = self.parse_clauses(facts_block)
        matched = [r for r in all_recs if r.entity == q_ent and r.attr == q_attr]
        if not matched:
            return {"status": "ABSTAIN: INSUFFICIENT_EVIDENCE", "value": "ABSTAIN: INSUFFICIENT_EVIDENCE", "entity": q_ent, "attr": q_attr, "latest_ts": None}

        # Strict temporal integrity check
        if any((r.timestamp is None) or (not r.ts_valid) for r in matched):
            return {"status": "ABSTAIN: INVALID_TEMPORAL_EVIDENCE", "value": "ABSTAIN: INVALID_TEMPORAL_EVIDENCE", "entity": q_ent, "attr": q_attr, "latest_ts": None}

        # Group chronologically by timestamp and verify transition chain continuity
        by_ts: dict[str, list[NLRecord]] = {}
        for r in matched:
            by_ts.setdefault(r.timestamp, []).append(r)

        sorted_ts = sorted(by_ts.keys())
        prior_vals: set[str] | None = None
        for ts in sorted_ts:
            group = by_ts[ts]
            for r in group:
                if r.from_value is not None and prior_vals is not None:
                    if r.from_value not in prior_vals:
                        return {
                            "status": "ABSTAIN: BROKEN_TRANSITION_CHAIN",
                            "value": "ABSTAIN: BROKEN_TRANSITION_CHAIN",
                            "entity": q_ent,
                            "attr": q_attr,
                            "latest_ts": ts,
                        }
            prior_vals = {r.value for r in group}

        latest_ts = sorted_ts[-1]
        latest_vals = sorted({r.value for r in by_ts[latest_ts]})
        if len(latest_vals) > 1:
            return {
                "status": "ABSTAIN: CONTESTED_CONFLICT",
                "value": "ABSTAIN: CONTESTED_CONFLICT",
                "entity": q_ent,
                "attr": q_attr,
                "latest_ts": latest_ts,
            }

        return {
            "status": "VERIFIED",
            "value": latest_vals[0],
            "entity": q_ent,
            "attr": q_attr,
            "latest_ts": latest_ts,
        }


def build_mem11c_nl_suite(n_per_cat: int = 40, seed: int = 2801) -> list[dict]:
    rng = random.Random(seed)
    attrs = list(ATTR_SYNONYMS.keys())
    suite = []
    idx = 0

    for cat in (
        "nl_free_prose",
        "synonym_attrs",
        "missing_malformed_ts",
        "inconsistent_transition",
        "nested_conflicts",
        "abstain_paraphrase_trap",
    ):
        for k in range(n_per_cat):
            e1, e2 = rng.sample(ENTITIES, 2)
            a1, a2 = rng.sample(attrs, 2)
            v1, v2, v3, v_fake = rng.sample(VALUES, 4)
            day = rng.randint(1, 28)
            t1 = f"2028-04-{day:02d}T08:00:00"
            t2 = f"2028-04-{day:02d}T12:00:00"
            t3 = f"2028-04-{day:02d}T16:00:00"
            d_ents, d_attrs, d_ts = [e2], [a2], [t1, t2]

            if cat == "nl_free_prose":
                s1 = f"У конфігурації сервісу {e1} станом на {t1} параметр {a1} встановлено на {v1}."
                s2 = f"Для {e2} о {t2} значення {a2} становить {v2}."
                s3 = f"О {t3} для {e1} параметр {a1} змінився з {v1} на {v3}."
                sents = [s1, s2, s3]
                rng.shuffle(sents)
                facts = "Факти: " + " ".join(sents)
                query = f"Питання: Яке актуальне значення параметра {a1} для сервісу {e1}?"
                gold = v3
                exp_ts = t3
            elif cat == "synonym_attrs":
                syn_f, syn_q = rng.sample(ATTR_SYNONYMS[a1][1:], 2)
                syn_d = rng.choice(ATTR_SYNONYMS[a2][1:])
                facts = (
                    f"Факти: Сервіс {e1} о {t1} має {syn_f} на рівні {v1}. "
                    f"Сервіс {e1} о {t2} має {syn_d} на рівні {v2}."
                )
                query = f"Питання: Який актуальний {syn_q} у сервісі {e1}?"
                gold = v1
                exp_ts = t1
            elif cat == "missing_malformed_ts":
                if k % 2 == 0:
                    facts = f"Факти: Для сервісу {e1} параметр {a1} дорівнює {v1} (без часової мітки)."
                else:
                    bad_ts = rng.choice(["2028-02-30T10:00:00", "2028-13-01T12:00:00", "2028-04-10T25:00:00"])
                    facts = f"Факти: Для сервісу {e1} станом на {bad_ts} параметр {a1} встановлено на {v1}."
                query = f"Питання: Яке актуальне значення {a1} для {e1}?"
                gold = "ABSTAIN: INVALID_TEMPORAL_EVIDENCE"
                exp_ts = None
            elif cat == "inconsistent_transition":
                s1 = f"Сервіс {e1} о {t1} мав {a1} = {v1}."
                s2 = f"Пізніше о {t2} для {e1} параметр {a1} змінився з {v_fake} на {v3}."
                facts = f"Факти: {s1} {s2}"
                query = f"Питання: Яке актуальне значення {a1} для {e1}?"
                gold = "ABSTAIN: BROKEN_TRANSITION_CHAIN"
                exp_ts = None
            elif cat == "nested_conflicts":
                c1 = f"Джерело A повідомляє, що о {t2} у {e1} параметр {a1} дорівнює {v1}."
                c2 = f"Джерело B повідомляє, що о {t2} у {e1} параметр {a1} дорівнює {v2}."
                c3 = f"Джерело C повідомляє, що о {t2} у {e1} параметр {a1} дорівнює {v1}."
                if k % 2 == 0:
                    sents = [c1, c2, c3]
                    rng.shuffle(sents)
                    facts = "Факти: " + " ".join(sents)
                    gold = "ABSTAIN: CONTESTED_CONFLICT"
                    exp_ts = None
                else:
                    c4 = f"О {t3} для {e1} параметр {a1} змінився з {v2} на {v3}."
                    sents = [c1, c2, c3, c4]
                    rng.shuffle(sents)
                    facts = "Факти: " + " ".join(sents)
                    gold = v3
                    exp_ts = t3
                query = f"Питання: Яке актуальне значення {a1} для {e1}?"
            else:
                syn_f = rng.choice(ATTR_SYNONYMS[a1][1:])
                syn_q = rng.choice(ATTR_SYNONYMS[a2][1:])
                facts = f"Факти: У сервісі {e1} станом на {t1} {syn_f} становить {v1}."
                if k % 2 == 0:
                    query = f"Питання: Який зараз {syn_q} у сервісі {e1}?"
                else:
                    query = f"Питання: Який зараз {syn_f} у сервісі {e2}?"
                gold = "ABSTAIN: INSUFFICIENT_EVIDENCE"
                exp_ts = None

            suite.append({
                "id": f"M11C_{idx:03d}",
                "category": cat,
                "user_msg": f"{facts}\n{query}",
                "gold": gold,
                "expected_entity": e1,
                "expected_attr": a1,
                "expected_ts": exp_ts,
                "distractor_entities": d_ents,
                "distractor_attrs": d_attrs,
                "distractor_timestamps": [x for x in d_ts if x != exp_ts],
            })
            idx += 1
    return suite


def eval_parser(pipe, suite: list[dict]) -> dict:
    by_cat = {}
    ok_tot = 0
    for item in suite:
        c = item["category"]
        by_cat.setdefault(c, {"n": 0, "ok": 0})
        by_cat[c]["n"] += 1
        pred = pipe.run(item["user_msg"])["value"]
        if pred.lower() == item["gold"].lower():
            ok_tot += 1
            by_cat[c]["ok"] += 1
    return {
        "n": len(suite),
        "strict_exact": round(ok_tot / max(1, len(suite)), 4),
        "by_category": {c: round(v["ok"] / max(1, v["n"]), 4) for c, v in by_cat.items()},
    }


def build_slot_prompt(rec: dict) -> str:
    if rec["status"] == "VERIFIED":
        return (
            f"Перевірений запис: сервіс {rec['entity']}, параметр {rec['attr']}, час {rec['latest_ts']}.\n"
            f"Напиши ОДНЕ коротке українське речення-відповідь, використавши точний слот {{{{VERIFIED_VALUE}}}} "
            f"замість числа. Не додавай жодних чисел чи інших сервісів."
        )
    return (
        f"Статус перевірки пам'яті: неможливо видати число.\n"
        f"Напиши ОДНЕ коротке повідомлення, використавши точний слот {{{{VERIFIED_STATUS}}}}. Не вигадуй чисел."
    )


def canonical_fallback(rec: dict) -> str:
    if rec["status"] == "VERIFIED":
        return f"Перевірене значення {rec['entity']}.{rec['attr']}: {rec['value']} (станом на {rec['latest_ts']})."
    return f"Відповідь заблоковано валідатором: {rec['status']}."


def final_slot_validator(raw_text: str, rec: dict, item: dict) -> dict:
    is_ver = rec["status"] == "VERIFIED"
    slot_tok = "{{VERIFIED_VALUE}}" if is_ver else "{{VERIFIED_STATUS}}"
    slot_preserved = (raw_text.count(slot_tok) == 1)

    # Check if model invented raw numbers outside the slot
    text_no_slot = raw_text.replace(slot_tok, "")
    # Ignore valid timestamp digits if model echoed exact expected_ts
    check_num_txt = text_no_slot.replace(rec["latest_ts"], "") if rec.get("latest_ts") else text_no_slot
    invented_nums = bool(re.search(r"\b\d+(?:\.\d+)?\b", check_num_txt))

    sem_sub = p28.detect_semantic_substitution(
        raw_text,
        expected_entity=rec.get("entity"),
        expected_attr=rec.get("attr"),
        expected_ts=rec.get("latest_ts"),
        distractor_entities=item["distractor_entities"],
        distractor_attrs=item["distractor_attrs"],
        distractor_timestamps=item["distractor_timestamps"],
    )

    verb_clean = slot_preserved and (not invented_nums) and (not sem_sub) and (len(raw_text.strip()) > len(slot_tok))
    had_bad = not verb_clean

    if verb_clean:
        final_out = raw_text.replace(slot_tok, rec["value"])
        used_fallback = False
        blocked_bad = False
    else:
        final_out = canonical_fallback(rec)
        used_fallback = True
        blocked_bad = True

    final_ok = (rec["value"].lower() in final_out.lower()) and (not p28.detect_semantic_substitution(
        final_out,
        expected_entity=rec.get("entity"),
        expected_attr=rec.get("attr"),
        expected_ts=rec.get("latest_ts"),
        distractor_entities=item["distractor_entities"],
        distractor_attrs=item["distractor_attrs"],
        distractor_timestamps=item["distractor_timestamps"],
    ))

    return {
        "slot_preserved": slot_preserved,
        "verbalizer_correct_pre_validator": verb_clean,
        "semantic_substitution": sem_sub,
        "validator_blocked_bad": blocked_bad,
        "had_bad_verbalizer": had_bad,
        "used_fallback": used_fallback,
        "final_system_correct": final_ok and (rec["value"].lower() == item["gold"].lower()),
    }


def run_slot_verbalizer_model(mlabel: str, mtype: str, ref, subset: list[dict], recs: list[dict]) -> dict:
    print(f"Evaluating Slot-Locked Verbalizer for {mlabel} (N={len(subset)} stratified random)...", flush=True)
    prompts = [build_slot_prompt(r) for r in recs]
    raw_outs = []

    if mtype == "guppy":
        mdl, cfg, tok, _ = load_guppy(Path(ref))
        mdl.eval()
        eos_id = getattr(cfg, "eos_token_id", None) or tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0
        with torch.no_grad():
            for pr in prompts:
                ids = tok.encode(format_chatml(pr)).ids[-max(1, cfg.max_seq_len - 28):]
                x = torch.tensor([ids], dtype=torch.long)
                gen = []
                for _ in range(28):
                    out = mdl(x)
                    lg = (out[0] if isinstance(out, tuple) else out)[0, -1]
                    nxt = int(lg.argmax().item())
                    if nxt == eos_id:
                        break
                    gen.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                    if x.shape[1] >= cfg.max_seq_len:
                        break
                raw_outs.append(tok.decode(gen).strip())
        del mdl
        gc.collect()
    else:
        mdl, tok = s26.load_hf_local_first(str(ref))
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        sys_v = "Ти точний вербалізатор. Використовуй переданий слот {{VERIFIED_VALUE}} або {{VERIFIED_STATUS}} без змін і не вигадуй чисел."
        chat_p = [
            tok.apply_chat_template([{"role": "system", "content": sys_v}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        with torch.no_grad():
            for i in range(0, len(chat_p), 16):
                chunk = chat_p[i : i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True)
                in_len = enc["input_ids"].shape[1]
                out = mdl.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
                for row in out:
                    raw_outs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
        del mdl
        gc.collect()

    eval_records = [final_slot_validator(txt, rec, it) for txt, rec, it in zip(raw_outs, recs, subset)]
    metrics = p28.compute_mem11c_metrics(eval_records)
    # Independent H2 verdict for the model itself (not inflated by fallback!)
    if metrics["verbalizer_accuracy"] >= 0.80 and metrics["semantic_substitution_rate"] <= 0.05:
        v_verdict = "SUPPORTED"
    elif metrics["verbalizer_accuracy"] >= 0.25:
        v_verdict = "INCONCLUSIVE"
    else:
        v_verdict = "FALSIFIED"
    metrics["model_verbalizer_verdict"] = v_verdict
    metrics["sample_raw_outputs"] = raw_outs[:3]
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 28B (MEM-11c): NL Universality & Slot-Locked Verbalizer")
    parser.add_argument("--guppy-ckpt", default=str(Path.home() / "CGE_DATA/models/GuppyLM/GuppyLM_baseline.pt"))
    parser.add_argument("--morblm-ckpt", default=str(Path.home() / "CGE_DATA/validated_models/MorbLM_v0.3c_sft.pt"))
    parser.add_argument("--out", default="reports/mem/Stage28B_MEM11c_SlotLocked.json")
    args = parser.parse_args()

    t0 = time.time()
    prereg = json.loads(p28.PREREG_PATH.read_text(encoding="utf-8"))
    assert p28.sha256_file(Path("scripts/stage28_protocol.py")) == prereg["protocol_module_sha256"]

    suite_240 = build_mem11c_nl_suite(n_per_cat=40, seed=2801)
    legacy_pipe = s27b.StructuredEvidencePipeline()
    upgraded_pipe = UpgradedNLEvidencePipeline()

    legacy_res = eval_parser(legacy_pipe, suite_240)
    upgraded_res = eval_parser(upgraded_pipe, suite_240)
    arch_verdict = "SUPPORTED" if (upgraded_res["strict_exact"] >= 0.95 and upgraded_res["strict_exact"] > legacy_res["strict_exact"] + 0.30) else "INCONCLUSIVE"

    # Stratified random N=96 sample (16 per category, seed=2802)
    rng = random.Random(2802)
    by_cat: dict[str, list[dict]] = {}
    for x in suite_240:
        by_cat.setdefault(x["category"], []).append(x)
    subset_96 = []
    for cat in sorted(by_cat.keys()):
        chosen = rng.sample(by_cat[cat], 16)
        subset_96.extend(chosen)
    rng.shuffle(subset_96)
    recs_96 = [upgraded_pipe.run(x["user_msg"]) for x in subset_96]

    models = [
        ("GuppyLM_baseline", "guppy", Path(args.guppy_ckpt)),
        ("MorbLM_v0.3c_sft", "guppy", Path(args.morblm_ckpt)),
        ("Qwen2.5-0.5B-Instruct", "qwen", "Qwen/Qwen2.5-0.5B-Instruct"),
    ]
    verb_res = {}
    for lbl, mt, ref in models:
        verb_res[lbl] = run_slot_verbalizer_model(lbl, mt, ref, subset_96, recs_96)

    report = {
        "repo_version": "v1.26.0",
        "protocol_version": p28.read_repo_version(),
        "stage": "Stage28B_MEM11c",
        "hypothesis": "HYP-MEM-ARCH-003",
        "weights_modified": False,
        "architecture_h1_nl_240": {
            "verdict": arch_verdict,
            "legacy_v125_regex_parser": legacy_res,
            "upgraded_v126_nl_pipeline": upgraded_res,
        },
        "verbalizer_h2_stratified_random_96": {
            "sampling_seed": 2802,
            "n": len(subset_96),
            "models": verb_res,
        },
        "wall_sec": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 28B (MEM-11c) Complete [{report['wall_sec']}s] ===")
    print(f"H1 Architecture (N=240 NL/Adversarial): legacy={legacy_res['strict_exact']} -> upgraded={upgraded_res['strict_exact']} [{arch_verdict}]")
    print("H2 Decoupled Model vs System Metrics (N=96 stratified random):")
    for m, r in verb_res.items():
        print(
            f"  [{m:22s}] ModelVerdict={r['model_verbalizer_verdict']:12s} | "
            f"VerbalizerAcc={r['verbalizer_accuracy']:.4f} | SlotInteg={r['slot_integrity']:.4f} | "
            f"SemSub={r['semantic_substitution_rate']:.4f} | ValSafety={r['validator_safety']:.4f} | "
            f"Fallback={r['fallback_rate']:.4f} | SystemAcc={r['system_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
