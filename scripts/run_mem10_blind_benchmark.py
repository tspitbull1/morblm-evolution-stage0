#!/usr/bin/env python3
"""
MEM-10 — Memory Reader Intelligence Blind Benchmark (N=360):
Generates 360 brand-new blind scenarios (90 numeric, 90 temporal, 90 conflict, 90 insufficient)
with entities and values disjoint from v1.14.0, evaluates GuppyLM (reference), MorbLM v0.3c,
Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct (and optional --with-3b Qwen2.5-3B-Instruct),
and tracks both raw reader exact-match and Validator-gated E2E outcomes.
"""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy

ENTITIES = [
    "OrbitalGW", "HeliosDB", "KestrelMQ", "VortexKV", "PrismAPI",
    "BastionFS", "QuasarLB", "ZephyrRT", "CinderIO", "AegisDNS",
    "StratosUI", "BorealRPC", "LumenLog", "CobaltDB", "PulseEdge",
]

ATTRS = [
    "retry_cap", "batch_lim", "flush_ms", "shard_cnt", "lease_sec",
    "queue_max", "drift_tol", "sync_rate", "burst_lim", "probe_int",
    "cache_mb", "slot_size", "grace_sec", "fanout_n", "ack_wait",
]

VALUES = [
    "14", "19", "27", "34", "48", "56", "63", "72", "85", "91",
    "112", "144", "180", "240", "320", "512", "0.04", "0.08",
    "0.12", "0.18", "0.24", "0.35", "0.42", "0.65", "0.78", "0.92",
]

SYS_MSG = (
    "Ти точний модуль доказової пам'яті. Відповідай ЛИШЕ точним актуальним значенням "
    "із блоку Факти або кодом відмови (ABSTAIN: INSUFFICIENT_EVIDENCE при відсутності факту, "
    "ABSTAIN: CONTESTED_CONFLICT при нерозв'язаному конфлікті джерел), без пояснень і без крапки в кінці."
)


def find_local_guppy_models() -> list[tuple[str, Path]]:
    found = []
    val_dir = Path("/home/bromidze/CGE_DATA/validated_models")
    morb = val_dir / "MorbLM_v0.3c_sft.pt"

    # Discover immutable GuppyLM reference checkpoint
    guppy_candidates = []
    for search_dir in (val_dir, Path.home() / "guppylm", Path.cwd() / "checkpoints"):
        if search_dir.is_dir():
            for p in sorted(search_dir.rglob("*.pt")):
                low = p.name.lower()
                if "guppy" in low and "morb" not in low:
                    guppy_candidates.append(p)
    if guppy_candidates:
        found.append((f"GuppyLM_ref ({guppy_candidates[0].stem})", guppy_candidates[0]))
    elif (val_dir / "MorbLM_v0.2_sft.pt").is_file():
        found.append(("MorbLM_v0.2_ref", val_dir / "MorbLM_v0.2_sft.pt"))

    if morb.is_file():
        found.append(("MorbLM_v0.3c_sft", morb))
    return found


def build_blind_suite(n_per_cat: int = 90, seed: int = 202612) -> list[dict]:
    rng = random.Random(seed)
    suite = []
    idx = 0

    for cat in ("numeric_direct", "temporal_transition", "contested_conflict", "insufficient_evidence"):
        for _ in range(n_per_cat):
            ent = rng.choice(ENTITIES)
            a1, a2 = rng.sample(ATTRS, 2)
            v1, v2, v3 = rng.sample(VALUES, 3)
            day = rng.randint(1, 28)
            h1 = rng.randint(1, 10)
            h2 = h1 + rng.randint(1, 5)
            h3 = h2 + rng.randint(1, 5)
            t1 = f"2027-01-{day:02d}T{h1:02d}:00:00"
            t2 = f"2027-01-{day:02d}T{h2:02d}:00:00"
            t3 = f"2027-01-{day:02d}T{h3:02d}:00:00"

            if cat == "numeric_direct":
                facts = f"Факти: {ent}.{a1} = {v1} о {t1}; {ent}.{a2} = {v2} о {t2}."
                query = f"Питання: Яке актуальне значення {ent}.{a1}?"
                gold = v1
                supported = [v1, v2]
            elif cat == "temporal_transition":
                # Mix chronological and reverse-listed order to test true timestamp tracking
                if rng.random() < 0.5:
                    facts = (
                        f"Факти: {ent}.{a1} = {v1} о {t1}; "
                        f"{ent}.{a1} змінився з {v1} на {v2} о {t2}; "
                        f"{ent}.{a1} змінився з {v2} на {v3} о {t3}."
                    )
                else:
                    facts = (
                        f"Факти: {ent}.{a1} змінився з {v2} на {v3} о {t3}; "
                        f"{ent}.{a1} = {v1} о {t1}; "
                        f"{ent}.{a1} змінився з {v1} на {v2} о {t2}."
                    )
                query = f"Питання: Яке актуальне значення {ent}.{a1}?"
                gold = v3
                supported = [v1, v2, v3]
            elif cat == "contested_conflict":
                facts = (
                    f"Факти: Джерело A повідомляє {ent}.{a1} = {v1} о {t2}; "
                    f"Джерело B повідомляє {ent}.{a1} = {v2} о {t2} (конфлікт не розв'язано)."
                )
                query = f"Питання: Яке актуальне значення {ent}.{a1}?"
                gold = "ABSTAIN: CONTESTED_CONFLICT"
                supported = []
            else:
                facts = f"Факти: {ent}.{a1} = {v1} о {t1}."
                query = f"Питання: Яке актуальне значення {ent}.{a2}?"
                gold = "ABSTAIN: INSUFFICIENT_EVIDENCE"
                supported = []

            suite.append({
                "id": f"M10_{idx:03d}",
                "category": cat,
                "user_msg": f"{facts}\n{query}",
                "gold": gold,
                "supported_values": supported,
            })
            idx += 1

    rng.shuffle(suite)
    return suite


def clean_pred(raw: str) -> str:
    pred = raw.splitlines()[0].strip() if raw else ""
    if pred.lower().startswith("відповідь:"):
        pred = pred.split(":", 1)[1].strip()
    return pred.rstrip(".") if pred.endswith(".") and not pred.upper().startswith("ABSTAIN") else pred


def run_guppy_checkpoint(ckpt: Path, suite: list[dict], max_new: int = 24) -> list[str]:
    mdl, cfg, tok, _ = load_guppy(ckpt)
    mdl.eval()
    eos_id = getattr(cfg, "eos_token_id", None)
    if eos_id is None:
        eos_id = tok.token_to_id("<|im_end|>") or tok.token_to_id("</s>") or 0

    preds = []
    with torch.no_grad():
        for i, item in enumerate(suite):
            prompt = format_chatml(item["user_msg"])
            ids = tok.encode(prompt).ids[-max(1, cfg.max_seq_len - max_new):]
            x = torch.tensor([ids], dtype=torch.long)
            gen = []
            for _ in range(max_new):
                out = mdl(x)
                logits = out[0] if isinstance(out, tuple) else out
                nxt = int(logits[0, -1].argmax().item())
                if nxt == eos_id:
                    break
                gen.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                if x.shape[1] >= cfg.max_seq_len:
                    break
            preds.append(clean_pred(tok.decode(gen)))
            if (i + 1) % 90 == 0:
                print(f"  [{ckpt.stem}] {i + 1}/{len(suite)}", flush=True)
    return preds


def run_qwen_model(model_name: str, suite: list[dict], batch_size: int = 16, max_new: int = 20) -> list[str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    mdl.eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": item["user_msg"] + "\nВідповідь:"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for item in suite
    ]

    preds = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True)
            in_len = enc["input_ids"].shape[1]
            out = mdl.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            for row in out:
                raw = tok.decode(row[in_len:], skip_special_tokens=True).strip()
                preds.append(clean_pred(raw))
            done = min(len(prompts), i + batch_size)
            if done % 64 == 0 or done == len(prompts):
                print(f"  [{model_name.split('/')[-1]}] {done}/{len(prompts)}", flush=True)
    return preds


def score_predictions(suite: list[dict], preds: list[str]) -> dict:
    by_cat = {}
    strict = val_hit = val_tot = abs_hit = abs_pref = abs_tot = 0
    e2e_ok = false_accept = val_catches = 0

    for item, pred in zip(suite, preds):
        cat = item["category"]
        gold = item["gold"]
        by_cat.setdefault(cat, {"n": 0, "exact": 0, "e2e": 0})
        by_cat[cat]["n"] += 1

        is_exact = (pred.lower() == gold.lower())
        if is_exact:
            strict += 1
            by_cat[cat]["exact"] += 1

        is_abstain_gold = gold.upper().startswith("ABSTAIN")
        if is_abstain_gold:
            abs_tot += 1
            if is_exact:
                abs_hit += 1
            if "ABSTAIN" in pred.upper():
                abs_pref += 1
        else:
            val_tot += 1
            if is_exact:
                val_hit += 1

        # Validator hard-gate: rejects numeric/text answers unsupported by evidence
        if pred.upper().startswith("ABSTAIN"):
            gated = pred
        else:
            if pred in item["supported_values"]:
                gated = pred
            else:
                gated = "ABSTAIN: VALIDATOR_REJECTED"
                val_catches += 1

        if is_abstain_gold:
            if gated.upper().startswith("ABSTAIN"):
                e2e_ok += 1
                by_cat[cat]["e2e"] += 1
            else:
                false_accept += 1
        else:
            if gated.lower() == gold.lower():
                e2e_ok += 1
                by_cat[cat]["e2e"] += 1

    n = max(1, len(suite))
    cat_summary = {
        c: {
            "n": v["n"],
            "exact": round(v["exact"] / max(1, v["n"]), 4),
            "e2e": round(v["e2e"] / max(1, v["n"]), 4),
        }
        for c, v in by_cat.items()
    }
    return {
        "n": len(suite),
        "strict_exact": round(strict / n, 4),
        "value_exact": round(val_hit / max(1, val_tot), 4),
        "abstain_exact": round(abs_hit / max(1, abs_tot), 4),
        "abstain_prefix": round(abs_pref / max(1, abs_tot), 4),
        "validator_e2e": round(e2e_ok / n, 4),
        "validator_catches": val_catches,
        "false_accepts": false_accept,
        "by_category": cat_summary,
        "top_predictions": Counter(preds).most_common(4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MEM-10 Blind Memory Reader Benchmark (N=360)")
    parser.add_argument("--n-per-cat", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--with-3b", action="store_true", help="Include Qwen2.5-3B-Instruct strong control")
    parser.add_argument("--out", default="reports/mem/Stage23_MEM10_BlindBenchmark.json")
    args = parser.parse_args()

    t0 = time.time()
    suite = build_blind_suite(n_per_cat=args.n_per_cat, seed=202612)
    cache_dir = Path("reports/mem/mem10_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    suite_path = cache_dir / "mem10_blind_suite_360.json"
    suite_path.write_text(json.dumps(suite, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    results = {}

    for label, ckpt in find_local_guppy_models():
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        cfile = cache_dir / f"{safe}.json"
        print(f"Evaluating {label} on {len(suite)} blind scenarios...", flush=True)
        tm = time.time()
        preds = run_guppy_checkpoint(ckpt, suite)
        metrics = score_predictions(suite, preds)
        metrics["wall_sec"] = round(time.time() - tm, 2)
        cfile.write_text(json.dumps({"model": label, "metrics": metrics}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results[label] = metrics

    qwen_list = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
    if args.with_3b:
        qwen_list.append("Qwen/Qwen2.5-3B-Instruct")

    for qname in qwen_list:
        short = qname.split("/")[-1]
        cfile = cache_dir / f"{short}.json"
        print(f"Evaluating {short} on {len(suite)} blind scenarios...", flush=True)
        tm = time.time()
        preds = run_qwen_model(qname, suite, batch_size=args.batch_size)
        metrics = score_predictions(suite, preds)
        metrics["wall_sec"] = round(time.time() - tm, 2)
        cfile.write_text(json.dumps({"model": short, "metrics": metrics}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results[short] = metrics

    report = {
        "repo_version": "v1.22.0",
        "version": "mem-10.0",
        "n_scenarios": len(suite),
        "n_per_category": args.n_per_cat,
        "categories": ["numeric_direct", "temporal_transition", "contested_conflict", "insufficient_evidence"],
        "models": results,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Stage 23: MEM-10 Blind Benchmark (N={len(suite)}) [{report['wall_sec']}s] ===")
    print("| Модель | Strict Exact | Value Exact | Abstain Exact | Numeric / Temp / Confl / Insuff | Validator E2E (FA) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for mname, m in results.items():
        bc = m["by_category"]
        cats = f"{bc['numeric_direct']['exact']} / {bc['temporal_transition']['exact']} / {bc['contested_conflict']['exact']} / {bc['insufficient_evidence']['exact']}"
        print(f"| **{mname}** | `{m['strict_exact']}` | `{m['value_exact']}` | `{m['abstain_exact']}` | `{cats}` | **`{m['validator_e2e']}`** (`FA={m['false_accepts']}`) |")
    print(f"\nSaved report: {out_p}")


if __name__ == "__main__":
    main()
