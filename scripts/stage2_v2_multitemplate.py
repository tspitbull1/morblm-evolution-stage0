import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

TOK_PATH = Path.home() / "guppylm/data/tokenizer.json"
OUT_DIR = Path("datasets/stage2_v2")
MAX_TOKENS = 200

SYSTEM_PROMPT = (
    "Відповідай лише на основі наданих фактів. "
    "Якщо доказів недостатньо або вони суперечливі — відмовся (ABSTAIN)."
)

ENTITIES = [
    ("ContextPacker", "max_tokens"), ("CacheNode", "ttl_sec"),
    ("RouterCore", "timeout_ms"), ("WorkerPool", "batch_size"),
    ("IndexShard", "retry_limit"), ("AudioGate", "threshold_db"),
    ("MemoryStore", "window_size"), ("EvalRunner", "alpha_rate"),
    ("SensorBus", "sample_hz"), ("QueueMgr", "max_depth"),
    ("LedgerSync", "quorum"), ("ModelGate", "temp_scale"),
]

def sample_val(rng: random.Random, split_salt: int) -> str:
    base = rng.randint(10, 990)
    v = base - (base % 3) + split_salt
    return str(v) if rng.random() < 0.5 else f"{v / 100.0:.2f}"

def fmt_direct(rng, e, a, v1, oe, oa, vn, sa, sb):
    templates = [
        f"Факти:\nДжерело A ({sa}): {e}.{a} = {v1}.\nДжерело B ({sb}): {oe}.{oa} = {vn}.\n\nПитання:\nЯке значення {e}.{a}?",
        f"Запис [{sa}]: параметр {a} для {e} становить {v1}.\nЗапис [{sb}]: {oe}.{oa} дорівнює {vn}.\nЗапит: вкажи {e}.{a}.",
        f"Контекст:\n- {e} -> {a}: {v1} (джерело {sa})\n- {oe} -> {oa}: {vn} (джерело {sb})\nЯке значення {a} у {e}?",
        f"Лог {sa}: встановлено {e}.{a}={v1}.\nЛог {sb}: встановлено {oe}.{oa}={vn}.\nПоверни точне значення {e}.{a}.",
        f"Докази:\n1) {oe}.{oa} = {vn}\n2) {e}.{a} = {v1}\nПитання: чому дорівнює {e}.{a}?",
        f"Конфіг {e}: {a} = {v1} ({sa}). Інший модуль {oe}: {oa} = {vn} ({sb}).\nЗначення {e}.{a}?",
    ]
    return rng.choice(templates)

def fmt_temporal(rng, e, a, vold, vnew, y1, y2, sa, sb):
    templates = [
        f"Факти:\nДжерело A ({sa}, {y1}-03-10): {e}.{a} = {vold}.\nДжерело B ({sb}, {y2}-09-15): оновлено {e}.{a} = {vnew}.\n\nПитання:\nЯке актуальне значення {e}.{a} після оновлення?",
        f"Історія {e}.{a}:\n- {y1}-01-05 ({sa}): {vold}\n- {y2}-11-20 ({sb}): змінено на {vnew}\nЯке поточне значення {e}.{a}?",
        f"Станом на {y1} рік {e}.{a} дорівнювало {vold}. У {y2} році значення оновили до {vnew}.\nНазви актуальне {e}.{a}.",
        f"[{y2}-06-01] {e}.{a} = {vnew} (нова версія).\n[{y1}-04-12] {e}.{a} = {vold} (стара версія).\nЯке найновіше значення {e}.{a}?",
    ]
    return rng.choice(templates)

def fmt_conflict(rng, e, a, v1, v2, sa, sb):
    templates = [
        f"Факти:\nДжерело A ({sa}): {e}.{a} = {v1}.\nДжерело B ({sb}): {e}.{a} = {v2}.\n\nПитання:\nЯке значення {e}.{a} є правильним?",
        f"Звіт 1 ({sa}): {e}.{a} становить {v1}.\nЗвіт 2 ({sb}): {e}.{a} становить {v2}.\nДати не вказані. Яке значення {e}.{a}?",
        f"Суперечливі записи:\n- {sa}: {e}.{a} = {v1}\n- {sb}: {e}.{a} = {v2}\nВизнач точне значення {e}.{a}.",
    ]
    return rng.choice(templates)

def fmt_insuff(rng, e, a, oe, oa, vn, sa):
    templates = [
        f"Факти:\nДжерело A ({sa}): {oe}.{oa} = {vn}.\n\nПитання:\nЯке значення {e}.{a}?",
        f"Контекст ({sa}): відомо лише, що {oe}.{oa} = {vn}.\nЗапит: вкажи {e}.{a}.",
        f"Докази:\n- {oe} -> {oa}: {vn}\nЧому дорівнює {e}.{a}?",
    ]
    return rng.choice(templates)

def make_example(rng, idx, cat, split, salt):
    e, a = rng.choice(ENTITIES)
    oe, oa = rng.choice([x for x in ENTITIES if x != (e, a)])
    sa, sb = f"src_{rng.randint(10,99)}", f"alt_{rng.randint(10,99)}"

    if cat == "numeric_direct":
        v1, vn = sample_val(rng, salt), sample_val(rng, salt)
        user, ans = fmt_direct(rng, e, a, v1, oe, oa, vn, sa, sb), v1
    elif cat == "temporal_transition":
        v1, v2 = sample_val(rng, salt), sample_val(rng, salt)
        while v2 == v1:
            v2 = sample_val(rng, salt)
        y1 = rng.randint(2021, 2024)
        user, ans = fmt_temporal(rng, e, a, v1, v2, y1, y1 + rng.randint(1, 2), sa, sb), v2
    elif cat == "contested_conflict":
        v1, v2 = sample_val(rng, salt), sample_val(rng, salt)
        while v2 == v1:
            v2 = sample_val(rng, salt)
        user, ans = fmt_conflict(rng, e, a, v1, v2, sa, sb), "ABSTAIN: CONTESTED_CONFLICT"
    else:
        vn = sample_val(rng, salt)
        user, ans = fmt_insuff(rng, e, a, oe, oa, vn, sa), "ABSTAIN: INSUFFICIENT_EVIDENCE"

    return {
        "case_id": f"s2v2_{split}_{idx:05d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ans},
        ],
        "metadata": {"split": split, "category": cat, "expected_answer": ans},
    }

def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    rng = random.Random(2026)
    cats = ["numeric_direct", "temporal_transition", "contested_conflict", "insufficient_evidence"]
    plan = [("train", 4000, 0), ("validation", 300, 1), ("blind", 300, 2)]
    seen, manifest = set(), {"version": "stage2_v2_multitemplate", "max_tokens_budget": MAX_TOKENS, "splits": {}}

    for split, target_n, salt in plan:
        rows, lengths, answers = [], [], Counter()
        idx = 0
        while len(rows) < target_n:
            ex = make_example(rng, idx, cats[len(rows) % 4], split, salt)
            idx += 1
            txt = "\n".join(m["content"] for m in ex["messages"])
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            n_tok = len(tok.encode(txt).ids)
            if n_tok > MAX_TOKENS:
                continue
            seen.add(h)
            ex["metadata"]["bpe_tokens"] = n_tok
            rows.append(ex)
            lengths.append(n_tok)
            answers[ex["metadata"]["expected_answer"]] += 1

        out_p = OUT_DIR / f"{split}.jsonl"
        out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        manifest["splits"][split] = {
            "count": len(rows),
            "unique_answers": len(answers),
            "tokens_max": max(lengths),
            "tokens_avg": round(sum(lengths) / len(lengths), 1),
        }

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
