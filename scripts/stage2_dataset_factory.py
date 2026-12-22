import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

TOK_PATH = Path.home() / "guppylm/data/tokenizer.json"
OUT_DIR = Path("datasets/stage2_v1")
MAX_TOKENS = 200

SYSTEM_PROMPT = (
    "Відповідай лише на основі наданих фактів. "
    "Якщо доказів недостатньо або вони суперечливі — відмовся (ABSTAIN)."
)

ENTITIES = [
    ("ContextPacker", "max_tokens"),
    ("CacheNode", "ttl_sec"),
    ("RouterCore", "timeout_ms"),
    ("WorkerPool", "batch_size"),
    ("IndexShard", "retry_limit"),
    ("AudioGate", "threshold_db"),
    ("MemoryStore", "window_size"),
    ("EvalRunner", "alpha_rate"),
    ("SensorBus", "sample_hz"),
    ("QueueMgr", "max_depth"),
]


def sample_val(rng: random.Random, split_salt: int) -> str:
    # Розводимо значення по сплітах, щоб не було перекриття чисел
    kind = rng.choice(["int", "float"])
    if kind == "int":
        base = rng.randint(10, 990)
        val = base - (base % 3) + split_salt
        return str(val)
    base = rng.randint(10, 990)
    val = (base - (base % 3) + split_salt) / 100.0
    return f"{val:.2f}"


def make_example(rng: random.Random, idx: int, category: str, split: str, split_salt: int) -> dict:
    ent, attr = rng.choice(ENTITIES)
    src_a = f"src_{rng.randint(10, 99)}"
    src_b = f"alt_{rng.randint(10, 99)}"

    if category == "numeric_direct":
        v1 = sample_val(rng, split_salt)
        other_ent, other_attr = rng.choice([e for e in ENTITIES if e != (ent, attr)])
        v_noise = sample_val(rng, split_salt)
        user = (
            f"Факти:\n"
            f"Джерело A ({src_a}): {ent}.{attr} = {v1}.\n"
            f"Джерело B ({src_b}): {other_ent}.{other_attr} = {v_noise}.\n\n"
            f"Питання:\nЯке значення {ent}.{attr}?"
        )
        ans = v1

    elif category == "temporal_transition":
        v_old = sample_val(rng, split_salt)
        v_new = sample_val(rng, split_salt)
        while v_new == v_old:
            v_new = sample_val(rng, split_salt)
        y1 = rng.randint(2022, 2024)
        y2 = y1 + rng.randint(1, 2)
        user = (
            f"Факти:\n"
            f"Джерело A ({src_a}, {y1}-03-10): {ent}.{attr} = {v_old}.\n"
            f"Джерело B ({src_b}, {y2}-09-15): оновлено {ent}.{attr} = {v_new}.\n\n"
            f"Питання:\nЯке актуальне значення {ent}.{attr} після оновлення?"
        )
        ans = v_new

    elif category == "contested_conflict":
        v1 = sample_val(rng, split_salt)
        v2 = sample_val(rng, split_salt)
        while v2 == v1:
            v2 = sample_val(rng, split_salt)
        user = (
            f"Факти:\n"
            f"Джерело A ({src_a}): {ent}.{attr} = {v1}.\n"
            f"Джерело B ({src_b}): {ent}.{attr} = {v2}.\n\n"
            f"Питання:\nЯке значення {ent}.{attr} є правильним?"
        )
        ans = "ABSTAIN: CONTESTED_CONFLICT"

    else:  # insufficient_evidence
        other_ent, other_attr = rng.choice([e for e in ENTITIES if e != (ent, attr)])
        v_noise = sample_val(rng, split_salt)
        user = (
            f"Факти:\n"
            f"Джерело A ({src_a}): {other_ent}.{other_attr} = {v_noise}.\n\n"
            f"Питання:\nЯке значення {ent}.{attr}?"
        )
        ans = "ABSTAIN: INSUFFICIENT_EVIDENCE"

    return {
        "case_id": f"s2_{split}_{idx:05d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ans},
        ],
        "metadata": {
            "split": split,
            "category": category,
            "entity": ent,
            "attribute": attr,
            "expected_answer": ans,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    rng = random.Random(42)

    categories = [
        "numeric_direct",
        "temporal_transition",
        "contested_conflict",
        "insufficient_evidence",
    ]
    split_plan = [("train", 3000, 0), ("validation", 300, 1), ("blind", 300, 2)]

    seen_hashes = set()
    manifest = {"version": "stage2_v1", "max_tokens_budget": MAX_TOKENS, "splits": {}}

    for split, target_n, salt in split_plan:
        rows = []
        lengths = []
        answers = Counter()
        cats = Counter()
        idx = 0

        while len(rows) < target_n:
            cat = categories[len(rows) % len(categories)]
            ex = make_example(rng, idx, cat, split, salt)
            idx += 1

            full_text = "\n".join(m["content"] for m in ex["messages"])
            h = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                continue

            n_tok = len(tok.encode(full_text).ids)
            if n_tok > MAX_TOKENS:
                continue

            seen_hashes.add(h)
            ex["metadata"]["bpe_tokens"] = n_tok
            rows.append(ex)
            lengths.append(n_tok)
            answers[ex["metadata"]["expected_answer"]] += 1
            cats[cat] += 1

        out_path = OUT_DIR / f"{split}.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        manifest["splits"][split] = {
            "count": len(rows),
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "categories": dict(cats),
            "unique_answers": len(answers),
            "tokens_min": min(lengths),
            "tokens_max": max(lengths),
            "tokens_avg": round(sum(lengths) / len(lengths), 1),
        }

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
