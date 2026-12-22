import hashlib
import json
import random
from pathlib import Path
from tokenizers import Tokenizer

TOK_PATH = Path.home() / "guppylm/data/tokenizer.json"
OUT_DIR = Path("datasets/stage12_binary_v1")
SYS = "Перевір твердження за фактом. Відповідай лише одним словом: ТАК або НІ."

METRICS = [
    ("ContextPacker", "max_tokens"), ("CacheNode", "ttl_sec"),
    ("RouterCore", "timeout_ms"), ("WorkerPool", "batch_size"),
    ("IndexShard", "retry_limit"), ("SensorBus", "sample_hz"),
    ("QueueMgr", "max_depth"), ("AudioGate", "threshold_db"),
]


def make_row(rng: random.Random, idx: int, split: str, want_yes: bool) -> dict:
    ent, attr = rng.choice(METRICS)
    val = rng.randint(10, 950)
    if want_yes:
        claim_val = val
        ans = "ТАК"
    else:
        delta = rng.choice([-15, -7, -3, 3, 7, 15, 40])
        claim_val = max(1, val + delta)
        ans = "НІ"

    user = (
        f"Факт: {ent}.{attr} = {val}.\n"
        f"Твердження: {ent}.{attr} дорівнює {claim_val}.\n"
        f"Чи відповідає твердження факту?"
    )
    return {
        "case_id": f"gor_bin_{split}_{idx:05d}",
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": user},
            {"role": "assistant", "content": ans},
        ],
        "metadata": {"split": split, "expected": ans},
    }


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    rng = random.Random(1205)
    seen, manifest = set(), {"version": "stage12_binary_v1", "splits": {}}

    for split, n in [("train", 1200), ("validation", 200), ("blind", 200)]:
        rows = []
        idx = 0
        while len(rows) < n:
            ex = make_row(rng, idx, split, want_yes=(len(rows) % 2 == 0))
            idx += 1
            txt = "\n".join(m["content"] for m in ex["messages"])
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen or len(tok.encode(txt).ids) > 160:
                continue
            seen.add(h)
            rows.append(ex)
        (OUT_DIR / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        manifest["splits"][split] = {"count": len(rows)}

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
