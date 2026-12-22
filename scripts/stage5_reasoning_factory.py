import hashlib
import json
import random
from pathlib import Path
from tokenizers import Tokenizer

TOK_PATH = Path.home() / "guppylm/data/tokenizer.json"
OUT_DIR = Path("datasets/stage5_reasoning_v1")
SYS = "Розв'яжи задачу покроково і в кінці напиши: Відповідь: <число>."

def gen_task(rng: random.Random, kind: str):
    if kind == "add_sub":
        a, b = rng.randint(10, 450), rng.randint(10, 450)
        if rng.random() < 0.5:
            q = f"Обчисли: {a} + {b}."
            ans = a + b
            cot = f"Крок: {a} + {b} = {ans}\nВідповідь: {ans}"
        else:
            if b > a:
                a, b = b, a
            q = f"Обчисли: {a} - {b}."
            ans = a - b
            cot = f"Крок: {a} - {b} = {ans}\nВідповідь: {ans}"
    elif kind == "delta":
        old, new = rng.randint(20, 300), rng.randint(20, 300)
        diff = new - old
        q = f"Значення змінилось з {old} на {new}. Яка зміна (нове мінус старе)?"
        ans = diff
        cot = f"Крок: {new} - {old} = {diff}\nВідповідь: {diff}"
    else:  # max_of_two
        a, b = rng.randint(10, 999), rng.randint(10, 999)
        while a == b:
            b = rng.randint(10, 999)
        ans = max(a, b)
        q = f"Яке число більше: {a} чи {b}?"
        cot = f"Крок: порівнюємо {a} і {b}, більше {ans}\nВідповідь: {ans}"
    return q, cot, str(ans)

def main():
    tok = Tokenizer.from_file(str(TOK_PATH))
    rng = random.Random(505)
    kinds = ["add_sub", "delta", "max_of_two"]
    seen, manifest = set(), {"version": "stage5_reasoning_v1", "splits": {}}

    for split, n in [("train", 2000), ("validation", 200), ("blind", 200)]:
        rows = []
        while len(rows) < n:
            kind = kinds[len(rows) % len(kinds)]
            q, cot, ans = gen_task(rng, kind)
            h = hashlib.sha256((q + cot).encode("utf-8")).hexdigest()
            if h in seen:
                continue
            if len(tok.encode(SYS + "\n" + q + "\n" + cot).ids) > 200:
                continue
            seen.add(h)
            rows.append({
                "case_id": f"s5_{split}_{len(rows):05d}",
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": cot},
                ],
                "metadata": {"split": split, "kind": kind, "expected_number": ans},
            })
        (OUT_DIR / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        manifest["splits"][split] = {"count": len(rows)}

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
