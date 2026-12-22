from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

# 1. Оновлений benchmark/evaluator.py (цілі слова + змістовий перетин)
eval_p = BASE_DIR / "benchmark/evaluator.py"
e_code = eval_p.read_text(encoding="utf-8")
old_score = '''def _score_item(reply: str, expected: str, method: str) -> bool:
    r = reply.lower().strip()
    e = expected.lower().strip()
    if not r:
        return False
    if method == "contains_keyword":
        return e in r
    words = [w for w in e.split() if len(w) > 3]
    if not words:
        return e in r
    hits = sum(1 for w in words if w in r)
    return (hits / len(words)) >= 0.35'''

new_score = '''import re

def _score_item(reply: str, expected: str, method: str) -> bool:
    r = reply.lower().strip()
    e = expected.lower().strip()
    if not r:
        return False
    if method == "contains_keyword":
        if len(e) <= 4:
            return re.search(rf"(?<!\\w){re.escape(e)}(?!\\w)", r) is not None
        return e in r
    # Для діалогових відповідей із eval.jsonl: перетин змістових слів (>=4 букви)
    exp_words = set(re.findall(r"[а-яіїєґa-z0-9]{4,}", e))
    rep_words = set(re.findall(r"[а-яіїєґa-z0-9]{4,}", r))
    if not exp_words:
        return e in r
    overlap = len(exp_words & rep_words) / len(exp_words)
    return overlap >= 0.25'''

if old_score in e_code:
    e_code = e_code.replace(old_score, new_score)
    eval_p.write_text(e_code, encoding="utf-8")

# 2. Оновлений benchmark/builder.py (додаємо реальні пари з ~/guppylm/data/eval.jsonl)
(BASE_DIR / "benchmark/builder.py").write_text("""import json
import random
import re
from datetime import datetime
from pathlib import Path

from database.repository import update_phase_status

BENCH_DIR = Path.home() / "CGE_DATA" / "benchmarks"
GUPPY_DIR = Path.home() / "guppylm"

def _load_real_eval_pairs(limit: int = 180) -> list[dict]:
    pairs = []
    seen = set()

    # 1) Парсимо ChatML-діалоги з eval.jsonl
    eval_path = GUPPY_DIR / "data" / "eval.jsonl"
    if eval_path.exists():
        pattern = re.compile(
            r"<\\|im_start\\|>user\\n(.*?)<\\|im_end\\|>\\s*<\\|im_start\\|>assistant\\n(.*?)<\\|im_end\\|>",
            re.DOTALL,
        )
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                text = obj.get("text", "")
                for u, a in pattern.findall(text):
                    u_clean, a_clean = u.strip(), a.strip()
                    if u_clean and a_clean and u_clean not in seen:
                        seen.add(u_clean)
                        pairs.append({
                            "prompt": u_clean,
                            "expected": a_clean,
                            "subcategory": "guppy_eval",
                            "difficulty": "domain",
                            "source": "eval.jsonl",
                            "eval_method": "semantic_overlap",
                            "paraphrases": [],
                        })
            except Exception:
                continue

    # 2) Доповнюємо з guppy_commands.jsonl та companion_dataset.jsonl за потреби
    for fname in ("guppy_commands.jsonl", "companion_dataset.jsonl"):
        p = GUPPY_DIR / "data" / fname
        if not p.exists() or len(pairs) >= limit:
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if len(pairs) >= limit:
                break
            if not line.strip():
                continue
            try:
                msgs = json.loads(line).get("messages", [])
                if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                    u_clean = msgs[0]["content"].strip()
                    a_clean = msgs[1]["content"].strip()
                    if u_clean and a_clean and u_clean not in seen:
                        seen.add(u_clean)
                        pairs.append({
                            "prompt": u_clean,
                            "expected": a_clean,
                            "subcategory": fname.replace(".jsonl", ""),
                            "difficulty": "domain",
                            "source": fname,
                            "eval_method": "semantic_overlap",
                            "paraphrases": [],
                        })
            except Exception:
                continue

    return pairs[:limit]

def _build_general_items(limit: int = 60) -> list[dict]:
    base = [
        ("Якщо А більше за Б, а Б більше за В, що більше: А чи В?", "А", "logic"),
        ("Усі коти — тварини. Мурчик — кіт. Чи є Мурчик твариною?", "так", "logic"),
        ("У коробці 5 яблук. Два забрали. Скільки залишилось?", "3", "logic"),
        ("Понеділок іде перед вівторком. Який день іде після понеділка?", "вівторок", "logic"),
        ("Вода замерзає при 0°C. На вулиці -5°C. Вода замерзне?", "так", "logic"),
        ("Якого типу покемон Пікачу?", "електричн", "pokemon"),
        ("Якого типу покемон Чармандер?", "вогнян", "pokemon"),
        ("Якого типу покемон Бульбазавр?", "трав", "pokemon"),
        ("Якого типу покемон Сквіртл?", "вод", "pokemon"),
        ("Привіт! Як твої справи?", "привіт", "ua_grammar"),
        ("Постав слово «книга» у множині.", "книги", "ua_grammar"),
        ("Який антонім до слова «день»?", "ніч", "ua_grammar"),
    ]
    items = []
    for i in range(limit):
        p, exp, sub = base[i % len(base)]
        items.append({
            "prompt": p,
            "expected": exp,
            "subcategory": sub,
            "difficulty": "general",
            "source": "cge_general",
            "eval_method": "contains_keyword",
            "paraphrases": [],
        })
    return items

def build_benchmark_v1(seed: int = 42) -> dict:
    update_phase_status(1, "Виконується")
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    domain_items = _load_real_eval_pairs(180)
    general_items = _build_general_items(240 - len(domain_items))

    categories = {
        "domain_dialogue": domain_items,
        "general_control": general_items,
    }

    all_records = []
    idx = 1
    for cat_name, items in categories.items():
        rng.shuffle(items)
        n = len(items)
        n_diag = int(n * 0.5)
        n_val = int(n * 0.25)
        for pos, item in enumerate(items):
            split = "diagnostic" if pos < n_diag else ("validation" if pos < n_diag + n_val else "held_out")
            all_records.append({
                "id": f"B2-{idx:04d}",
                "category": cat_name,
                "split": split,
                **item,
            })
            idx += 1

    jsonl_path = BENCH_DIR / "benchmark_v1.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\\n")

    meta = {
        "version": "1.1-domain",
        "created_at": datetime.now().isoformat(),
        "seed": seed,
        "total_items": len(all_records),
        "categories": {k: len(v) for k, v in categories.items()},
        "file": str(jsonl_path),
    }
    (BENCH_DIR / "benchmark_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    update_phase_status(1, "Успішно")
    return meta
""", encoding="utf-8")

# 3. Оновлений optimization/controller.py (assistant-only loss на парах prompt + expected)
(BASE_DIR / "optimization/controller.py").write_text("""import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from core.model_registry import sha256_file
from database.repository import get_conn, register_model, update_phase_status
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V1 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.1.pt"
MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def _eval_assistant_only_loss(model, config, tokenizer, items: list[dict]) -> float:
    losses = []
    with torch.no_grad():
        for it in items:
            prefix = format_chatml(it["prompt"])
            full = prefix + it["expected"] + "<|im_end|>"
            p_ids = tokenizer.encode(prefix).ids
            f_ids = tokenizer.encode(full).ids[: config.max_seq_len]
            if len(f_ids) <= len(p_ids) + 1:
                continue
            x = torch.tensor([f_ids[:-1]], dtype=torch.long)
            y = torch.tensor([f_ids[1:]], dtype=torch.long)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            # Рахуємо loss ВИКЛЮЧНО на токенах відповіді асистента
            start = max(0, len(p_ids) - 1)
            ans_logits = logits[:, start:, :].contiguous()
            ans_targets = y[:, start:].contiguous()
            if ans_targets.numel() == 0:
                continue
            loss = F.cross_entropy(ans_logits.view(-1, ans_logits.size(-1)), ans_targets.view(-1))
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0

def run_phase_9_optimize() -> dict:
    update_phase_status(9, "Виконується")
    if not MORB_V1.exists():
        update_phase_status(9, "Помилка")
        raise FileNotFoundError("MorbLM_v0.1.pt не знайдено.")

    model, config, tokenizer, _ = load_guppy(MORB_V1)
    ckpt = torch.load(str(MORB_V1), map_location="cpu", weights_only=False)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [it for it in items if it.get("split") == "validation"][:40]
    held_items = [it for it in items if it.get("split") == "held_out"][:40]

    base_val = _eval_assistant_only_loss(model, config, tokenizer, val_items)
    base_held = _eval_assistant_only_loss(model, config, tokenizer, held_items)

    applied_edits = []
    current_val = base_val

    for layer_idx in range(len(model.blocks) - 1, -1, -1):
        w = model.blocks[layer_idx].ffn.down.weight
        orig = w.data.clone()
        U, S, Vh = torch.linalg.svd(orig.float(), full_matrices=False)

        best_ratio = None
        best_l = current_val
        for ratio in (0.90, 0.80, 0.70, 0.50):
            k = max(1, int(len(S) * ratio))
            w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig.dtype))
            lv = _eval_assistant_only_loss(model, config, tokenizer, val_items)
            if lv < best_l - 0.002:
                best_l = lv
                best_ratio = ratio

        if best_ratio is not None:
            k = max(1, int(len(S) * best_ratio))
            w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig.dtype))
            applied_edits.append({
                "layer": layer_idx,
                "method": "LASER_ffn_down_assistant_loss",
                "keep_ratio": best_ratio,
                "val_loss_after": round(best_l, 4),
            })
            current_val = best_l
        else:
            w.data.copy_(orig)

    new_held = _eval_assistant_only_loss(model, config, tokenizer, held_items)
    accepted = (len(applied_edits) > 0) and (current_val < base_val) and (new_held <= base_held)

    exp_id = "EXP-OPT-002"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    new_hash = ""
    if accepted:
        ckpt["model_state_dict"] = model.state_dict()
        torch.save(ckpt, str(MORB_V2))
        new_hash = sha256_file(MORB_V2)
        register_model(
            model_id="MorbLM_v0.2",
            role="Підтверджена (assistant-only loss)",
            path=str(MORB_V2),
            sha256=new_hash,
            params_count=sum(p.numel() for p in model.parameters()),
            manifest_path=str(exp_dir / "opt_summary.json"),
        )

    summary = {
        "exp_id": exp_id,
        "optimized_at": datetime.now().isoformat(),
        "accepted": accepted,
        "promoted_model": "MorbLM_v0.2" if accepted else "rollback_to_v0.1",
        "val_loss_before": round(base_val, 4),
        "val_loss_after": round(current_val, 4),
        "heldout_loss_before": round(base_held, 4),
        "heldout_loss_after": round(new_held, 4),
        "applied_edits": applied_edits,
        "sha256_v02": new_hash,
    }
    (exp_dir / "opt_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    ev = "Експериментально підтверджено" if accepted else "Не підтверджено"
    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 9, 'MorbLM_v0.2', 'Пошарова LASER-оптимізація за assistant-only loss', 'auto_laser_assistant_loss', 'Успішно', ?, ?)\"\"\",
            (exp_id, json.dumps(summary, ensure_ascii=False), ev),
        )
        conn.commit()

    update_phase_status(9, "Успішно")
    return summary
""", encoding="utf-8")

print("✅ Патч чесних метрик (eval.jsonl + цілі слова + assistant-only loss) встановлено!")
