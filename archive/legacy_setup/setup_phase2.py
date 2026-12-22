from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

# 1. models/guppy/loader.py — чистий завантажувач еталонної GuppyLM
(BASE_DIR / "models/guppy/loader.py").write_text("""import sys
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer

GUPPY_ROOT = Path.home() / "guppylm"

def load_guppy(ckpt_path: str | Path | None = None):
    if str(GUPPY_ROOT) not in sys.path:
        sys.path.insert(0, str(GUPPY_ROOT))

    from guppylm.model import GuppyConfig, GuppyLM

    weight_path = Path(ckpt_path) if ckpt_path else (GUPPY_ROOT / "checkpoints" / "best_model.pt")
    if not weight_path.exists():
        raise FileNotFoundError(f"Чекпоінт не знайдено: {weight_path}")

    ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    config = GuppyConfig(**ckpt["config"])
    model = GuppyLM(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tok_candidates = [
        GUPPY_ROOT / "data" / "tokenizer.json",
        GUPPY_ROOT / "docs" / "tokenizer.json",
    ]
    tok_path = next((p for p in tok_candidates if p.exists()), None)
    if tok_path is None:
        raise FileNotFoundError("Файл tokenizer.json не знайдено в ~/guppylm")

    tokenizer = Tokenizer.from_file(str(tok_path))
    return model, config, tokenizer, weight_path

def generate_reply(model, config, tokenizer, prompt: str, max_new_tokens: int = 40) -> dict:
    encoded = tokenizer.encode(prompt)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    ids = ids[-(config.max_seq_len - max_new_tokens):]
    x = torch.tensor([ids], dtype=torch.long)

    t0 = time.perf_counter()
    generated = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if x.size(1) >= config.max_seq_len:
                break
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            tok_val = next_id.item()
            if tok_val == config.eos_id:
                break
            generated.append(tok_val)
            x = torch.cat([x, next_id], dim=1)

    dt = time.perf_counter() - t0
    text = tokenizer.decode(generated).strip()
    return {
        "text": text,
        "in_tokens": len(ids),
        "out_tokens": len(generated),
        "elapsed_sec": dt,
        "tok_per_sec": (len(generated) / dt) if dt > 0 else 0.0,
    }
""", encoding="utf-8")

# 2. benchmark/evaluator.py — прогін 240 завдань і генерація звіту
(BASE_DIR / "benchmark/evaluator.py").write_text("""import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from database.repository import get_conn, update_phase_status
from models.guppy.loader import generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

def _score_item(reply: str, expected: str, method: str) -> bool:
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
    return (hits / len(words)) >= 0.35

def _repetition_rate(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 0.0
    return round(1.0 - (len(set(words)) / len(words)), 4)

def run_baseline_evaluation(ckpt_path: str | None = None, progress_cb=None) -> dict:
    update_phase_status(2, "Виконується")
    if not BENCH_FILE.exists():
        update_phase_status(2, "Помилка")
        raise FileNotFoundError("Спочатку виконайте Фазу 1 (benchmark_v1.jsonl не знайдено)")

    model, config, tokenizer, weight_path = load_guppy(ckpt_path)
    items = [json.loads(line) for line in BENCH_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]

    exp_id = "EXP-BASE-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    results = []
    cat_stats = defaultdict(lambda: {"total": 0, "correct": 0, "empty": 0, "rep_sum": 0.0, "len_sum": 0})
    total_correct = 0
    total_empty = 0
    total_time = 0.0
    total_out_tokens = 0

    for idx, item in enumerate(items, 1):
        gen = generate_reply(model, config, tokenizer, item["prompt"], max_new_tokens=36)
        reply = gen["text"]
        ok = _score_item(reply, item["expected"], item.get("eval_method", "contains_keyword"))
        rep = _repetition_rate(reply)
        is_empty = len(reply) == 0

        total_correct += int(ok)
        total_empty += int(is_empty)
        total_time += gen["elapsed_sec"]
        total_out_tokens += gen["out_tokens"]

        cs = cat_stats[item["category"]]
        cs["total"] += 1
        cs["correct"] += int(ok)
        cs["empty"] += int(is_empty)
        cs["rep_sum"] += rep
        cs["len_sum"] += gen["out_tokens"]

        results.append({
            "id": item["id"],
            "category": item["category"],
            "split": item["split"],
            "prompt": item["prompt"],
            "expected": item["expected"],
            "reply": reply,
            "correct": ok,
            "repetition_rate": rep,
            "out_tokens": gen["out_tokens"],
            "elapsed_sec": round(gen["elapsed_sec"], 4),
        })
        if progress_cb and (idx % 20 == 0 or idx == len(items)):
            progress_cb(idx, len(items))

    with (exp_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")

    n = len(items)
    summary = {
        "exp_id": exp_id,
        "model": "GuppyLM",
        "checkpoint": str(weight_path),
        "evaluated_at": datetime.now().isoformat(),
        "total_items": n,
        "overall_accuracy": round((total_correct / n) * 100, 2) if n else 0.0,
        "empty_rate": round((total_empty / n) * 100, 2) if n else 0.0,
        "avg_tok_per_sec": round(total_out_tokens / total_time, 1) if total_time > 0 else 0.0,
        "total_time_sec": round(total_time, 2),
        "categories": {
            cat: {
                "accuracy": round((s["correct"] / s["total"]) * 100, 2),
                "empty_rate": round((s["empty"] / s["total"]) * 100, 2),
                "avg_repetition": round(s["rep_sum"] / s["total"], 3),
                "avg_out_tokens": round(s["len_sum"] / s["total"], 1),
            }
            for cat, s in cat_stats.items()
        },
    }

    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# GuppyLM Baseline Report (Фаза 2)",
        "",
        f"- **Дата:** {summary['evaluated_at']}",
        f"- **Чекпоінт:** `{summary['checkpoint']}`",
        f"- **Загальна точність:** **{summary['overall_accuracy']}%** ({total_correct}/{n})",
        f"- **Порожні відповіді:** {summary['empty_rate']}%",
        f"- **Швидкість на CPU:** {summary['avg_tok_per_sec']} tok/s (загалом {summary['total_time_sec']} с)",
        "",
        "## Результати за категоріями",
        "",
        "| Категорія | Точність | Порожні | Повтори | Сер. довжина (ток.) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cat, m in summary["categories"].items():
        lines.append(f"| {cat} | {m['accuracy']}% | {m['empty_rate']}% | {m['avg_repetition']} | {m['avg_out_tokens']} |")

    report_md = "\\n".join(lines) + "\\n"
    (exp_dir / "GuppyLM_Baseline_Report.md").write_text(report_md, encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 2, 'GuppyLM', 'Фіксація контрольного baseline на 240 завданнях', 'none', 'Успішно', ?, 'Спостереження')\"\"\",
            (exp_id, json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(2, "Успішно")
    return summary
""", encoding="utf-8")

# 3. Додаємо картку Фази 2 в app/main.py
main_py = BASE_DIR / "app/main.py"
code = main_py.read_text(encoding="utf-8")

if "run_baseline_evaluation" not in code:
    code = code.replace(
        "from benchmark.builder import build_benchmark_v1",
        "from benchmark.builder import build_benchmark_v1\nfrom benchmark.evaluator import run_baseline_evaluation",
    )
    phase2_ui = """        # Панель швидкого запуску Фази 2
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-4 gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                with ui.column().classes("gap-0"):
                    ui.label("Фаза 2 — Базова оцінка (Baseline)").classes("text-base font-semibold text-white")
                    ui.label("Прогін GuppyLM (best_model.pt) на 240 завданнях, звіт і запис у SQLite").classes("text-xs text-gray-400")
                base_btn = ui.button("Запустити Baseline", color="purple").classes("h-10 px-5")
            base_result = ui.label("").classes("text-xs text-gray-300")

        # Дорожня карта виконання"""
    code = code.replace("        # Дорожня карта виконання", phase2_ui)

    phase2_handler = """        async def handle_phase_2():
            base_btn.disable()
            base_result.set_text("Завантаження GuppyLM (best_model.pt) і прогін 240 завдань на CPU...")
            render_roadmap()
            try:
                summary = await asyncio.to_thread(run_baseline_evaluation)
                base_result.set_text(
                    f"Готово! Точність: {summary['overall_accuracy']}% | "
                    f"Швидкість: {summary['avg_tok_per_sec']} tok/s | "
                    f"Час: {summary['total_time_sec']} с → ~/CGE_DATA/experiments/EXP-BASE-001/GuppyLM_Baseline_Report.md"
                )
                s = get_stats()
                exp_lbl.set_text(str(s["total_experiments"]))
                conf_lbl.set_text(str(s["confirmed_changes"]))
                ui.notify("Фаза 2 успішно завершена!", type="positive")
            except Exception as e:
                base_result.set_text(f"Помилка: {e}")
                ui.notify(f"Помилка Baseline: {e}", type="negative")
            finally:
                base_btn.enable()
                render_roadmap()

        base_btn.on_click(handle_phase_2)
        bench_btn.on_click(handle_phase_1)"""
    code = code.replace("        bench_btn.on_click(handle_phase_1)", phase2_handler)
    main_py.write_text(code, encoding="utf-8")

print("✅ Фазу 2 (Baseline Evaluation) додано в CGE Studio!")
