from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

# 1. benchmark/builder.py
(BASE_DIR / "benchmark/builder.py").write_text("""import json
import random
from datetime import datetime
from pathlib import Path

from database.repository import update_phase_status

BENCH_DIR = Path.home() / "CGE_DATA" / "benchmarks"
GUPPY_DIR = Path.home() / "guppylm"

def _load_pokemon_items(limit: int = 60) -> list[dict]:
    items = []
    pokedex_path = GUPPY_DIR / "pokedex.json"
    if pokedex_path.exists():
        try:
            raw = json.loads(pokedex_path.read_text(encoding="utf-8"))
            entries = list(raw.values()) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for entry in entries:
                if len(items) >= limit:
                    break
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name") or entry.get("uk_name") or entry.get("title")
                ptype = entry.get("type") or entry.get("types")
                desc = entry.get("description") or entry.get("lore") or entry.get("info")
                if name and ptype:
                    t_str = ", ".join(ptype) if isinstance(ptype, list) else str(ptype)
                    items.append({
                        "prompt": f"Якого типу покемон {name}?",
                        "expected": t_str,
                        "subcategory": "pokemon_type",
                        "difficulty": "easy",
                        "source": "pokedex.json",
                        "eval_method": "contains_keyword",
                        "paraphrases": [f"Назви тип покемона {name}."],
                    })
                elif name and desc:
                    items.append({
                        "prompt": f"Розкажи коротко про покемона {name}.",
                        "expected": str(desc)[:120],
                        "subcategory": "pokemon_lore",
                        "difficulty": "medium",
                        "source": "pokedex.json",
                        "eval_method": "semantic_overlap",
                        "paraphrases": [f"Хто такий покемон {name}?"],
                    })
        except Exception:
            pass

    fallback = [
        ("Пікачу", "Електричний"), ("Чармандер", "Вогняний"), ("Бульбазавр", "Трав'яний"),
        ("Сквіртл", "Водний"), ("Джигліпаф", "Нормальний"), ("Мяут", "Нормальний"),
        ("Псайдак", "Водний"), ("Генгар", "Примарний"), ("Онікс", "Кам'яний"),
        ("Іві", "Нормальний"), ("Снорлакс", "Нормальний"), ("Драгонайт", "Драконовий"),
        ("М'юту", "Психічний"), ("Чарізард", "Вогняний"), ("Бластойз", "Водний"),
        ("Венозавр", "Трав'яний"), ("Райчу", "Електричний"), ("Алаказам", "Психічний"),
        ("Мачамп", "Бойовий"), ("Гярадос", "Водний"),
    ]
    idx = 0
    while len(items) < limit:
        name, ptype = fallback[idx % len(fallback)]
        variant = idx // len(fallback)
        q = f"Якого типу покемон {name}?" if variant == 0 else (
            f"До якої стихії належить {name}?" if variant == 1 else f"Назви основний тип {name}."
        )
        items.append({
            "prompt": q,
            "expected": ptype,
            "subcategory": "pokemon_type",
            "difficulty": "easy" if variant == 0 else "medium",
            "source": "builtin_pokemon",
            "eval_method": "contains_keyword",
            "paraphrases": [f"Який тип має {name}?"],
        })
        idx += 1
    return items[:limit]

def _build_synonyms_items(limit: int = 60) -> list[dict]:
    pairs = [
        ("швидкий", "прудкий"), ("великий", "величезний"), ("малий", "дрібний"),
        ("радісний", "веселий"), ("сумний", "журливий"), ("розумний", "кмітливий"),
        ("сміливий", "хоробрий"), ("сильний", "могутній"), ("тихий", "спокійний"),
        ("гарний", "красивий"), ("друг", "товариш"), ("дорога", "шлях"),
        ("дім", "оселя"), ("робота", "праця"), ("початок", "старт"),
        ("кінець", "фінал"), ("допомога", "підтримка"), ("відповідь", "відгук"),
        ("помилка", "хиба"), ("ідея", "задум"),
    ]
    items = []
    for i in range(limit):
        w1, w2 = pairs[i % len(pairs)]
        mode = i // len(pairs)
        if mode == 0:
            p, exp, sub = f"Підбери синонім до слова «{w1}».", w2, "synonym"
        elif mode == 1:
            p, exp, sub = f"Перефразуй коротко: «Це дуже {w1} варіант».", w2, "paraphrase"
        else:
            p, exp, sub = f"Чи є слова «{w1}» і «{w2}» близькими за значенням? Відповідай так або ні.", "так", "semantic_eq"
        items.append({
            "prompt": p, "expected": exp, "subcategory": sub,
            "difficulty": "easy" if mode == 0 else "medium",
            "source": "cge_ua_lexicon", "eval_method": "contains_keyword",
            "paraphrases": [f"Як інакше сказати «{w1}»?"],
        })
    return items

def _build_logic_items(limit: int = 60) -> list[dict]:
    templates = [
        ("Якщо А більше за Б, а Б більше за В, що більше: А чи В?", "А", "transitivity"),
        ("Усі коти — тварини. Мурчик — кіт. Чи є Мурчик твариною?", "так", "syllogism"),
        ("Якщо йде дощ, асфальт мокрий. Зараз іде дощ. Який асфальт?", "мокрий", "implication"),
        ("У коробці 5 яблук. Два забрали. Скільки залишилось?", "3", "arithmetic"),
        ("Понеділок іде перед вівторком. Який день іде після понеділка?", "вівторок", "sequence"),
        ("Вода замерзає при 0°C. На вулиці -5°C. Вода замерзне?", "так", "causality"),
        ("Якщо світло вимкнено, у кімнаті темно. Світло вимкнено. У кімнаті темно чи світло?", "темно", "implication"),
        ("У Олега 4 книги, а в Ірини вдвічі більше. Скільки книг в Ірини?", "8", "arithmetic"),
        ("Київ — столиця України. Чи знаходиться Київ в Україні?", "так", "inclusion"),
        ("Якщо число парне, воно ділиться на 2. Число 6 парне. Воно ділиться на 2?", "так", "deduction"),
    ]
    items = []
    for i in range(limit):
        p, exp, sub = templates[i % len(templates)]
        variant = i // len(templates)
        prompt = p if variant == 0 else f"Подумай логічно і дай коротку відповідь: {p}"
        items.append({
            "prompt": prompt, "expected": exp, "subcategory": sub,
            "difficulty": "easy" if variant == 0 else "medium",
            "source": "cge_ua_logic", "eval_method": "contains_keyword",
            "paraphrases": [],
        })
    return items

def _build_grammar_items(limit: int = 60) -> list[dict]:
    prompts = [
        ("Привіт! Як твої справи?", "привіт", "dialogue_greeting"),
        ("Виправ помилку в реченні: «Я йду до школи завтрашній».", "завтра", "grammar_fix"),
        ("Постав слово «книга» у множині.", "книги", "morphology"),
        ("Постав слово «кіт» у родовому відмінку (кого? чого?).", "кота", "morphology"),
        ("Доповни ввічливу відповідь: «Дякую за допомогу!» — ...", "будь ласка", "dialogue_polite"),
        ("Який антонім до слова «день»?", "ніч", "antonym"),
        ("Який антонім до слова «холодний»?", "гарячий", "antonym"),
        ("Утвори минулий час від дієслова «читати» (він).", "читав", "morphology"),
        ("Поясни одним реченням, навіщо потрібен сон.", "відпочинок", "coherence"),
        ("Привітайся і представся коротко українською.", "привіт", "dialogue_intro"),
    ]
    items = []
    for i in range(limit):
        p, exp, sub = prompts[i % len(prompts)]
        variant = i // len(prompts)
        prompt = p if variant == 0 else f"Відповідай грамотно українською: {p}"
        items.append({
            "prompt": prompt, "expected": exp, "subcategory": sub,
            "difficulty": "easy" if variant == 0 else "medium",
            "source": "cge_ua_grammar", "eval_method": "contains_keyword",
            "paraphrases": [],
        })
    return items

def build_benchmark_v1(seed: int = 42) -> dict:
    update_phase_status(1, "Виконується")
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    categories = {
        "pokemon": _load_pokemon_items(60),
        "synonyms_paraphrase": _build_synonyms_items(60),
        "logic": _build_logic_items(60),
        "ua_grammar_dialogue": _build_grammar_items(60),
    }

    all_records = []
    idx = 1
    for cat_name, items in categories.items():
        rng.shuffle(items)
        for pos, item in enumerate(items):
            split = "diagnostic" if pos < 30 else ("validation" if pos < 45 else "held_out")
            all_records.append({
                "id": f"B1-{idx:04d}",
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
        "version": "1.0",
        "created_at": datetime.now().isoformat(),
        "seed": seed,
        "total_items": len(all_records),
        "splits": {"diagnostic": 120, "validation": 60, "held_out": 60},
        "categories": {k: len(v) for k, v in categories.items()},
        "file": str(jsonl_path),
    }
    (BENCH_DIR / "benchmark_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (BENCH_DIR / "benchmark_quality_report.md").write_text(
        f"# Benchmark v1 Quality Report\\n\\n"
        f"- **Створено:** {meta['created_at']}\\n"
        f"- **Загальна кількість:** {meta['total_items']} прикладів\\n"
        f"- **Поділ:** 120 diagnostic / 60 validation / 60 held_out\\n"
        f"- **Категорії:** Pokémon (60), Синоніми (60), Логіка (60), Граматика та діалоги (60)\\n",
        encoding="utf-8",
    )

    update_phase_status(1, "Успішно")
    return meta
""", encoding="utf-8")

# 2. Оновлення app/main.py — додаємо панель Фази 1
main_py = BASE_DIR / "app/main.py"
code = main_py.read_text(encoding="utf-8")

if "build_benchmark_v1" not in code:
    code = code.replace(
        "from core.model_registry import run_phase_0_audit",
        "from core.model_registry import run_phase_0_audit\nfrom benchmark.builder import build_benchmark_v1",
    )
    phase1_ui = """        # Панель швидкого запуску Фази 1
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-4 gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                with ui.column().classes("gap-0"):
                    ui.label("Фаза 1 — Benchmark Engine").classes("text-base font-semibold text-white")
                    ui.label("240 українських завдань: 120 diagnostic / 60 validation / 60 held-out").classes("text-xs text-gray-400")
                bench_btn = ui.button("Створити Benchmark v1", color="blue").classes("h-10 px-5")
            bench_result = ui.label("").classes("text-xs text-gray-300")

        # Дорожня карта виконання"""
    code = code.replace("        # Дорожня карта виконання", phase1_ui)

    phase1_handler = """        async def handle_phase_1():
            bench_btn.disable()
            bench_result.set_text("Генерація 240 прикладів (із залученням pokedex.json)...")
            render_roadmap()
            try:
                meta = await asyncio.to_thread(build_benchmark_v1)
                bench_result.set_text(
                    f"Готово! Створено {meta['total_items']} завдань → ~/CGE_DATA/benchmarks/benchmark_v1.jsonl"
                )
                ui.notify("Фаза 1 успішно завершена!", type="positive")
            except Exception as e:
                bench_result.set_text(f"Помилка: {e}")
                ui.notify(f"Помилка Benchmark Engine: {e}", type="negative")
            finally:
                bench_btn.enable()
                render_roadmap()

        bench_btn.on_click(handle_phase_1)
        audit_btn.on_click(handle_phase_0)"""
    code = code.replace("        audit_btn.on_click(handle_phase_0)", phase1_handler)
    main_py.write_text(code, encoding="utf-8")

print("✅ Фазу 1 (Benchmark Engine) додано в CGE Studio!")
