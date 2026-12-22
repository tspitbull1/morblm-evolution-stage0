from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

# 1. diagnostics/geometry.py (Фаза 3: Норми, Ефективний ранг, LASER)
(BASE_DIR / "diagnostics/geometry.py").write_text("""import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from database.repository import get_conn, update_phase_status
from models.guppy.loader import load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

def _effective_rank(mat: np.ndarray) -> float:
    # mat: [N, D]
    mat = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-9]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    entropy = -np.sum(p * np.log(p + 1e-12))
    return float(np.exp(entropy))

def _eval_avg_loss(model, config, tokenizer, prompts: list[str]) -> float:
    losses = []
    with torch.no_grad():
        for p in prompts:
            ids = tokenizer.encode(p).ids[: config.max_seq_len]
            if len(ids) < 3:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = torch.tensor([ids[1:]], dtype=torch.long)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0

def run_phase_3_diagnostics(ckpt_path: str | None = None) -> dict:
    update_phase_status(3, "Виконується")
    model, config, tokenizer, weight_path = load_guppy(ckpt_path)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:40]

    # Збір активацій по всіх блоках через forward hooks
    layer_acts = {i: [] for i in range(len(model.blocks))}
    hooks = []

    def make_hook(idx):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            # беремо останній токен [D]
            layer_acts[idx].append(t[0, -1, :].detach().cpu().float().numpy())
        return _hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        for p in diag_prompts:
            ids = tokenizer.encode(p).ids[: config.max_seq_len]
            if not ids:
                continue
            x = torch.tensor([ids], dtype=torch.long)
            _ = model(x)

    for h in hooks:
        h.remove()

    layer_stats = {}
    for i, vecs in layer_acts.items():
        mat = np.stack(vecs, axis=0)
        norms = np.linalg.norm(mat, axis=1)
        # середня попарна косинусна схожість (індикатор злипання простору)
        normed = mat / (norms[:, None] + 1e-9)
        sim_mat = normed @ normed.T
        n = sim_mat.shape[0]
        avg_cos = float((sim_mat.sum() - n) / max(n * (n - 1), 1))
        layer_stats[f"block_{i}"] = {
            "mean_norm": round(float(norms.mean()), 3),
            "std_norm": round(float(norms.std()), 3),
            "effective_rank": round(_effective_rank(mat), 2),
            "avg_cosine_sim": round(avg_cos, 4),
        }

    # Тест LASER (SVD-очищення останнього MLP ffn.down без навчання)
    base_loss = _eval_avg_loss(model, config, tokenizer, diag_prompts[:20])
    target_w = model.blocks[-1].ffn.down.weight
    orig_w = target_w.data.clone()

    laser_results = {}
    U, S, Vh = torch.linalg.svd(orig_w.float(), full_matrices=False)
    for keep_ratio in (0.75, 0.50, 0.25):
        k = max(1, int(len(S) * keep_ratio))
        approx = (U[:, :k] * S[:k]) @ Vh[:k, :]
        target_w.data.copy_(approx.to(orig_w.dtype))
        l_val = _eval_avg_loss(model, config, tokenizer, diag_prompts[:20])
        laser_results[f"keep_{int(keep_ratio*100)}pct"] = {
            "loss": round(l_val, 4),
            "delta_vs_base": round(l_val - base_loss, 4),
        }
    target_w.data.copy_(orig_w)

    exp_id = "EXP-DIAG-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_id": exp_id,
        "audited_at": datetime.now().isoformat(),
        "prompts_used": len(diag_prompts),
        "base_loss_20": round(base_loss, 4),
        "layers": layer_stats,
        "laser_last_ffn_down": laser_results,
    }
    (exp_dir / "geometry_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# GuppyLM Geometry Report (Фаза 3)",
        "",
        f"- **Дата:** {summary['audited_at']}",
        f"- **Базовий loss (20 фраз):** `{summary['base_loss_20']}`",
        "",
        "## Геометрія шарів",
        "| Шар | Сер. норма | Std норми | Ефективний ранг | Сер. Cosine Sim |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k, v in layer_stats.items():
        lines.append(f"| {k} | {v['mean_norm']} | {v['std_norm']} | {v['effective_rank']} | {v['avg_cosine_sim']} |")

    lines += ["", "## Тест LASER (SVD останнього FFN без навчання)", "| Збережено компонент | Loss | Зміна (Δ) |", "| :--- | :---: | :---: |"]
    for k, v in laser_results.items():
        lines.append(f"| {k} | {v['loss']} | {v['delta_vs_base']:+.4f} |")

    (exp_dir / "GuppyLM_Geometry_Report.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 3, 'GuppyLM', 'Діагностика норм, ефективного рангу та LASER', 'diagnostic_laser', 'Успішно', ?, 'Спостереження')\"\"\",
            (exp_id, json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(3, "Успішно")
    return summary
""", encoding="utf-8")

# 2. interventions/recurrent.py (Фаза 4: Iterative Computation + Norm Preservation)
(BASE_DIR / "interventions/recurrent.py").write_text("""import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from database.repository import get_conn, update_phase_status
from models.guppy.loader import load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"

def _eval_recurrent(model, config, tokenizer, prompts: list[str], extra_passes: int, keep_norm: bool) -> dict:
    last_block = model.blocks[-1]
    in_extra = {"active": False}

    def _hook(_mod, _inp, out):
        if in_extra["active"] or extra_passes <= 0:
            return out
        in_extra["active"] = True
        try:
            h = out[0] if isinstance(out, tuple) else out
            orig_norm = h.norm(dim=-1, keepdim=True)
            cur = h
            for _ in range(extra_passes):
                nxt = last_block(cur)
                cur = nxt[0] if isinstance(nxt, tuple) else nxt
                if keep_norm:
                    cur = cur * (orig_norm / (cur.norm(dim=-1, keepdim=True) + 1e-6))
            return (cur,) + out[1:] if isinstance(out, tuple) else cur
        finally:
            in_extra["active"] = False

    handle = last_block.register_forward_hook(_hook)
    losses = []
    try:
        with torch.no_grad():
            for p in prompts:
                ids = tokenizer.encode(p).ids[: config.max_seq_len]
                if len(ids) < 3:
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long)
                y = torch.tensor([ids[1:]], dtype=torch.long)
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                losses.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()))
    finally:
        handle.remove()

    return {"avg_loss": round(float(np.mean(losses)) if losses else 0.0, 4)}

def run_phase_4_iterative(ckpt_path: str | None = None) -> dict:
    update_phase_status(4, "Виконується")
    model, config, tokenizer, _ = load_guppy(ckpt_path)
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:25]

    runs = {
        "R1_standard": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=0, keep_norm=False),
        "R2_1extra_raw": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=1, keep_norm=False),
        "R2_1extra_norm": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=1, keep_norm=True),
        "R3_2extra_norm": _eval_recurrent(model, config, tokenizer, prompts, extra_passes=2, keep_norm=True),
    }

    exp_id = "EXP-ITER-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    summary = {"exp_id": exp_id, "tested_at": datetime.now().isoformat(), "prompts_used": len(prompts), "runs": runs}
    (exp_dir / "iterative_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    base_l = runs["R1_standard"]["avg_loss"]
    lines = [
        "# Iterative Computation Report (Фаза 4)",
        "",
        "| Режим | Avg Loss | Δ vs R1 |",
        "| :--- | :---: | :---: |",
    ]
    for name, r in runs.items():
        lines.append(f"| {name} | {r['avg_loss']} | {r['avg_loss'] - base_l:+.4f} |")
    (exp_dir / "Iterative_Computation_Report.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 4, 'GuppyLM', 'Перевірка повторного проходу через останній блок зі збереженням норми', 'recurrent_inference', 'Успішно', ?, 'Спостереження')\"\"\",
            (exp_id, json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(4, "Успішно")
    return summary
""", encoding="utf-8")

# 3. models/morb/creator.py (Фаза 5: Клонування GuppyLM -> MorbLM v0.1)
(BASE_DIR / "models/morb/creator.py").write_text("""import json
import shutil
from datetime import datetime
from pathlib import Path

from core.model_registry import inspect_weights, sha256_file
from database.repository import register_model, update_phase_status

DATA_MORB = Path.home() / "CGE_DATA" / "models" / "MorbLM"
GUPPY_BEST = Path.home() / "guppylm" / "checkpoints" / "best_model.pt"

def run_phase_5_create_morblm(source_ckpt: str | None = None) -> dict:
    update_phase_status(5, "Виконується")
    src = Path(source_ckpt) if source_ckpt else GUPPY_BEST
    if not src.exists():
        update_phase_status(5, "Помилка")
        raise FileNotFoundError(f"Не знайдено еталонний чекпоінт: {src}")

    DATA_MORB.mkdir(parents=True, exist_ok=True)
    dst = DATA_MORB / "MorbLM_v0.1.pt"
    shutil.copy2(src, dst)

    src_hash = sha256_file(src)
    dst_hash = sha256_file(dst)
    if src_hash != dst_hash:
        update_phase_status(5, "Помилка")
        raise RuntimeError("Помилка перевірки тотожності ваг (SHA-256 не збігається)!")

    info = inspect_weights(dst)
    manifest = {
        "model_id": "MorbLM_v0.1",
        "parent_model": "GuppyLM",
        "parent_checkpoint": str(src),
        "created_at": datetime.now().isoformat(),
        "weight_path": str(dst),
        "sha256": dst_hash,
        "identical_to_parent": True,
        "params_count": info["params_count"],
        "branches": ["MorbLM-A (compatible)", "MorbLM-B (experimental_arch)"],
    }
    manifest_path = DATA_MORB / "MorbLM_v0.1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    register_model(
        model_id="MorbLM_v0.1",
        role="Експериментальна",
        path=str(dst),
        sha256=dst_hash,
        params_count=info["params_count"],
        manifest_path=str(manifest_path),
    )

    update_phase_status(5, "Успішно")
    return manifest
""", encoding="utf-8")

# 4. Оновлений app/main.py з ОДНІЄЮ кнопкою "Запустити все по порядку (Фази 0 -> 5)"
(BASE_DIR / "app/main.py").write_text("""import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nicegui import ui
from benchmark.builder import build_benchmark_v1
from benchmark.evaluator import run_baseline_evaluation
from core.model_registry import run_phase_0_audit
from core.resource_monitor import get_system_metrics
from database.repository import get_phases, get_stats, init_db
from diagnostics.geometry import run_phase_3_diagnostics
from interventions.recurrent import run_phase_4_iterative
from models.morb.creator import run_phase_5_create_morblm

init_db()

STATUS_COLORS = {
    "Очікує": "text-gray-400",
    "Виконується": "text-amber-400 font-semibold",
    "Успішно": "text-emerald-400 font-semibold",
    "Помилка": "text-rose-400 font-semibold",
}

@ui.page("/")
def dashboard():
    ui.dark_mode().enable()
    ui.query("body").style("background-color: #0b0d10; color: #e5e7eb;")

    with ui.column().classes("w-full max-w-4xl mx-auto p-4 sm:p-6 gap-5"):
        # Шапка
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label("CGE Studio").classes("text-3xl font-bold text-white tracking-tight")
                ui.label("Research & Optimization Center • v1.0").classes("text-sm text-gray-400")
            ui.badge("Локальний CPU-режим", color="emerald").classes("text-xs px-3 py-1")

        # Живий монітор CPU / RAM
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-xl p-3"):
            with ui.row().classes("w-full items-center justify-between text-xs text-gray-300"):
                cpu_lbl = ui.label("CPU: --%")
                ram_lbl = ui.label("RAM: -- / -- GB (ліміт CGE: 22 GB)")

        # 4 головні картки
        stats = get_stats()
        with ui.grid(columns=2).classes("w-full gap-4"):
            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Еталонна модель").classes("text-xs text-gray-400")
                ui.label("GuppyLM").classes("text-xl font-bold text-white mt-1")
                ui.badge("Захищена", color="teal").classes("mt-2 w-fit")

            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Робоча модель").classes("text-xs text-gray-400")
                ui.label("MorbLM").classes("text-xl font-bold text-white mt-1")
                ui.badge("Експериментальна", color="blue").classes("mt-2 w-fit")

            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Експерименти").classes("text-xs text-gray-400")
                exp_lbl = ui.label(str(stats["total_experiments"])).classes("text-3xl font-bold text-white mt-1")
                ui.label("Зареєстровано в SQLite").classes("text-xs text-gray-500 mt-1")

            with ui.card().classes("bg-[#14171d] border border-gray-800 rounded-2xl p-4"):
                ui.label("Підтверджені зміни").classes("text-xs text-gray-400")
                conf_lbl = ui.label(str(stats["confirmed_changes"])).classes("text-3xl font-bold text-white mt-1")
                ui.label("Пройшли контрольні тести").classes("text-xs text-gray-500 mt-1")

        # ЄДИНА ПАНЕЛЬ АВТОМАТИЧНОГО ЗАПУСКУ
        with ui.card().classes("w-full bg-[#14171d] border border-emerald-800/60 rounded-2xl p-5 gap-3"):
            ui.label("Автоматичний дослідницький цикл (Фази 0 → 5)").classes("text-lg font-bold text-white")
            path_input = ui.input(
                label="Шлях до папки GuppyLM",
                value=str(Path.home() / "guppylm"),
            ).classes("w-full")
            run_all_btn = ui.button("▶ ЗАПУСТИТИ ВСЕ ПО ПОРЯДКУ (ФАЗИ 0 → 5)", color="emerald").classes(
                "w-full h-12 text-base font-bold"
            )
            log_box = ui.log(max_lines=30).classes("w-full h-44 bg-[#0b0d10] border border-gray-800 rounded-xl p-2 text-xs font-mono text-gray-300")

        # Дорожня карта
        ui.label("Дорожня карта виконання").classes("text-lg font-bold text-white mt-2")
        roadmap_container = ui.column().classes("w-full gap-2")

        def refresh_ui():
            s = get_stats()
            exp_lbl.set_text(str(s["total_experiments"]))
            conf_lbl.set_text(str(s["confirmed_changes"]))
            roadmap_container.clear()
            with roadmap_container:
                for p in get_phases():
                    with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-xl px-4 py-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-3"):
                                ui.label(str(p["phase_id"])).classes(
                                    "w-7 h-7 flex items-center justify-center rounded-lg bg-[#1e232d] text-gray-200 font-bold text-sm"
                                )
                                ui.label(p["name"]).classes("text-sm sm:text-base text-gray-100 font-medium")
                            color_cls = STATUS_COLORS.get(p["status"], "text-gray-400")
                            ui.label(p["status"]).classes(f"text-xs sm:text-sm {color_cls}")

        async def handle_run_all():
            run_all_btn.disable()
            log_box.clear()
            try:
                log_box.push("[Фаза 0] Аудит GuppyLM...")
                m0 = await asyncio.to_thread(run_phase_0_audit, path_input.value)
                log_box.push(f"  ✓ Параметрів: {m0['params_count']:,} | Файлів ваг: {len(m0['weight_files_found'])}")
                refresh_ui()

                log_box.push("[Фаза 1] Створення Benchmark v1 (240 завдань)...")
                m1 = await asyncio.to_thread(build_benchmark_v1)
                log_box.push(f"  ✓ Створено {m1['total_items']} прикладів")
                refresh_ui()

                log_box.push("[Фаза 2] Базова оцінка GuppyLM (240 завдань на CPU, зачекайте ~30-60 с)...")
                m2 = await asyncio.to_thread(run_baseline_evaluation)
                log_box.push(f"  ✓ Точність: {m2['overall_accuracy']}% | Швидкість: {m2['avg_tok_per_sec']} tok/s | Час: {m2['total_time_sec']} с")
                refresh_ui()

                log_box.push("[Фаза 3] Геометрична діагностика (норми, ефективний ранг, LASER)...")
                m3 = await asyncio.to_thread(run_phase_3_diagnostics)
                log_box.push(f"  ✓ Базовий loss: {m3['base_loss_20']} | LASER 50%: {m3['laser_last_ffn_down']['keep_50pct']['loss']}")
                refresh_ui()

                log_box.push("[Фаза 4] Iterative Computation (повторний прохід через останній блок)...")
                m4 = await asyncio.to_thread(run_phase_4_iterative)
                r1 = m4["runs"]["R1_standard"]["avg_loss"]
                r2 = m4["runs"]["R2_1extra_norm"]["avg_loss"]
                log_box.push(f"  ✓ R1 (стандарт): {r1} | R2 (+1 прохід + норма): {r2}")
                refresh_ui()

                log_box.push("[Фаза 5] Клонування GuppyLM → MorbLM v0.1...")
                m5 = await asyncio.to_thread(run_phase_5_create_morblm)
                log_box.push(f"  ✓ MorbLM_v0.1 створено! SHA-256 збігається з еталоном.")
                refresh_ui()

                log_box.push("=== УСІ ФАЗИ (0 → 5) УСПІШНО ЗАВЕРШЕНІ! ===")
                ui.notify("Цикл 0 → 5 успішно завершено!", type="positive")
            except Exception as e:
                log_box.push(f"❌ ПОМИЛКА: {e}")
                ui.notify(f"Помилка: {e}", type="negative")
                refresh_ui()
            finally:
                run_all_btn.enable()

        run_all_btn.on_click(handle_run_all)
        refresh_ui()

        def update_metrics():
            m = get_system_metrics()
            cpu_lbl.set_text(f"CPU: {m['cpu_percent']:.1f}%")
            ram_lbl.set_text(f"RAM: {m['ram_used_gb']} / {m['ram_total_gb']} GB ({m['ram_percent']}%)")

        ui.timer(2.0, update_metrics)

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CGE Studio", host="0.0.0.0", port=8090, reload=False, show=False)
""", encoding="utf-8")

print("✅ Єдиний конвеєр (Фази 0 → 5) готовий!")
