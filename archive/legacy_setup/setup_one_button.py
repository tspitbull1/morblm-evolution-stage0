from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

(BASE_DIR / "app/main.py").write_text("""import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nicegui import ui
from analyst.export import run_phase_8_analyst
from benchmark.builder import build_benchmark_v1
from benchmark.evaluator import run_baseline_evaluation
from benchmark.sparring import run_sparring_v02
from core.model_registry import run_phase_0_audit
from core.resource_monitor import get_system_metrics
from database.repository import get_phases, get_stats, init_db
from diagnostics.geometry import run_phase_3_diagnostics
from donors.alignment import run_phase_7_donor_alignment
from interventions.lab import run_phase_6_lab
from interventions.recurrent import run_phase_4_iterative
from models.morb.creator import run_phase_5_create_morblm
from optimization.controller import run_phase_9_optimize

init_db()
DATA_DIR = Path.home() / "CGE_DATA"

STATUS_COLORS = {
    "Очікує": "text-gray-400",
    "Виконується": "text-amber-400 font-semibold",
    "Успішно": "text-emerald-400 font-semibold",
    "Помилка": "text-rose-400 font-semibold",
}

REPORTS = {
    "⚔️ Спаринг (Головний)": DATA_DIR / "knowledge_base/Sparring_Report_v02.md",
    "📊 Baseline (Фаза 2)": DATA_DIR / "experiments/EXP-BASE-001/GuppyLM_Baseline_Report.md",
    "📐 Геометрія (Фаза 3)": DATA_DIR / "experiments/EXP-DIAG-001/GuppyLM_Geometry_Report.md",
    "🧪 Лабораторія (Фаза 6)": DATA_DIR / "experiments/EXP-LAB-001/Intervention_Comparison_Report.md",
    "🧬 Донор Lapa (Фаза 7)": DATA_DIR / "donor_analysis/EXP-DONOR-001/Donor_Alignment_Report.md",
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

        # Монітор CPU / RAM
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

        # ОДНА ГОЛОВНА ПАНЕЛЬ ЗАПУСКУ
        with ui.card().classes("w-full bg-[#14171d] border border-emerald-800/60 rounded-2xl p-5 gap-3"):
            ui.label("Автономний дослідницький цикл (Фази 0 → 9 + Спаринг)").classes("text-lg font-bold text-white")
            with ui.grid(columns=2).classes("w-full gap-3"):
                path_input = ui.input(label="Папка GuppyLM", value=str(Path.home() / "guppylm"))
                donor_input = ui.input(label="Донор / Аналітик (Ollama)", value="lapa:latest")

            run_full_btn = ui.button("▶ ЗАПУСТИТИ ПОВНИЙ ЦИКЛ (ФАЗИ 0 → 9 + СПАРИНГ)", color="emerald").classes(
                "w-full h-12 text-base font-bold"
            )
            log_box = ui.log(max_lines=50).classes(
                "w-full h-48 bg-[#0b0d10] border border-gray-800 rounded-xl p-2 text-xs font-mono text-gray-300"
            )

        # ПЕРЕГЛЯДАЧ ЗВІТІВ У БРАУЗЕРІ
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-5 gap-3"):
            ui.label("📄 Лабораторні звіти (перегляд у браузері)").classes("text-lg font-bold text-white")
            with ui.row().classes("w-full flex-wrap gap-2"):
                report_title = ui.label("Оберіть звіт або запустіть цикл").classes("text-xs text-gray-400 w-full")
                report_view = ui.markdown("*Звіт з'явиться тут автоматично після завершення циклу.*").classes(
                    "w-full bg-[#0b0d10] border border-gray-800 rounded-xl p-4 text-sm overflow-x-auto"
                )

            def open_report(name: str):
                p = REPORTS[name]
                if p.exists():
                    report_title.set_text(f"Файл: {p}")
                    report_view.set_content(p.read_text(encoding="utf-8"))
                else:
                    report_title.set_text(f"Файл ще не створено: {p}")
                    report_view.set_content("*Цей звіт ще не згенеровано. Запустіть повний цикл.*")

            with ui.row().classes("w-full flex-wrap gap-2"):
                for r_name in REPORTS:
                    ui.button(r_name, on_click=lambda n=r_name: open_report(n)).props("outline size=sm")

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

        async def handle_full_cycle():
            run_full_btn.disable()
            log_box.clear()
            try:
                log_box.push("[Фаза 0] Аудит GuppyLM...")
                m0 = await asyncio.to_thread(run_phase_0_audit, path_input.value)
                log_box.push(f"  ✓ Параметрів: {m0['params_count']:,}")
                refresh_ui()

                log_box.push("[Фаза 1] Оновлення Benchmark v1.1 (eval.jsonl + контроль)...")
                m1 = await asyncio.to_thread(build_benchmark_v1)
                log_box.push(f"  ✓ Створено {m1['total_items']} завдань ({m1['categories']})")
                refresh_ui()

                log_box.push("[Фаза 2] Базова оцінка GuppyLM (240 завдань)...")
                m2 = await asyncio.to_thread(run_baseline_evaluation)
                log_box.push(f"  ✓ Точність: {m2['overall_accuracy']}% | {m2['avg_tok_per_sec']} tok/s")
                refresh_ui()

                log_box.push("[Фаза 3] Геометрична діагностика (норми, Effective Rank, LASER)...")
                m3 = await asyncio.to_thread(run_phase_3_diagnostics)
                log_box.push(f"  ✓ Base loss: {m3['base_loss_20']} | LASER 50%: {m3['laser_last_ffn_down']['keep_50pct']['loss']}")
                refresh_ui()

                log_box.push("[Фаза 4] Iterative Computation...")
                m4 = await asyncio.to_thread(run_phase_4_iterative)
                log_box.push(f"  ✓ R1: {m4['runs']['R1_standard']['avg_loss']} | R2 (+норма): {m4['runs']['R2_1extra_norm']['avg_loss']}")
                refresh_ui()

                log_box.push("[Фаза 5] Клонування GuppyLM → MorbLM v0.1...")
                await asyncio.to_thread(run_phase_5_create_morblm)
                log_box.push("  ✓ MorbLM_v0.1 створено (SHA-256 ідентичний)")
                refresh_ui()

                log_box.push("[Фаза 6] Structural Intervention Lab...")
                m6 = await asyncio.to_thread(run_phase_6_lab)
                best = m6["best_intervention"]
                log_box.push(f"  ✓ Найкращий метод: {best['method']} (Δ={best['delta']:+.4f})")
                refresh_ui()

                log_box.push(f"[Фаза 7] Порівняння з донором ({donor_input.value})...")
                m7 = await asyncio.to_thread(run_phase_7_donor_alignment, donor_input.value)
                log_box.push(f"  ✓ GuppyLM: {m7['guppy_accuracy']}% | {donor_input.value}: {m7['donor_accuracy']}%")
                refresh_ui()

                log_box.push("[Фаза 8] External Analyst...")
                m8 = await asyncio.to_thread(run_phase_8_analyst, donor_input.value)
                log_box.push(f"  ✓ Джерело: {m8['source']} | Метод: {m8['recommendation']['target_method']}")
                refresh_ui()

                log_box.push("[Фаза 9] Self-Optimization Controller (assistant-only loss → MorbLM v0.2)...")
                m9 = await asyncio.to_thread(run_phase_9_optimize)
                log_box.push(
                    f"  ✓ Val: {m9['val_loss_before']} → {m9['val_loss_after']} | "
                    f"Held-out: {m9['heldout_loss_before']} → {m9['heldout_loss_after']} | {m9['promoted_model']}"
                )
                refresh_ui()

                log_box.push("[СПАРИНГ] Фінальний спаринг GuppyLM vs MorbLM v0.2 (240 завдань)...")
                sp = await asyncio.to_thread(run_sparring_v02)
                log_box.push(
                    f"  ✓ GuppyLM: {sp['guppy_acc']}% | MorbLM v0.2: {sp['morb_acc']}% (Δ={sp['delta_acc']:+.2f} п.п.)"
                )
                log_box.push("=== ПОВНИЙ ЦИКЛ ЗАВЕРШЕНО! Звіт відкрито нижче. ===")
                open_report("⚔️ Спаринг (Головний)")
                refresh_ui()
                ui.notify("Повний цикл завершено! Звіт відкрито в браузері.", type="positive")
            except Exception as e:
                log_box.push(f"❌ ПОМИЛКА: {e}")
                ui.notify(f"Помилка: {e}", type="negative")
                refresh_ui()
            finally:
                run_full_btn.enable()

        run_full_btn.on_click(handle_full_cycle)
        refresh_ui()
        open_report("⚔️ Спаринг (Головний)")

        def update_metrics():
            m = get_system_metrics()
            cpu_lbl.set_text(f"CPU: {m['cpu_percent']:.1f}%")
            ram_lbl.set_text(f"RAM: {m['ram_used_gb']} / {m['ram_total_gb']} GB ({m['ram_percent']}%)")

        ui.timer(2.0, update_metrics)

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CGE Studio", host="0.0.0.0", port=8090, reload=False, show=False)
""", encoding="utf-8")

print("✅ Єдина кнопка (Фази 0 → 9 + Спаринг) та переглядач звітів у браузері готові!")
