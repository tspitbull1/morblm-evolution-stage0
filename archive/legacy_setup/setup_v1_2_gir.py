from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"
(BASE_DIR / "research").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "research/__init__.py").touch()
(BASE_DIR / "experiments").mkdir(parents=True, exist_ok=True)
(BASE_DIR / "experiments/__init__.py").touch()

# 1. research/geometric_intelligence.py — Модуль Geometric Intelligence Research (GIR)
(BASE_DIR / "research/geometric_intelligence.py").write_text("""import numpy as np
import torch
from donors.alignment import _linear_cka
from models.guppy.loader import format_chatml

def _effective_rank(mat: np.ndarray) -> float:
    mat = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-9]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))

def _redundancy_top_k(mat: np.ndarray, k: int = 8) -> float:
    mat = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(mat, compute_uv=False)
    e = s ** 2
    tot = e.sum()
    return float(e[:k].sum() / tot) if tot > 1e-12 else 0.0

def capture_all_blocks(model, config, tokenizer, prompts: list[str], extra_hooks: list | None = None) -> dict[int, np.ndarray]:
    acts = {i: [] for i in range(len(model.blocks))}
    handles = []

    def _make_cap(idx):
        def _h(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            acts[idx].append(t[0, -1, :].detach().cpu().float().numpy())
        return _h

    for i, blk in enumerate(model.blocks):
        handles.append(blk.register_forward_hook(_make_cap(i)))

    ext_handles = []
    if extra_hooks:
        for mod, fn in extra_hooks:
            ext_handles.append(mod.register_forward_hook(fn))

    try:
        with torch.no_grad():
            for p in prompts:
                ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
                if ids:
                    _ = model(torch.tensor([ids], dtype=torch.long))
    finally:
        for h in handles + ext_handles:
            h.remove()

    return {i: np.stack(v, axis=0) for i, v in acts.items() if v}

def profile_model_geometry(model, config, tokenizer, prompts: list[str], extra_hooks: list | None = None) -> tuple[dict, dict[int, np.ndarray]]:
    # Основні активації
    acts = capture_all_blocks(model, config, tokenizer, prompts, extra_hooks=extra_hooks)
    # Збурені (перефразовані) запити для вимірювання семантичної стабільності
    perturbed = [f"Скажи будь ласка: {p}" for p in prompts]
    acts_pert = capture_all_blocks(model, config, tokenizer, perturbed, extra_hooks=extra_hooks)

    profile = {}
    for i, mat in acts.items():
        norms = np.linalg.norm(mat, axis=1)
        normed = mat / (norms[:, None] + 1e-9)
        sim = normed @ normed.T
        n = sim.shape[0]
        avg_cos = float((sim.sum() - n) / max(n * (n - 1), 1))

        # Семантична стабільність: середня косинусна схожість між оригіналом і перефразуванням
        p_mat = acts_pert[i]
        p_normed = p_mat / (np.linalg.norm(p_mat, axis=1, keepdims=True) + 1e-9)
        stab = float(np.mean(np.sum(normed * p_normed, axis=1)))

        profile[f"block_{i}"] = {
            "mean_norm": round(float(norms.mean()), 3),
            "effective_rank": round(_effective_rank(mat), 2),
            "avg_cosine_sim": round(avg_cos, 4),
            "redundancy_top8": round(_redundancy_top_k(mat, 8), 4),
            "semantic_stability": round(stab, 4),
        }
    return profile, acts

def compute_convergence_cka(acts_a: dict[int, np.ndarray], acts_b: dict[int, np.ndarray]) -> dict[str, float]:
    out = {}
    for i in acts_a:
        if i in acts_b:
            out[f"block_{i}"] = round(_linear_cka(acts_a[i], acts_b[i]), 4)
    return out
""", encoding="utf-8")

# 2. experiments/v03_pipeline.py — Чистий 5-етапний експеримент v0.3 + GIR
(BASE_DIR / "experiments/v03_pipeline.py").write_text("""import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark.evaluator import _score_item
from core.model_registry import sha256_file
from database.repository import get_conn
from models.guppy.loader import format_chatml, generate_reply, load_guppy
from research.geometric_intelligence import compute_convergence_cka, profile_model_geometry

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
GUPPY_CKPT = Path.home() / "guppylm" / "checkpoints" / "best_model.pt"
MORB_V2 = DATA_DIR / "validated_models" / "MorbLM_v0.2_LASER_win.pt"
if not MORB_V2.exists():
    MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(Path.home() / "CGE-Studio")).decode().strip()
    except Exception:
        return "unknown"

def _make_angular_hook(target_dir: torch.Tensor, theta_val: float):
    if abs(theta_val) < 1e-6:
        return None
    theta = torch.tensor(theta_val, dtype=torch.float32)
    c, s = torch.cos(theta), torch.sin(theta)
    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        proj_scalar = (h @ target_dir).unsqueeze(-1)
        proj = proj_scalar * target_dir
        orth = h - proj
        orth_norm = orth.norm(dim=-1, keepdim=True)
        orth_dir = orth / (orth_norm + 1e-6)
        mask = (proj_scalar > 0).float()
        h_rot = proj_scalar * (c * target_dir - s * orth_dir) + orth_norm * (s * target_dir + c * orth_dir)
        h2 = mask * h_rot + (1.0 - mask) * h
        return (h2,) + out[1:] if isinstance(out, tuple) else h2
    return _hook

def _eval_accuracy_with_hooks(model, config, tokenizer, items: list[dict], hooks: list | None = None) -> tuple[float, list[dict]]:
    handles = []
    if hooks:
        for mod, fn in hooks:
            if fn is not None:
                handles.append(mod.register_forward_hook(fn))
    hits = 0
    recs = []
    try:
        for it in items:
            gen = generate_reply(model, config, tokenizer, it["prompt"], max_new_tokens=36)
            ok = _score_item(gen["text"], it["expected"], it.get("eval_method", "contains_keyword"))
            hits += int(ok)
            recs.append({"id": it["id"], "category": it["category"], "prompt": it["prompt"], "expected": it["expected"], "reply": gen["text"], "ok": ok})
    finally:
        for h in handles:
            h.remove()
    acc = round((hits / len(items)) * 100, 2) if items else 0.0
    return acc, recs

def _classify_error(rec: dict) -> str:
    rep = rec["reply"].strip()
    exp = rec["expected"].strip()
    if len(rep) < 4 or "" in rep or len(set(rep.split())) <= max(1, len(rep.split()) // 3):
        return "генераційна"
    if rec["category"] == "general_control":
        return "фактична"
    if any(w in rep.lower() for w in ("картк", "атак", "hp", "покемон")) and not any(w in exp.lower() for w in ("картк", "атак", "hp", "покемон")):
        return "контекстна"
    if len(rep) > 15 and any(e in rep for e in ("⚡", "🍎", "🌊", "✨", "🌿")):
        return "стилістична"
    return "семантична"

def run_v03_gir_experiment(progress_cb=None) -> dict:
    def log(msg: str):
        if progress_cb:
            progress_cb(msg)

    torch.manual_seed(42)
    np.random.seed(42)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_items = [it for it in items if it.get("split") == "diagnostic"]
    val_items = [it for it in items if it.get("split") == "validation"]
    held_items = [it for it in items if it.get("split") == "held_out"]
    gir_prompts = [it["prompt"] for it in diag_items[:24]]

    # === ЕТАП 1: Відтворюваність v0.2 ===
    log("[Етап 1/5] Фіксація відтворюваності v0.2 (seed, SHA-256, Git, геометрія)...")
    repro = {
        "timestamp": datetime.now().isoformat(),
        "seed": 42,
        "git_commit": _git_commit(),
        "decoding": {"strategy": "greedy", "max_new_tokens": 36},
        "hashes": {
            "GuppyLM": sha256_file(GUPPY_CKPT),
            "MorbLM_v0.2": sha256_file(MORB_V2),
            "benchmark_v1": sha256_file(BENCH_FILE),
        },
        "splits": {"diagnostic": len(diag_items), "validation": len(val_items), "held_out": len(held_items)},
    }

    g_model, g_cfg, g_tok, _ = load_guppy(GUPPY_CKPT)
    m2_model, m2_cfg, m2_tok, _ = load_guppy(MORB_V2)

    gir_guppy, acts_guppy = profile_model_geometry(g_model, g_cfg, g_tok, gir_prompts)
    gir_v02, acts_v02 = profile_model_geometry(m2_model, m2_cfg, m2_tok, gir_prompts)

    # === ЕТАП 2: LASER + Angular Steering (підбір кута ТІЛЬКИ на validation) ===
    log("[Етап 2/5] Підбір кута Angular Steering поверх MorbLM v0.2 на validation...")
    mean_dir = torch.tensor(acts_v02[len(m2_model.blocks) - 1].mean(axis=0), dtype=torch.float32)
    mean_dir = mean_dir / (mean_dir.norm() + 1e-6)

    val_subset = val_items[:40]
    angle_results = []
    best_theta = 0.0
    best_val_acc = -1.0
    v02_val_recs = []

    for th in (-0.08, -0.04, 0.0, 0.04, 0.08):
        hk = _make_angular_hook(mean_dir, th)
        acc, recs = _eval_accuracy_with_hooks(m2_model, m2_cfg, m2_tok, val_subset, [(m2_model.blocks[-1], hk)] if hk else None)
        angle_results.append({"theta": th, "val_acc": acc})
        if th == 0.0:
            v02_val_recs = recs
        if acc > best_val_acc:
            best_val_acc = acc
            best_theta = th
    log(f"  ✓ Найкращий кут на validation: θ={best_theta:+.2f} (точність {best_val_acc}%)")

    # === ЕТАП 3: Аналіз помилок MorbLM v0.2 ===
    log("[Етап 3/5] Класифікація помилок MorbLM v0.2 (diagnostic + validation)...")
    _, diag_recs = _eval_accuracy_with_hooks(m2_model, m2_cfg, m2_tok, diag_items)
    all_err_recs = [r for r in (diag_recs + v02_val_recs) if not r["ok"]]
    err_counts = Counter(_classify_error(r) for r in all_err_recs)
    log(f"  ✓ Проаналізовано {len(all_err_recs)} помилок: {dict(err_counts)}")

    # === ЕТАП 4: Цільовий LoReFT на помилках (diagnostic) з контролем забування ===
    log("[Етап 4/5] Цільовий LoReFT (r=4, lr=3e-4) тільки на помилках diagnostic...")
    err_ids = {r["id"] for r in diag_recs if not r["ok"]}
    target_err_items = [it for it in diag_items if it["id"] in err_ids][:30]

    for p in m2_model.parameters():
        p.requires_grad = False
    d = m2_cfg.d_model
    r_dim = 4
    R = nn.Parameter(torch.randn(r_dim, d) * 0.02)
    W = nn.Parameter(torch.zeros(r_dim, d))
    b = nn.Parameter(torch.zeros(r_dim))

    def _loreft_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        R_orth = F.normalize(R, dim=-1)
        delta = (F.linear(h, W, b) - F.linear(h, R_orth)) @ R_orth
        h2 = h + delta
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = m2_model.blocks[-1].register_forward_hook(_loreft_hook)
    opt = torch.optim.AdamW([R, W, b], lr=3e-4)
    try:
        for _ in range(3):
            for it in target_err_items:
                prefix = format_chatml(it["prompt"])
                full = prefix + it["expected"] + "<|im_end|>"
                p_ids = m2_tok.encode(prefix).ids
                f_ids = m2_tok.encode(full).ids[: m2_cfg.max_seq_len]
                if len(f_ids) <= len(p_ids) + 1:
                    continue
                x = torch.tensor([f_ids[:-1]], dtype=torch.long)
                y = torch.tensor([f_ids[1:]], dtype=torch.long)
                start = max(0, len(p_ids) - 1)
                opt.zero_grad()
                logits = m2_model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
    finally:
        hd.remove()

    # Перевірка LoReFT на validation (чи не зруйнував уже засвоєні відповіді)
    ang_hk = _make_angular_hook(mean_dir, best_theta)
    v03_hooks_with_reft = [(m2_model.blocks[-1], _loreft_hook)] + ([(m2_model.blocks[-1], ang_hk)] if ang_hk else [])
    reft_val_acc, reft_val_recs = _eval_accuracy_with_hooks(m2_model, m2_cfg, m2_tok, val_subset, v03_hooks_with_reft)

    v02_ok_ids = {r["id"] for r in v02_val_recs if r["ok"]}
    reft_ok_ids = {r["id"] for r in reft_val_recs if r["ok"]}
    forgotten = len(v02_ok_ids - reft_ok_ids)
    newly_fixed = len(reft_ok_ids - v02_ok_ids)
    use_loreft = (reft_val_acc >= best_val_acc) and (forgotten <= newly_fixed)

    final_v03_hooks = v03_hooks_with_reft if use_loreft else ([(m2_model.blocks[-1], ang_hk)] if ang_hk else [])
    v03_desc = f"MorbLM v0.2 + Angular(θ={best_theta:+.2f})" + (" + LoReFT(r=4)" if use_loreft else " (LoReFT відхилено через забування)")
    log(f"  ✓ LoReFT val={reft_val_acc}% (виправлено: {newly_fixed}, забуто: {forgotten}) → {v03_desc}")

    # Зберігаємо артефакт v0.3 (конфіг + ваги адаптера)
    v03_art_path = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.3_adapter.pt"
    torch.save({
        "base_checkpoint": str(MORB_V2),
        "best_theta": best_theta,
        "mean_dir": mean_dir,
        "use_loreft": use_loreft,
        "loreft_R": R.detach().cpu(),
        "loreft_W": W.detach().cpu(),
        "loreft_b": b.detach().cpu(),
    }, str(v03_art_path))

    # Геометрія v0.3 та міжмодельна конвергенція (GIR)
    gir_v03, acts_v03 = profile_model_geometry(m2_model, m2_cfg, m2_tok, gir_prompts, extra_hooks=final_v03_hooks)
    cka_g_v2 = compute_convergence_cka(acts_guppy, acts_v02)
    cka_g_v3 = compute_convergence_cka(acts_guppy, acts_v03)
    cka_v2_v3 = compute_convergence_cka(acts_v02, acts_v03)

    # === ЕТАП 5: Незалежний 3-сторонній спаринг на закритому held-out (60 завдань) ===
    log("[Етап 5/5] Незалежний спаринг GuppyLM vs MorbLM v0.2 vs MorbLM v0.3 на held-out (60 завдань)...")
    held_g, _ = _eval_accuracy_with_hooks(g_model, g_cfg, g_tok, held_items)
    held_v2, _ = _eval_accuracy_with_hooks(m2_model, m2_cfg, m2_tok, held_items)
    held_v3, _ = _eval_accuracy_with_hooks(m2_model, m2_cfg, m2_tok, held_items, final_v03_hooks)
    log(f"  ✓ Held-out (60): GuppyLM={held_g}% | MorbLM v0.2={held_v2}% | MorbLM v0.3={held_v3}%")

    # Формуємо звіт GIR + v0.3
    lines = [
        "# 🧬 Звіт Geometric Intelligence Research & Експеримент v0.3",
        f"- **Дата:** {repro['timestamp']}",
        f"- **Git-коміт:** `{repro['git_commit']}` | **Seed:** `{repro['seed']}` | **Декодування:** `greedy, max_new_tokens=36`",
        f"- **SHA-256 GuppyLM:** `{repro['hashes']['GuppyLM'][:16]}...`",
        f"- **SHA-256 MorbLM v0.2:** `{repro['hashes']['MorbLM_v0.2'][:16]}...`",
        "",
        "---",
        "## Етап 2. LASER + Angular Steering (підбір ТІЛЬКИ на validation)",
        "| Кут θ (рад) | Точність на validation (40) |",
        "| :---: | :---: |",
    ]
    for ar in angle_results:
        mark = " ⭐" if ar["theta"] == best_theta else ""
        lines.append(f"| `{ar['theta']:+.2f}` | {ar['val_acc']}%{mark} |")

    lines += [
        "",
        "## Етап 3. Аналіз помилок MorbLM v0.2",
        f"- **Усього проаналізовано помилок:** `{len(all_err_recs)}`",
    ]
    for k, v in err_counts.most_common():
        lines.append(f"- **{k.capitalize()}:** {v}")

    lines += [
        "",
        "## Етап 4. Цільовий LoReFT (r=4, lr=3e-4) із контролем забування",
        f"- **Навчання:** 3 епохи на {len(target_err_items)} помилках із `diagnostic`",
        f"- **Результат на validation:** `{reft_val_acc}%` (виправлено нових: **{newly_fixed}**, забуто старих: **{forgotten}**)",
        f"- **Рішення контролера:** `{v03_desc}`",
        "",
        "## Етап 5. Незалежний спаринг на закритому held-out (60 завдань)",
        "| Модель | Точність на held-out (60) | Δ vs GuppyLM |",
        "| :--- | :---: | :---: |",
        f"| **GuppyLM (еталон)** | {held_g}% | 0.00 п.п. |",
        f"| **MorbLM v0.2 (LASER)** | {held_v2}% | {held_v2 - held_g:+.2f} п.п. |",
        f"| **MorbLM v0.3** | **{held_v3}%** | **{held_v3 - held_g:+.2f} п.п.** |",
        "",
        "---",
        "## 🔬 Geometric Intelligence Research (Усі 6 блоків: GuppyLM → v0.2 → v0.3)",
        "| Блок | Eff.Rank (G → v2 → v3) | Cosine Sim (G → v2 → v3) | Стабільність (G → v2 → v3) | CKA (v2↔v3) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for i in range(len(m2_model.blocks)):
        b = f"block_{i}"
        lines.append(
            f"| `{b}` | {gir_guppy[b]['effective_rank']} → {gir_v02[b]['effective_rank']} → {gir_v03[b]['effective_rank']} "
            f"| {gir_guppy[b]['avg_cosine_sim']} → {gir_v02[b]['avg_cosine_sim']} → {gir_v03[b]['avg_cosine_sim']} "
            f"| {gir_guppy[b]['semantic_stability']} → {gir_v02[b]['semantic_stability']} → {gir_v03[b]['semantic_stability']} "
            f"| `{cka_v2_v3.get(b, '—')}` |"
        )

    report_path = DATA_DIR / "knowledge_base" / "GIR_v03_Report.md"
    report_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    summary = {
        "exp_id": "EXP-GIR-V03",
        "repro": repro,
        "best_theta": best_theta,
        "use_loreft": use_loreft,
        "error_counts": dict(err_counts),
        "heldout": {"guppy": held_g, "v02": held_v2, "v03": held_v3},
        "cka_guppy_v02": cka_g_v2,
        "cka_guppy_v03": cka_g_v3,
        "cka_v02_v03": cka_v2_v3,
        "report_path": str(report_path),
    }

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES ('EXP-GIR-V03', 9, 'MorbLM_v0.3', 'Дорожня карта v0.3 + Geometric Intelligence Research', ?, 'Успішно', ?, ?)\"\"\",
            (v03_desc, json.dumps(summary, ensure_ascii=False), "Експериментально підтверджено" if held_v3 >= held_v2 else "Спостереження"),
        )
        conn.commit()
    return summary
""", encoding="utf-8")

# 3. Підключаємо кнопку v1.2 (GIR + v0.3) та вкладку звіту в app/main.py
main_py = BASE_DIR / "app/main.py"
code = main_py.read_text(encoding="utf-8")

if "run_v03_gir_experiment" not in code:
    code = code.replace(
        "from reports.master_report import build_master_report",
        "from reports.master_report import build_master_report\nfrom experiments.v03_pipeline import run_v03_gir_experiment",
    )
    code = code.replace(
        '"📘 Повний звіт (Усі тести)": DATA_DIR / "knowledge_base/Full_Research_Report.md",',
        '"🧬 Звіт GIR + v0.3": DATA_DIR / "knowledge_base/GIR_v03_Report.md",\n    "📘 Повний звіт (Усі тести)": DATA_DIR / "knowledge_base/Full_Research_Report.md",',
    )
    code = code.replace("v1.1 (Full Methods)", "v1.2 (Geometric Intelligence Research)")
    btn_old = '''            run_full_btn = ui.button("▶ ЗАПУСТИТИ ПОВНИЙ ЦИКЛ v1.1 (УСІ МЕТОДИ + ЗВІТ)", color="emerald").classes(
                "w-full h-12 text-base font-bold"
            )'''
    btn_new = btn_old + '''
            run_v03_btn = ui.button("🧬 ЗАПУСТИТИ ЧИСТИЙ ЕКСПЕРИМЕНТ v0.3 + GIR (5 ЕТАПІВ)", color="purple").classes(
                "w-full h-12 text-base font-bold"
            )'''
    code = code.replace(btn_old, btn_new)

    handler_v03 = '''        async def handle_v03_gir():
            run_v03_btn.disable()
            run_full_btn.disable()
            log_box.clear()
            log_box.push("[GIR v1.2] Запуск чистого 5-етапного експерименту v0.3...")
            try:
                res = await asyncio.to_thread(run_v03_gir_experiment, lambda m: log_box.push(m))
                log_box.push("=== ЕКСПЕРИМЕНТ v0.3 + GIR ЗАВЕРШЕНО! Звіт відкрито нижче. ===")
                open_report("🧬 Звіт GIR + v0.3")
                refresh_ui()
                ui.notify("Експеримент v0.3 + GIR успішно завершено!", type="positive")
            except Exception as e:
                log_box.push(f"❌ ПОМИЛКА: {e}")
                ui.notify(f"Помилка: {e}", type="negative")
            finally:
                run_v03_btn.enable()
                run_full_btn.enable()

        run_v03_btn.on_click(handle_v03_gir)
        run_full_btn.on_click(handle_full_cycle)'''
    code = code.replace("        run_full_btn.on_click(handle_full_cycle)", handler_v03)
    main_py.write_text(code, encoding="utf-8")

print("✅ CGE Studio v1.2 (Geometric Intelligence Research + Дорожня карта v0.3) встановлено!")
