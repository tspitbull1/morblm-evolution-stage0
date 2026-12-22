from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

# 1. donors/alignment.py (Фаза 7: Дворівневе порівняння з LapaLM через Ollama)
(BASE_DIR / "donors/alignment.py").write_text("""import json
import urllib.request
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

from database.repository import get_conn, update_phase_status
from models.guppy.loader import format_chatml, generate_reply, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
OLLAMA_URL = "http://localhost:11434"

def _ollama_post(endpoint: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA_URL}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(X.T @ Y, ord="fro") ** 2
    norm_x = np.linalg.norm(X.T @ X, ord="fro")
    norm_y = np.linalg.norm(Y.T @ Y, ord="fro")
    denom = norm_x * norm_y
    return float(hsic / denom) if denom > 1e-12 else 0.0

def _get_guppy_vectors(model, config, tokenizer, prompts: list[str]) -> np.ndarray:
    vecs = []
    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        vecs.append(h[0, -1, :].detach().cpu().float().numpy())
    hd = model.blocks[-1].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for p in prompts:
                ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
                if ids:
                    _ = model(torch.tensor([ids], dtype=torch.long))
    finally:
        hd.remove()
    return np.stack(vecs, axis=0)

def _get_donor_embeddings(donor_model: str, prompts: list[str]) -> np.ndarray | None:
    try:
        res = _ollama_post("/api/embed", {"model": donor_model, "input": prompts}, timeout=180)
        embs = res.get("embeddings")
        if embs and len(embs) == len(prompts):
            return np.array(embs, dtype=np.float32)
    except Exception:
        pass
    return None

def run_phase_7_donor_alignment(donor_model: str = "lapa:latest", n_samples: int = 12) -> dict:
    update_phase_status(7, "Виконується")
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Беремо порівну з усіх 4 категорій (diagnostic)
    by_cat = {}
    for it in items:
        if it.get("split") == "diagnostic":
            by_cat.setdefault(it["category"], []).append(it)
    per_cat = max(1, n_samples // max(len(by_cat), 1))
    sample = []
    for cat_items in by_cat.values():
        sample.extend(cat_items[:per_cat])
    sample = sample[:n_samples]
    prompts = [s["prompt"] for s in sample]

    model, config, tokenizer, _ = load_guppy()

    # Рівень 1: Поведінкове порівняння
    behavioral = []
    guppy_hits = 0
    donor_hits = 0
    donor_online = True

    for it in sample:
        g_rep = generate_reply(model, config, tokenizer, it["prompt"], max_new_tokens=32)["text"]
        g_ok = it["expected"].lower() in g_rep.lower()
        guppy_hits += int(g_ok)

        d_rep = ""
        d_ok = False
        if donor_online:
            try:
                out = _ollama_post(
                    "/api/generate",
                    {
                        "model": donor_model,
                        "prompt": it["prompt"],
                        "stream": False,
                        "options": {"num_predict": 32, "temperature": 0.0},
                    },
                    timeout=120,
                )
                d_rep = out.get("response", "").strip()
                d_ok = it["expected"].lower() in d_rep.lower()
                donor_hits += int(d_ok)
            except Exception as e:
                donor_online = False
                d_rep = f"[Ollama недоступна: {e}]"

        behavioral.append({
            "id": it["id"],
            "category": it["category"],
            "prompt": it["prompt"],
            "expected": it["expected"],
            "guppy_reply": g_rep,
            "guppy_ok": g_ok,
            "donor_reply": d_rep,
            "donor_ok": d_ok,
        })

    # Рівень 2: Геометричне вирівнювання (CKA + Orthogonal Procrustes)
    geom_info = {"available": False, "note": "Ембедінги донора недоступні або Ollama офлайн"}
    if donor_online:
        G_mat = _get_guppy_vectors(model, config, tokenizer, prompts)
        D_mat = _get_donor_embeddings(donor_model, prompts)
        if D_mat is not None and len(G_mat) == len(D_mat) and len(G_mat) >= 6:
            cka_val = _linear_cka(G_mat, D_mat)
            # Зводимо обидві матриці до спільної розмірності через SVD/PCA (k=min(6, N-2))
            k = min(6, len(G_mat) - 2, G_mat.shape[1], D_mat.shape[1])
            Gc = G_mat - G_mat.mean(axis=0, keepdims=True)
            Dc = D_mat - D_mat.mean(axis=0, keepdims=True)
            Ug, Sg, _ = np.linalg.svd(Gc, full_matrices=False)
            Ud, Sd, _ = np.linalg.svd(Dc, full_matrices=False)
            G_red = Ug[:, :k] * Sg[:k]
            D_red = Ud[:, :k] * Sd[:k]
            G_red /= (np.linalg.norm(G_red, axis=1, keepdims=True) + 1e-8)
            D_red /= (np.linalg.norm(D_red, axis=1, keepdims=True) + 1e-8)

            split_i = max(4, int(len(G_red) * 0.7))
            R, scale = orthogonal_procrustes(G_red[:split_i], D_red[:split_i])
            train_res = float(np.linalg.norm(G_red[:split_i] @ R - D_red[:split_i]) / split_i)
            held_res = float(np.linalg.norm(G_red[split_i:] @ R - D_red[split_i:]) / max(len(G_red) - split_i, 1))

            geom_info = {
                "available": True,
                "cka_linear": round(cka_val, 4),
                "procrustes_dim": k,
                "procrustes_train_residual": round(train_res, 4),
                "procrustes_heldout_residual": round(held_res, 4),
                "donor_embed_dim": int(D_mat.shape[1]),
                "guppy_hidden_dim": int(G_mat.shape[1]),
            }

    exp_id = "EXP-DONOR-001"
    out_dir = DATA_DIR / "donor_analysis" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_id": exp_id,
        "donor_model": donor_model,
        "donor_online": donor_online,
        "evaluated_at": datetime.now().isoformat(),
        "samples": len(sample),
        "guppy_accuracy": round((guppy_hits / len(sample)) * 100, 2),
        "donor_accuracy": round((donor_hits / len(sample)) * 100, 2) if donor_online else None,
        "geometry_alignment": geom_info,
    }
    (out_dir / "donor_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "behavioral_comparison.jsonl").write_text(
        "\\n".join(json.dumps(b, ensure_ascii=False) for b in behavioral) + "\\n", encoding="utf-8"
    )

    lines = [
        f"# Donor Alignment Report: GuppyLM vs {donor_model} (Фаза 7)",
        "",
        f"- **Статус донора:** {'Онлайн (Ollama)' if donor_online else 'Офлайн / недоступний'}",
        f"- **Рівень 1 (Поведінка, {len(sample)} фраз):** GuppyLM = **{summary['guppy_accuracy']}%** | {donor_model} = **{summary['donor_accuracy']}%**",
        f"- **Рівень 2 (Геометрія):** `{json.dumps(geom_info, ensure_ascii=False)}`",
    ]
    (out_dir / "Donor_Alignment_Report.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 7, ?, 'Дворівневе порівняння GuppyLM та LapaLM', 'donor_alignment', 'Успішно', ?, 'Спостереження')\"\"\",
            (exp_id, f"GuppyLM_vs_{donor_model}", json.dumps(summary, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(7, "Успішно")
    return summary
""", encoding="utf-8")

# 2. analyst/export.py (Фаза 8: External Analyst + Pydantic-схема)
(BASE_DIR / "analyst/export.py").write_text("""import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

from database.repository import get_conn, update_phase_status

DATA_DIR = Path.home() / "CGE_DATA"
OLLAMA_URL = "http://localhost:11434"

class AnalystRecommendation(BaseModel):
    rec_id: str
    target_method: Literal["laser_multilayer", "norm_calibration", "angular_decollapse", "recurrent"]
    layer_indices: list[int] = Field(default_factory=lambda: [4, 5])
    param_value: float = Field(default=0.25, ge=0.05, le=1.5)
    rationale: str
    risk: str
    falsification_criterion: str

def _read_json_safe(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

def run_phase_8_analyst(analyst_model: str = "lapa:latest") -> dict:
    update_phase_status(8, "Виконується")
    out_dir = DATA_DIR / "analyst_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    packet = {
        "generated_at": datetime.now().isoformat(),
        "guppy_manifest": _read_json_safe(DATA_DIR / "models/GuppyLM/GuppyLM_manifest.json"),
        "baseline": _read_json_safe(DATA_DIR / "experiments/EXP-BASE-001/summary.json"),
        "geometry": _read_json_safe(DATA_DIR / "experiments/EXP-DIAG-001/geometry_summary.json"),
        "lab_phase6": _read_json_safe(DATA_DIR / "experiments/EXP-LAB-001/lab_summary.json"),
        "donor_phase7": _read_json_safe(DATA_DIR / "donor_analysis/EXP-DONOR-001/donor_summary.json"),
    }
    (out_dir / "analyst_packet.json").write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")

    # Запит до локального аналітика (необов'язковий: якщо не поверне валідний JSON — fallback на детерміновану рекомендацію з Фази 6)
    prompt = (
        "Ти — науковий консультант CGE Studio. Проаналізуй короткий звіт про GuppyLM/MorbLM "
        "і поверни ТІЛЬКИ валідний JSON за схемою: "
        '{"rec_id":"REC-001","target_method":"laser_multilayer","layer_indices":[4,5],"param_value":0.25,'
        '"rationale":"...","risk":"...","falsification_criterion":"..."}. '
        f"Дані Фази 6: {json.dumps(packet['lab_phase6'].get('best_intervention', {}), ensure_ascii=False)}"
    )
    (out_dir / "analyst_prompt.md").write_text(prompt, encoding="utf-8")

    rec = None
    source = "local_rule_fallback"
    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=json.dumps({
                "model": analyst_model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"num_predict": 220, "temperature": 0.1},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = json.loads(resp.read().decode("utf-8")).get("response", "")
        rec = AnalystRecommendation.model_validate_json(raw)
        source = f"ollama:{analyst_model}"
    except Exception:
        rec = AnalystRecommendation(
            rec_id="REC-001",
            target_method="laser_multilayer",
            layer_indices=[3, 4, 5],
            param_value=0.25,
            rationale="Фаза 6 підтвердила, що LASER (keep 25% SVD-компонент) знижує validation loss без навчання; доцільно перевірити пошарове очищення FFN у пізніх шарах.",
            risk="Надмірне стискання ранніх шарів може погіршити синтаксис.",
            falsification_criterion="Якщо validation loss зростає або точність падає — відхилити зміну та повернутися до MorbLM_v0.1.",
        )

    result = {
        "exp_id": "EXP-ANALYST-001",
        "source": source,
        "recommendation": rec.model_dump(),
        "validated_schema": True,
    }
    (out_dir / "recommendation_REC-001.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES ('EXP-ANALYST-001', 8, 'MorbLM_v0.1', ?, ?, 'Успішно', ?, 'Гіпотеза')\"\"\",
            (rec.rationale, rec.target_method, json.dumps(result, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(8, "Успішно")
    return result
""", encoding="utf-8")

# 3. optimization/controller.py (Фаза 9: Self-Optimization Controller -> MorbLM v0.2)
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

def _eval_loss(model, config, tokenizer, prompts: list[str]) -> float:
    losses = []
    with torch.no_grad():
        for p in prompts:
            ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
            if len(ids) < 3:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long)
            y = torch.tensor([ids[1:]], dtype=torch.long)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            losses.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()))
    return float(np.mean(losses)) if losses else 0.0

def run_phase_9_optimize() -> dict:
    update_phase_status(9, "Виконується")
    if not MORB_V1.exists():
        update_phase_status(9, "Помилка")
        raise FileNotFoundError("MorbLM_v0.1.pt не знайдено.")

    model, config, tokenizer, _ = load_guppy(MORB_V1)
    ckpt = torch.load(str(MORB_V1), map_location="cpu", weights_only=False)

    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_prompts = [it["prompt"] for it in items if it.get("split") == "validation"][:30]
    held_prompts = [it["prompt"] for it in items if it.get("split") == "held_out"][:30]

    base_val = _eval_loss(model, config, tokenizer, val_prompts)
    base_held = _eval_loss(model, config, tokenizer, held_prompts)

    # Автоматичний пошаровий пошук LASER на ffn.down (тільки прийняття змін, що покращують val_loss)
    applied_edits = []
    current_val = base_val

    for layer_idx in range(len(model.blocks) - 1, -1, -1):
        w = model.blocks[layer_idx].ffn.down.weight
        orig = w.data.clone()
        U, S, Vh = torch.linalg.svd(orig.float(), full_matrices=False)

        best_ratio = None
        best_l = current_val
        for ratio in (0.75, 0.50, 0.25):
            k = max(1, int(len(S) * ratio))
            w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig.dtype))
            lv = _eval_loss(model, config, tokenizer, val_prompts)
            if lv < best_l - 0.005:
                best_l = lv
                best_ratio = ratio

        if best_ratio is not None:
            k = max(1, int(len(S) * best_ratio))
            w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig.dtype))
            applied_edits.append({
                "layer": layer_idx,
                "method": "LASER_ffn_down",
                "keep_ratio": best_ratio,
                "val_loss_after": round(best_l, 4),
            })
            current_val = best_l
        else:
            w.data.copy_(orig)

    new_held = _eval_loss(model, config, tokenizer, held_prompts)
    accepted = (len(applied_edits) > 0) and (current_val < base_val) and (new_held <= base_held)

    exp_id = "EXP-OPT-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    new_hash = ""
    if accepted:
        ckpt["model_state_dict"] = model.state_dict()
        torch.save(ckpt, str(MORB_V2))
        new_hash = sha256_file(MORB_V2)
        register_model(
            model_id="MorbLM_v0.2",
            role="Підтверджена оптимізована",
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
               VALUES (?, 9, 'MorbLM_v0.2', 'Автоматична пошарова LASER-оптимізація з перевіркою на held-out', 'auto_laser_multilayer', 'Успішно', ?, ?)\"\"\",
            (exp_id, json.dumps(summary, ensure_ascii=False), ev),
        )
        conn.commit()

    update_phase_status(9, "Успішно")
    return summary
""", encoding="utf-8")

# 4. Додаємо панель Фаз 7 -> 9 у app/main.py
main_py = BASE_DIR / "app/main.py"
code = main_py.read_text(encoding="utf-8")

if "run_phase_7_donor_alignment" not in code:
    code = code.replace(
        "from interventions.lab import run_phase_6_lab",
        "from interventions.lab import run_phase_6_lab\n"
        "from donors.alignment import run_phase_7_donor_alignment\n"
        "from analyst.export import run_phase_8_analyst\n"
        "from optimization.controller import run_phase_9_optimize",
    )

    panel_7_9 = """        # ПАНЕЛЬ ФАЗ 7 -> 9 (LapaLM + External Analyst + MorbLM v0.2)
        with ui.card().classes("w-full bg-[#14171d] border border-blue-800/60 rounded-2xl p-5 gap-3"):
            ui.label("Донор, Аналітик та Самооптимізація (Фази 7 → 9)").classes("text-lg font-bold text-white")
            donor_input = ui.input(
                label="Модель-донор в Ollama (наприклад, lapa:latest)",
                value="lapa:latest",
            ).classes("w-full")
            run_7_9_btn = ui.button("▶ ЗАПУСТИТИ ФАЗИ 7 → 9 (LapaLM → MorbLM v0.2)", color="blue").classes(
                "w-full h-12 text-base font-bold"
            )

        # Дорожня карта"""
    code = code.replace("        # Дорожня карта", panel_7_9)

    handler_7_9 = """        async def handle_run_7_9():
            run_7_9_btn.disable()
            run_all_btn.disable()
            log_box.clear()
            try:
                log_box.push(f"[Фаза 7] Порівняння GuppyLM vs {donor_input.value} (поведінка + CKA/Procrustes)...")
                m7 = await asyncio.to_thread(run_phase_7_donor_alignment, donor_input.value)
                ga = m7["geometry_alignment"]
                cka_str = f"CKA={ga['cka_linear']}, Procrustes held-out={ga['procrustes_heldout_residual']}" if ga.get("available") else ga.get("note", "N/A")
                log_box.push(f"  ✓ GuppyLM: {m7['guppy_accuracy']}% | {donor_input.value}: {m7['donor_accuracy']}% | {cka_str}")
                refresh_ui()

                log_box.push("[Фаза 8] External Analyst (формування пакета та валідація рекомендації)...")
                m8 = await asyncio.to_thread(run_phase_8_analyst, donor_input.value)
                rec = m8["recommendation"]
                log_box.push(f"  ✓ Джерело: {m8['source']} | Метод: {rec['target_method']} (шари {rec['layer_indices']})")
                refresh_ui()

                log_box.push("[Фаза 9] Self-Optimization Controller (пошаровий пошук → випуск MorbLM v0.2)...")
                m9 = await asyncio.to_thread(run_phase_9_optimize)
                log_box.push(
                    f"  ✓ Val loss: {m9['val_loss_before']} → {m9['val_loss_after']} | "
                    f"Held-out: {m9['heldout_loss_before']} → {m9['heldout_loss_after']} | "
                    f"Результат: {m9['promoted_model']}"
                )
                refresh_ui()

                log_box.push("=== ФАЗИ 7 → 9 УСПІШНО ЗАВЕРШЕНІ! ГОТОВО ДО СПАРИНГУ! ===")
                ui.notify("Фази 7 → 9 завершено!", type="positive")
            except Exception as e:
                log_box.push(f"❌ ПОМИЛКА: {e}")
                ui.notify(f"Помилка: {e}", type="negative")
                refresh_ui()
            finally:
                run_7_9_btn.enable()
                run_all_btn.enable()

        run_7_9_btn.on_click(handle_run_7_9)
        run_all_btn.on_click(handle_run_all)"""
    code = code.replace("        run_all_btn.on_click(handle_run_all)", handler_7_9)
    main_py.write_text(code, encoding="utf-8")

print("✅ Фази 7 → 9 (LapaLM + External Analyst + MorbLM v0.2) успішно додано!")
