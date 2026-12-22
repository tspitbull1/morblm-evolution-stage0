from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"

# 1. Виправляємо парсер pokedex.json у benchmark/builder.py
builder_p = BASE_DIR / "benchmark/builder.py"
b_code = builder_p.read_text(encoding="utf-8")
old_name_line = 'name = entry.get("name") or entry.get("uk_name") or entry.get("title")'
new_name_block = '''raw_name = entry.get("name") or entry.get("uk_name") or entry.get("title")
                if isinstance(raw_name, dict):
                    name = raw_name.get("ukrainian") or raw_name.get("english") or next(iter(raw_name.values()), None)
                else:
                    name = raw_name'''
if old_name_line in b_code:
    b_code = b_code.replace(old_name_line, new_name_block)
    builder_p.write_text(b_code, encoding="utf-8")

# 2. Додаємо ChatML-формат і зупинку на <|im_end|> у models/guppy/loader.py
(BASE_DIR / "models/guppy/loader.py").write_text("""import sys
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer

GUPPY_ROOT = Path.home() / "guppylm"

def format_chatml(prompt: str) -> str:
    return f"<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n"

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
    chat_prompt = format_chatml(prompt)
    encoded = tokenizer.encode(chat_prompt)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    ids = ids[-(config.max_seq_len - max_new_tokens):]
    x = torch.tensor([ids], dtype=torch.long)

    im_end_id = tokenizer.token_to_id("<|im_end|>")
    stop_ids = {config.eos_id}
    if im_end_id is not None:
        stop_ids.add(im_end_id)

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
            if tok_val in stop_ids:
                break
            generated.append(tok_val)
            x = torch.cat([x, next_id], dim=1)

    dt = time.perf_counter() - t0
    text = tokenizer.decode(generated).replace("<|im_end|>", "").strip()
    return {
        "text": text,
        "in_tokens": len(ids),
        "out_tokens": len(generated),
        "elapsed_sec": dt,
        "tok_per_sec": (len(generated) / dt) if dt > 0 else 0.0,
    }
""", encoding="utf-8")

# 3. Оновлюємо diagnostics/geometry.py та interventions/recurrent.py під ChatML
for rel in ("diagnostics/geometry.py", "interventions/recurrent.py"):
    p = BASE_DIR / rel
    txt = p.read_text(encoding="utf-8")
    if "format_chatml" not in txt:
        txt = txt.replace(
            "from models.guppy.loader import load_guppy",
            "from models.guppy.loader import format_chatml, load_guppy",
        )
        txt = txt.replace("tokenizer.encode(p).ids", "tokenizer.encode(format_chatml(p)).ids")
        p.write_text(txt, encoding="utf-8")

# 4. Створюємо interventions/lab.py (Фаза 6: Structural Intervention Lab на MorbLM v0.1)
(BASE_DIR / "interventions/lab.py").write_text("""import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from database.repository import get_conn, update_phase_status
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_CKPT = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.1.pt"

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

def run_phase_6_lab() -> dict:
    update_phase_status(6, "Виконується")
    if not MORB_CKPT.exists():
        update_phase_status(6, "Помилка")
        raise FileNotFoundError("MorbLM_v0.1.pt не знайдено. Спочатку виконайте Фазу 5.")

    model, config, tokenizer, _ = load_guppy(MORB_CKPT)
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_prompts = [it["prompt"] for it in items if it.get("split") == "validation"][:30]

    base_loss = _eval_loss(model, config, tokenizer, val_prompts)
    results = []

    # 1. LASER (SVD на blocks[-1].ffn.down)
    target_w = model.blocks[-1].ffn.down.weight
    orig_w = target_w.data.clone()
    U, S, Vh = torch.linalg.svd(orig_w.float(), full_matrices=False)
    for ratio in (0.75, 0.50, 0.25):
        k = max(1, int(len(S) * ratio))
        target_w.data.copy_(((U[:, :k] * S[:k]) @ Vh[:k, :]).to(orig_w.dtype))
        lv = _eval_loss(model, config, tokenizer, val_prompts)
        results.append({"method": f"LASER_ffn_keep_{int(ratio*100)}pct", "loss": round(lv, 4), "delta": round(lv - base_loss, 4)})
    target_w.data.copy_(orig_w)

    # 2. Norm Calibration (масштабування виходу останнього блоку, принцип Eq. 4)
    for alpha in (0.85, 0.95, 1.05, 1.15):
        def _scale_hook(_m, _i, out, a=alpha):
            h = out[0] if isinstance(out, tuple) else out
            h2 = h * a
            return (h2,) + out[1:] if isinstance(out, tuple) else h2
        hd = model.blocks[-1].register_forward_hook(_scale_hook)
        try:
            lv = _eval_loss(model, config, tokenizer, val_prompts)
        finally:
            hd.remove()
        results.append({"method": f"NormCalib_alpha_{alpha}", "loss": round(lv, 4), "delta": round(lv - base_loss, 4)})

    # 3. Iterative Computation (+1 прохід зі збереженням норми)
    last_blk = model.blocks[-1]
    state = {"active": False}
    def _iter_hook(_m, _i, out):
        if state["active"]:
            return out
        state["active"] = True
        try:
            h = out[0] if isinstance(out, tuple) else out
            orig_n = h.norm(dim=-1, keepdim=True)
            nxt = last_blk(h)
            cur = nxt[0] if isinstance(nxt, tuple) else nxt
            cur = cur * (orig_n / (cur.norm(dim=-1, keepdim=True) + 1e-6))
            return (cur,) + out[1:] if isinstance(out, tuple) else cur
        finally:
            state["active"] = False
    hd = last_blk.register_forward_hook(_iter_hook)
    try:
        lv = _eval_loss(model, config, tokenizer, val_prompts)
    finally:
        hd.remove()
    results.append({"method": "Iterative_1extra_norm", "loss": round(lv, 4), "delta": round(lv - base_loss, 4)})

    # 4. Angular De-collapse (м'яке відведення від середнього конуса зі збереженням норми)
    acts = []
    def _cap(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[0, -1, :].detach().clone())
    hd = last_blk.register_forward_hook(_cap)
    with torch.no_grad():
        for p in val_prompts[:15]:
            ids = tokenizer.encode(format_chatml(p)).ids[: config.max_seq_len]
            if ids:
                _ = model(torch.tensor([ids], dtype=torch.long))
    hd.remove()
    mean_dir = torch.stack(acts).mean(dim=0)
    mean_dir = mean_dir / (mean_dir.norm() + 1e-6)

    for beta in (0.10, 0.20):
        def _ang_hook(_m, _i, out, b=beta):
            h = out[0] if isinstance(out, tuple) else out
            orig_n = h.norm(dim=-1, keepdim=True)
            proj = (h @ mean_dir).unsqueeze(-1) * mean_dir
            h2 = h - b * proj
            h2 = h2 * (orig_n / (h2.norm(dim=-1, keepdim=True) + 1e-6))
            return (h2,) + out[1:] if isinstance(out, tuple) else h2
        hd = last_blk.register_forward_hook(_ang_hook)
        try:
            lv = _eval_loss(model, config, tokenizer, val_prompts)
        finally:
            hd.remove()
        results.append({"method": f"AngularDeCollapse_beta_{beta}", "loss": round(lv, 4), "delta": round(lv - base_loss, 4)})

    results.sort(key=lambda r: r["loss"])
    best = results[0]
    confirmed = best["delta"] < -0.01

    exp_id = "EXP-LAB-001"
    exp_dir = DATA_DIR / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "exp_id": exp_id,
        "model": "MorbLM_v0.1",
        "tested_at": datetime.now().isoformat(),
        "base_loss": round(base_loss, 4),
        "best_intervention": best,
        "confirmed_improvement": confirmed,
        "all_results": results,
    }
    (exp_dir / "lab_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Intervention Comparison Report — MorbLM v0.1 (Фаза 6)",
        "",
        f"- **Базовий loss (validation, 30 фраз):** `{summary['base_loss']}`",
        f"- **Найкращий метод:** `{best['method']}` (`{best['loss']}`, Δ = `{best['delta']:+.4f}`)",
        f"- **Статус:** {'✅ Експериментально підтверджено' if confirmed else '⚪ Не підтверджено'}",
        "",
        "| Метод | Loss | Δ vs Base |",
        "| :--- | :---: | :---: |",
    ]
    for r in results:
        lines.append(f"| {r['method']} | {r['loss']} | {r['delta']:+.4f} |")
    (exp_dir / "Intervention_Comparison_Report.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")

    ev_status = "Експериментально підтверджено" if confirmed else "Не підтверджено"
    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES (?, 6, 'MorbLM_v0.1', 'Порівняння структурних втручань без донавчання', ?, 'Успішно', ?, ?)\"\"\",
            (exp_id, best["method"], json.dumps(summary, ensure_ascii=False), ev_status),
        )
        conn.commit()

    update_phase_status(6, "Успішно")
    return summary
""", encoding="utf-8")

# 5. Підключаємо Фазу 6 до кнопки в app/main.py
main_py = BASE_DIR / "app/main.py"
m_code = main_py.read_text(encoding="utf-8")
if "run_phase_6_lab" not in m_code:
    m_code = m_code.replace(
        "from models.morb.creator import run_phase_5_create_morblm",
        "from models.morb.creator import run_phase_5_create_morblm\nfrom interventions.lab import run_phase_6_lab",
    )
    m_code = m_code.replace("(Фази 0 → 5)", "(Фази 0 → 6)").replace("(ФАЗИ 0 → 5)", "(ФАЗИ 0 → 6)")
    m_code = m_code.replace(
        'log_box.push("=== УСІ ФАЗИ (0 → 5) УСПІШНО ЗАВЕРШЕНІ! ===")',
        '''log_box.push("[Фаза 6] Structural Intervention Lab на MorbLM v0.1...")
                m6 = await asyncio.to_thread(run_phase_6_lab)
                best = m6["best_intervention"]
                log_box.push(f"  ✓ Найкраще втручання: {best['method']} (loss {m6['base_loss']} → {best['loss']}, Δ={best['delta']:+.4f})")
                refresh_ui()

                log_box.push("=== УСІ ФАЗИ (0 → 6) УСПІШНО ЗАВЕРШЕНІ! ===" )''',
    )
    main_py.write_text(m_code, encoding="utf-8")

print("✅ ChatML-шаблон, фікс pokedex.json та Фазу 6 успішно встановлено!")
