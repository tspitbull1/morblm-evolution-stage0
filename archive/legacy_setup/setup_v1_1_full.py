import shutil
from pathlib import Path

BASE_DIR = Path.home() / "CGE-Studio"
DATA_DIR = Path.home() / "CGE_DATA"

# 0. Зберігаємо переможну MorbLM_v0.2 у validated_models
v02 = DATA_DIR / "models/MorbLM/MorbLM_v0.2.pt"
val_dir = DATA_DIR / "validated_models"
val_dir.mkdir(parents=True, exist_ok=True)
if v02.exists():
    shutil.copy2(v02, val_dir / "MorbLM_v0.2_LASER_win.pt")

# 1. interventions/advanced_methods.py (LoReFT, OFT/BOFT, DoRA, Adaptive Angular Steering, Sparse Circuits)
(BASE_DIR / "interventions/advanced_methods.py").write_text("""import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from database.repository import get_conn
from models.guppy.loader import format_chatml, load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V1 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.1.pt"

def _prep_pairs(items: list[dict], tokenizer, max_len: int):
    data = []
    for it in items:
        prefix = format_chatml(it["prompt"])
        full = prefix + it["expected"] + "<|im_end|>"
        p_ids = tokenizer.encode(prefix).ids
        f_ids = tokenizer.encode(full).ids[:max_len]
        if len(f_ids) > len(p_ids) + 1:
            data.append((torch.tensor([f_ids[:-1]], dtype=torch.long),
                         torch.tensor([f_ids[1:]], dtype=torch.long),
                         max(0, len(p_ids) - 1)))
    return data

def _eval_pairs(model, pairs) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y, start in pairs:
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            al = logits[:, start:, :].contiguous()
            at = y[:, start:].contiguous()
            if at.numel() > 0:
                losses.append(float(F.cross_entropy(al.view(-1, al.size(-1)), at.view(-1)).item()))
    return float(np.mean(losses)) if losses else 0.0

def _test_loreft(train_pairs, val_pairs, ckpt_path: Path) -> dict:
    model, config, _, _ = load_guppy(ckpt_path)
    for p in model.parameters():
        p.requires_grad = False
    d = config.d_model
    r = 4
    R = nn.Parameter(torch.randn(r, d) * 0.02)
    W = nn.Parameter(torch.zeros(r, d))
    b = nn.Parameter(torch.zeros(r))

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        R_orth = F.normalize(R, dim=-1)
        delta = (F.linear(h, W, b) - F.linear(h, R_orth)) @ R_orth
        h2 = h + delta
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = model.blocks[-1].register_forward_hook(_hook)
    opt = torch.optim.AdamW([R, W, b], lr=2e-3)
    try:
        for _ in range(2):
            for x, y, start in train_pairs[:20]:
                opt.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
        val_loss = _eval_pairs(model, val_pairs)
    finally:
        hd.remove()
    return {"method": "LoReFT (r=4, block_5)", "params_trained": int(R.numel() + W.numel() + b.numel()), "val_loss": round(val_loss, 4)}

def _test_oft(train_pairs, val_pairs, ckpt_path: Path) -> dict:
    model, config, _, _ = load_guppy(ckpt_path)
    for p in model.parameters():
        p.requires_grad = False
    d = config.d_model
    # Блочно-діагональне ортогональне обертання (BOFT/OFT, 8 блоків по 48)
    n_blocks = 8
    bs = d // n_blocks
    A = nn.Parameter(torch.zeros(n_blocks, bs, bs))
    eye = torch.eye(bs).unsqueeze(0).expand(n_blocks, -1, -1)

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        skew = 0.5 * (A - A.transpose(-1, -2))
        Q = torch.linalg.solve(eye + skew, eye - skew)  # строго ортогональна матриця (Cayley)
        B, T, D = h.shape
        h_blk = h.view(B, T, n_blocks, bs)
        h_rot = torch.einsum("btni,nij->btnj", h_blk, Q).reshape(B, T, D)
        return (h_rot,) + out[1:] if isinstance(out, tuple) else h_rot

    hd = model.blocks[-1].register_forward_hook(_hook)
    opt = torch.optim.AdamW([A], lr=5e-3)
    try:
        for _ in range(2):
            for x, y, start in train_pairs[:20]:
                opt.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
        val_loss = _eval_pairs(model, val_pairs)
    finally:
        hd.remove()
    return {"method": "BOFT/OFT (8 ортогональних блоків, Cayley)", "params_trained": int(A.numel()), "val_loss": round(val_loss, 4)}

def _test_dora(train_pairs, val_pairs, ckpt_path: Path) -> dict:
    model, config, _, _ = load_guppy(ckpt_path)
    for p in model.parameters():
        p.requires_grad = False
    lin = model.blocks[-1].ffn.down
    W0 = lin.weight.data.clone()
    out_f, in_f = W0.shape
    r = 4
    m = nn.Parameter(W0.norm(dim=1, keepdim=True))
    A_mat = nn.Parameter(torch.randn(r, in_f) * 0.01)
    B_mat = nn.Parameter(torch.zeros(out_f, r))

    orig_fwd = lin.forward
    def dora_fwd(inp):
        W_eff = W0 + (B_mat @ A_mat)
        W_norm = W_eff / (W_eff.norm(dim=1, keepdim=True) + 1e-6)
        return F.linear(inp, m * W_norm, lin.bias)

    lin.forward = dora_fwd
    opt = torch.optim.AdamW([m, A_mat, B_mat], lr=3e-3)
    try:
        for _ in range(2):
            for x, y, start in train_pairs[:20]:
                opt.zero_grad()
                logits = model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = F.cross_entropy(logits[:, start:, :].reshape(-1, logits.size(-1)), y[:, start:].reshape(-1))
                loss.backward()
                opt.step()
        val_loss = _eval_pairs(model, val_pairs)
    finally:
        lin.forward = orig_fwd
    return {"method": "DoRA (r=4, роздільно кут + норма FFN)", "params_trained": int(m.numel() + A_mat.numel() + B_mat.numel()), "val_loss": round(val_loss, 4)}

def _test_angular_and_circuits(train_pairs, val_pairs, ckpt_path: Path) -> list[dict]:
    model, _, _, _ = load_guppy(ckpt_path)
    # 1) Збір активацій для пошуку середнього напрямку (Adaptive Angular Steering) та дисперсії каналів (Sparse Circuits)
    acts = []
    def _cap(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        acts.append(h[0, -1, :].detach().clone())
    hd = model.blocks[-1].register_forward_hook(_cap)
    with torch.no_grad():
        for x, _, _ in train_pairs[:20]:
            _ = model(x)
    hd.remove()
    A_stack = torch.stack(acts)
    target_dir = F.normalize(A_stack.mean(dim=0), dim=0)

    # Adaptive Angular Steering: 2D-обертання на кут theta=0.05 рад зі збереженням норми
    theta = torch.tensor(0.05)
    c, s = torch.cos(theta), torch.sin(theta)
    def _ang_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        proj = (h @ target_dir).unsqueeze(-1) * target_dir
        orth = h - proj
        orth_dir = orth / (orth.norm(dim=-1, keepdim=True) + 1e-6)
        # Обертаємо лише там, де косинус > 0 (адаптивно)
        mask = ((h @ target_dir) > 0).unsqueeze(-1).float()
        h_rot = (h @ target_dir).unsqueeze(-1) * (c * target_dir - s * orth_dir) + orth.norm(dim=-1, keepdim=True) * (s * target_dir + c * orth_dir)
        h2 = mask * h_rot + (1.0 - mask) * h
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = model.blocks[-1].register_forward_hook(_ang_hook)
    ang_loss = _eval_pairs(model, val_pairs)
    hd.remove()

    # Sparse Feature Circuits (Lite): знаходимо 16 найбільш «шумових» каналів (найвища дисперсія) і приглушуємо їх на 50%
    var_per_ch = A_stack.var(dim=0)
    top_noisy = torch.topk(var_per_ch, k=16).indices
    mask_vec = torch.ones(A_stack.shape[1])
    mask_vec[top_noisy] = 0.5
    def _sfc_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h2 = h * mask_vec
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    hd = model.blocks[-1].register_forward_hook(_sfc_hook)
    sfc_loss = _eval_pairs(model, val_pairs)
    hd.remove()

    return [
        {"method": "Adaptive Angular Steering (2D-обертання, θ=0.05)", "params_trained": 0, "val_loss": round(ang_loss, 4)},
        {"method": "Sparse Feature Circuits (приглушення 16 шумових каналів)", "params_trained": 0, "val_loss": round(sfc_loss, 4)},
    ]

def run_advanced_methods_suite() -> dict:
    model, config, tokenizer, _ = load_guppy(MORB_V1)
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [it for it in items if it.get("split") == "diagnostic"][:25]
    val_items = [it for it in items if it.get("split") == "validation"][:25]

    train_pairs = _prep_pairs(train_items, tokenizer, config.max_seq_len)
    val_pairs = _prep_pairs(val_items, tokenizer, config.max_seq_len)
    base_loss = round(_eval_pairs(model, val_pairs), 4)

    results = []
    results.append(_test_loreft(train_pairs, val_pairs, MORB_V1))
    results.append(_test_oft(train_pairs, val_pairs, MORB_V1))
    results.append(_test_dora(train_pairs, val_pairs, MORB_V1))
    results.extend(_test_angular_and_circuits(train_pairs, val_pairs, MORB_V1))

    for r in results:
        r["delta"] = round(r["val_loss"] - base_loss, 4)
    results.sort(key=lambda x: x["val_loss"])

    exp_dir = DATA_DIR / "experiments" / "EXP-ADV-001"
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "exp_id": "EXP-ADV-001",
        "tested_at": datetime.now().isoformat(),
        "base_val_loss": base_loss,
        "results": results,
    }
    (exp_dir / "advanced_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            \"\"\"INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES ('EXP-ADV-001', 6, 'MorbLM_v0.1', 'Тестування LoReFT, BOFT, DoRA, Angular Steering, Sparse Circuits', 'advanced_suite', 'Успішно', ?, ?)\"\"\",
            (json.dumps(summary, ensure_ascii=False), "Експериментально підтверджено" if results[0]["delta"] < -0.005 else "Спостереження"),
        )
        conn.commit()
    return summary
""", encoding="utf-8")

# 2. donors/platos_key.py — Справжній Plato's Key (CKA + Procrustes) для PyTorch-донора (або GuppyLM vs MorbLM)
(BASE_DIR / "donors/platos_key.py").write_text("""import json
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

from donors.alignment import _get_guppy_vectors, _linear_cka
from models.guppy.loader import load_guppy

DATA_DIR = Path.home() / "CGE_DATA"
BENCH_FILE = DATA_DIR / "benchmarks" / "benchmark_v1.jsonl"
MORB_V2 = DATA_DIR / "models" / "MorbLM" / "MorbLM_v0.2.pt"

def run_platos_key_pytorch(hf_model_id: str = "") -> dict:
    items = [json.loads(l) for l in BENCH_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    prompts = [it["prompt"] for it in items if it.get("split") == "diagnostic"][:20]

    g_model, g_cfg, g_tok, _ = load_guppy()
    G_mat = _get_guppy_vectors(g_model, g_cfg, g_tok, prompts)

    target_name = "MorbLM_v0.2 (внутрішній PyTorch-контроль)"
    D_mat = None

    # Якщо користувач вказав локальну/HF PyTorch-модель (наприклад luka0x12/Lyra-326M-base або Qwen/Qwen3-0.6B-Base)
    if hf_model_id.strip():
        try:
            from transformers import AutoModel, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(hf_model_id.strip())
            mod = AutoModel.from_pretrained(hf_model_id.strip(), torch_dtype=torch.float32)
            mod.eval()
            vecs = []
            with torch.no_grad():
                for p in prompts:
                    inp = tok(p, return_tensors="pt", truncation=True, max_length=128)
                    out = mod(**inp)
                    vecs.append(out.last_hidden_state[0, -1, :].cpu().float().numpy())
            D_mat = np.stack(vecs, axis=0)
            target_name = f"PyTorch Donor: {hf_model_id.strip()}"
        except Exception as e:
            target_name = f"MorbLM_v0.2 (fallback, бо HF-донор недоступний: {str(e)[:60]})"

    if D_mat is None:
        m_model, m_cfg, m_tok, _ = load_guppy(MORB_V2 if MORB_V2.exists() else None)
        D_mat = _get_guppy_vectors(m_model, m_cfg, m_tok, prompts)

    cka_val = _linear_cka(G_mat, D_mat)
    k = min(8, len(G_mat) - 2, G_mat.shape[1], D_mat.shape[1])
    Gc = G_mat - G_mat.mean(axis=0, keepdims=True)
    Dc = D_mat - D_mat.mean(axis=0, keepdims=True)
    Ug, Sg, _ = np.linalg.svd(Gc, full_matrices=False)
    Ud, Sd, _ = np.linalg.svd(Dc, full_matrices=False)
    G_red = Ug[:, :k] * Sg[:k]
    D_red = Ud[:, :k] * Sd[:k]
    G_red /= (np.linalg.norm(G_red, axis=1, keepdims=True) + 1e-8)
    D_red /= (np.linalg.norm(D_red, axis=1, keepdims=True) + 1e-8)

    split_i = int(len(G_red) * 0.7)
    R, _ = orthogonal_procrustes(G_red[:split_i], D_red[:split_i])
    train_res = float(np.linalg.norm(G_red[:split_i] @ R - D_red[:split_i]) / split_i)
    held_res = float(np.linalg.norm(G_red[split_i:] @ R - D_red[split_i:]) / max(len(G_red) - split_i, 1))

    res = {
        "tested_at": datetime.now().isoformat(),
        "pair": f"GuppyLM vs {target_name}",
        "cka_linear": round(cka_val, 4),
        "procrustes_dim": k,
        "procrustes_train_residual": round(train_res, 4),
        "procrustes_heldout_residual": round(held_res, 4),
    }
    out_dir = DATA_DIR / "donor_analysis/EXP-PLATO-001"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "platos_key.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
""", encoding="utf-8")

# 3. reports/master_report.py — Єдиний детальний звіт з поясненням КОЖНОГО тесту
(BASE_DIR / "reports/__init__.py").touch()
(BASE_DIR / "reports/master_report.py").write_text("""import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path.home() / "CGE_DATA"

def _r(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def build_master_report() -> Path:
    base = _r(DATA_DIR / "experiments/EXP-BASE-001/summary.json")
    geom = _r(DATA_DIR / "experiments/EXP-DIAG-001/geometry_summary.json")
    it_r = _r(DATA_DIR / "experiments/EXP-ITER-001/iterative_summary.json")
    lab = _r(DATA_DIR / "experiments/EXP-LAB-001/lab_summary.json")
    adv = _r(DATA_DIR / "experiments/EXP-ADV-001/advanced_summary.json")
    don = _r(DATA_DIR / "donor_analysis/EXP-DONOR-001/donor_summary.json")
    plato = _r(DATA_DIR / "donor_analysis/EXP-PLATO-001/platos_key.json")
    opt = _r(DATA_DIR / "experiments/EXP-OPT-002/opt_summary.json")
    spar_md = DATA_DIR / "knowledge_base/Sparring_Report_v02.md"

    lines = [
        "# 📘 Повний лабораторний звіт CGE Studio v1.1 (GuppyLM → MorbLM)",
        f"- **Оновлено:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "## 1. Базова оцінка (Baseline Evaluation)",
        "- **Що це за тест:** Перевірка еталонної `GuppyLM` на 240 українських завданнях (180 із рідного домену `eval.jsonl` + 60 загального контролю) без жодних змін ваг.",
        f"- **Результат:** Точність **{base.get('overall_accuracy', '—')}%**, швидкість **{base.get('avg_tok_per_sec', '—')} tok/s**.",
        "",
        "## 2. Геометрична діагностика та LASER (SVD-очищення)",
        "- **Що це за тест:** Вимірює норми активацій, ефективний ранг (скільки вимірів із 384 реально використовує модель) та перевіряє **LASER** — відкидання шумових сингулярних компонент в останньому FFN без навчання.",
        f"- **Результат:** Base loss = `{geom.get('base_loss_20', '—')}`, LASER 50% = `{geom.get('laser_last_ffn_down', {}).get('keep_50pct', {}).get('loss', '—')}`.",
        "",
        "## 3. Iterative Computation (ідея Basil / рекурентний прохід)",
        "- **Що це за тест:** Повторно пропускає прихований стан через останній Transformer-блок зі збереженням норми вектора (принцип `Eq. 4`), щоб перевірити, чи допомагає моделі «подумати двічі» без навчання.",
        f"- **Результат:** R1 (стандарт) = `{it_r.get('runs', {}).get('R1_standard', {}).get('avg_loss', '—')}`, R2 (+1 прохід + норма) = `{it_r.get('runs', {}).get('R2_1extra_norm', {}).get('avg_loss', '—')}`.",
        "",
        "## 4. Лабораторія без навчання (LASER, Norm Calibration Eq. 4, Angular De-collapse)",
        "- **Що це за тест:** Порівнює 4 методи втручання в активації та ваги на валідаційній вибірці без донавчання.",
        f"- **Результат:** Найкращий метод — **`{lab.get('best_intervention', {}).get('method', '—')}`** (Δ loss = `{lab.get('best_intervention', {}).get('delta', '—')}`).",
        "",
        "## 5. Розширені методи v1.1 (LoReFT, BOFT/OFT, DoRA, Adaptive Angular Steering, Sparse Feature Circuits)",
        "- **Що це за тест:** Тестує хірургічне навчання представлень (**LoReFT**), ортогональне обертання ваг (**BOFT/OFT**), роздільну адаптацію кута й норми (**DoRA**), 2D-обертання активацій (**Adaptive Angular Steering**) та приглушення шумових каналів (**Sparse Feature Circuits**) за `assistant-only loss` (практика **Lyra**).",
        f"- **Базовий assistant-only val loss:** `{adv.get('base_val_loss', '—')}`",
        "",
        "| Метод | Навчених параметрів | Val Loss | Δ vs Base |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in adv.get("results", []):
        lines.append(f"| {r['method']} | {r['params_trained']} | {r['val_loss']} | {r['delta']:+.4f} |")

    lines += [
        "",
        "## 6. Порівняння з донором (LapaLM) та Plato's Key (CKA + Orthogonal Procrustes)",
        "- **Що це за тест:** Рівень 1 — порівняння точності відповідей `GuppyLM` vs `lapa:latest`. Рівень 2 (**Plato's Key**) — вимірювання геометричної схожості (**CKA**) та похибки ортогонального вирівнювання (**Procrustes**) на відкладених прикладах.",
        f"- **Результат (поведінка):** GuppyLM = **{don.get('guppy_accuracy', '—')}%** | Донор `{don.get('donor_model', 'lapa:latest')}` = **{don.get('donor_accuracy', '—')}%**.",
        f"- **Результат (Plato's Key):** Пара `{plato.get('pair', '—')}` → **CKA = `{plato.get('cka_linear', '—')}`**, Procrustes held-out residual = **`{plato.get('procrustes_heldout_residual', '—')}`**.",
        "",
        "## 7. Фінальний спаринг: GuppyLM vs MorbLM v0.2",
        "- **Що це за тест:** Чесне порівняння еталонної `GuppyLM` та оптимізованої `MorbLM v0.2` на всіх 240 завданнях (включно з закритими 60 `held-out`).",
    ]
    if spar_md.exists():
        lines.append("")
        lines.append(spar_md.read_text(encoding="utf-8"))

    out_path = DATA_DIR / "knowledge_base/Full_Research_Report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    return out_path
""", encoding="utf-8")

# 4. Оновлюємо app/main.py: додаємо v1.1 методи, поле PyTorch-донора, Повний звіт і кнопку КОПІЮВАТИ
(BASE_DIR / "app/main.py").write_text("""import asyncio
import json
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
from donors.platos_key import run_platos_key_pytorch
from interventions.advanced_methods import run_advanced_methods_suite
from interventions.lab import run_phase_6_lab
from interventions.recurrent import run_phase_4_iterative
from models.morb.creator import run_phase_5_create_morblm
from optimization.controller import run_phase_9_optimize
from reports.master_report import build_master_report

init_db()
DATA_DIR = Path.home() / "CGE_DATA"

STATUS_COLORS = {
    "Очікує": "text-gray-400",
    "Виконується": "text-amber-400 font-semibold",
    "Успішно": "text-emerald-400 font-semibold",
    "Помилка": "text-rose-400 font-semibold",
}

REPORTS = {
    "📘 Повний звіт (Усі тести)": DATA_DIR / "knowledge_base/Full_Research_Report.md",
    "⚔️ Спаринг": DATA_DIR / "knowledge_base/Sparring_Report_v02.md",
    "📊 Baseline": DATA_DIR / "experiments/EXP-BASE-001/GuppyLM_Baseline_Report.md",
    "📐 Геометрія": DATA_DIR / "experiments/EXP-DIAG-001/GuppyLM_Geometry_Report.md",
    "🧪 Лабораторія": DATA_DIR / "experiments/EXP-LAB-001/Intervention_Comparison_Report.md",
    "🧬 Донор Lapa": DATA_DIR / "donor_analysis/EXP-DONOR-001/Donor_Alignment_Report.md",
}

@ui.page("/")
def dashboard():
    ui.dark_mode().enable()
    ui.query("body").style("background-color: #0b0d10; color: #e5e7eb;")
    current_report_text = {"text": ""}

    with ui.column().classes("w-full max-w-4xl mx-auto p-4 sm:p-6 gap-5"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label("CGE Studio").classes("text-3xl font-bold text-white tracking-tight")
                ui.label("Research & Optimization Center • v1.1 (Full Methods)").classes("text-sm text-gray-400")
            ui.badge("Локальний CPU-режим", color="emerald").classes("text-xs px-3 py-1")

        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-xl p-3"):
            with ui.row().classes("w-full items-center justify-between text-xs text-gray-300"):
                cpu_lbl = ui.label("CPU: --%")
                ram_lbl = ui.label("RAM: -- / -- GB (ліміт CGE: 22 GB)")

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

        # ЄДИНА ПАНЕЛЬ ЗАПУСКУ
        with ui.card().classes("w-full bg-[#14171d] border border-emerald-800/60 rounded-2xl p-5 gap-3"):
            ui.label("Автономний цикл v1.1 (Усі методи + Plato's Key + Спаринг)").classes("text-lg font-bold text-white")
            with ui.grid(columns=3).classes("w-full gap-3"):
                path_input = ui.input(label="Папка GuppyLM", value=str(Path.home() / "guppylm"))
                donor_input = ui.input(label="Ollama Донор / Аналітик", value="lapa:latest")
                hf_input = ui.input(label="PyTorch Донор (опц., HF ID)", placeholder="порожньо = локальний MorbLM")

            run_full_btn = ui.button("▶ ЗАПУСТИТИ ПОВНИЙ ЦИКЛ v1.1 (УСІ МЕТОДИ + ЗВІТ)", color="emerald").classes(
                "w-full h-12 text-base font-bold"
            )
            log_box = ui.log(max_lines=60).classes(
                "w-full h-48 bg-[#0b0d10] border border-gray-800 rounded-xl p-2 text-xs font-mono text-gray-300"
            )

        # ПЕРЕГЛЯДАЧ ЗВІТІВ + КНОПКА КОПІЮВАННЯ
        with ui.card().classes("w-full bg-[#14171d] border border-gray-800 rounded-2xl p-5 gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("📄 Лабораторні звіти").classes("text-lg font-bold text-white")
                async def copy_report():
                    txt = current_report_text["text"]
                    if not txt:
                        ui.notify("Немає тексту для копіювання", type="warning")
                        return
                    await ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(txt)})")
                    ui.notify("Текст звіту скопійовано в буфер обміну!", type="positive")
                ui.button("📋 Копіювати звіт", on_click=copy_report, color="blue").props("size=sm")

            report_title = ui.label("Оберіть звіт або запустіть цикл").classes("text-xs text-gray-400 w-full")
            report_view = ui.markdown("*Звіт з'явиться тут автоматично після завершення циклу.*").classes(
                "w-full bg-[#0b0d10] border border-gray-800 rounded-xl p-4 text-sm overflow-x-auto"
            )

            def open_report(name: str):
                p = REPORTS[name]
                if p.exists():
                    txt = p.read_text(encoding="utf-8")
                    current_report_text["text"] = txt
                    report_title.set_text(f"Файл: {p}")
                    report_view.set_content(txt)
                else:
                    current_report_text["text"] = ""
                    report_title.set_text(f"Файл ще не створено: {p}")
                    report_view.set_content("*Цей звіт ще не згенеровано. Запустіть повний цикл.*")

            with ui.row().classes("w-full flex-wrap gap-2"):
                for r_name in REPORTS:
                    ui.button(r_name, on_click=lambda n=r_name: open_report(n)).props("outline size=sm")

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

                log_box.push("[Фаза 1] Benchmark v1.1 (eval.jsonl + контроль)...")
                m1 = await asyncio.to_thread(build_benchmark_v1)
                log_box.push(f"  ✓ Створено {m1['total_items']} завдань")
                refresh_ui()

                log_box.push("[Фаза 2] Базова оцінка GuppyLM...")
                m2 = await asyncio.to_thread(run_baseline_evaluation)
                log_box.push(f"  ✓ Точність: {m2['overall_accuracy']}% | {m2['avg_tok_per_sec']} tok/s")
                refresh_ui()

                log_box.push("[Фаза 3] Геометрична діагностика (норми, Effective Rank, LASER)...")
                m3 = await asyncio.to_thread(run_phase_3_diagnostics)
                log_box.push(f"  ✓ Base loss: {m3['base_loss_20']} | LASER 50%: {m3['laser_last_ffn_down']['keep_50pct']['loss']}")
                refresh_ui()

                log_box.push("[Фаза 4] Iterative Computation (Basil/Recurrent)...")
                m4 = await asyncio.to_thread(run_phase_4_iterative)
                log_box.push(f"  ✓ R1: {m4['runs']['R1_standard']['avg_loss']} | R2 (+норма): {m4['runs']['R2_1extra_norm']['avg_loss']}")
                refresh_ui()

                log_box.push("[Фаза 5] Клонування GuppyLM → MorbLM v0.1...")
                await asyncio.to_thread(run_phase_5_create_morblm)
                log_box.push("  ✓ MorbLM_v0.1 створено")
                refresh_ui()

                log_box.push("[Фаза 6A] Лабораторія без навчання (LASER, Eq. 4, Angular)...")
                m6 = await asyncio.to_thread(run_phase_6_lab)
                log_box.push(f"  ✓ Найкращий: {m6['best_intervention']['method']} (Δ={m6['best_intervention']['delta']:+.4f})")

                log_box.push("[Фаза 6B] Розширені методи v1.1 (LoReFT, BOFT, DoRA, Angular Steering, Sparse Circuits)...")
                adv = await asyncio.to_thread(run_advanced_methods_suite)
                top_adv = adv["results"][0]
                log_box.push(f"  ✓ Лідер v1.1: {top_adv['method']} (loss {adv['base_val_loss']} → {top_adv['val_loss']}, Δ={top_adv['delta']:+.4f})")
                refresh_ui()

                log_box.push(f"[Фаза 7A] Поведінковий донор ({donor_input.value})...")
                m7 = await asyncio.to_thread(run_phase_7_donor_alignment, donor_input.value)
                log_box.push(f"  ✓ GuppyLM: {m7['guppy_accuracy']}% | {donor_input.value}: {m7['donor_accuracy']}%")

                log_box.push("[Фаза 7B] Plato's Key (PyTorch CKA + Orthogonal Procrustes)...")
                pk = await asyncio.to_thread(run_platos_key_pytorch, hf_input.value)
                log_box.push(f"  ✓ {pk['pair']} | CKA={pk['cka_linear']} | Procrustes held-out={pk['procrustes_heldout_residual']}")
                refresh_ui()

                log_box.push("[Фаза 8] External Analyst...")
                m8 = await asyncio.to_thread(run_phase_8_analyst, donor_input.value)
                log_box.push(f"  ✓ Джерело: {m8['source']} | Метод: {m8['recommendation']['target_method']}")
                refresh_ui()

                log_box.push("[Фаза 9] Self-Optimization Controller...")
                m9 = await asyncio.to_thread(run_phase_9_optimize)
                log_box.push(f"  ✓ Val: {m9['val_loss_before']} → {m9['val_loss_after']} | {m9['promoted_model']}")
                refresh_ui()

                log_box.push("[СПАРИНГ] GuppyLM vs MorbLM v0.2...")
                sp = await asyncio.to_thread(run_sparring_v02)
                log_box.push(f"  ✓ GuppyLM: {sp['guppy_acc']}% | MorbLM v0.2: {sp['morb_acc']}% (Δ={sp['delta_acc']:+.2f} п.п.)")

                await asyncio.to_thread(build_master_report)
                log_box.push("=== УСІ МЕТОДИ v1.1 ЗАВЕРШЕНІ! Повний звіт відкрито нижче. ===")
                open_report("📘 Повний звіт (Усі тести)")
                refresh_ui()
                ui.notify("Повний цикл v1.1 завершено!", type="positive")
            except Exception as e:
                log_box.push(f"❌ ПОМИЛКА: {e}")
                ui.notify(f"Помилка: {e}", type="negative")
                refresh_ui()
            finally:
                run_full_btn.enable()

        run_full_btn.on_click(handle_full_cycle)
        refresh_ui()
        open_report("📘 Повний звіт (Усі тести)")

        def update_metrics():
            m = get_system_metrics()
            cpu_lbl.set_text(f"CPU: {m['cpu_percent']:.1f}%")
            ram_lbl.set_text(f"RAM: {m['ram_used_gb']} / {m['ram_total_gb']} GB ({m['ram_percent']}%)")

        ui.timer(2.0, update_metrics)

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="CGE Studio", host="0.0.0.0", port=8090, reload=False, show=False)
""", encoding="utf-8")

print("✅ CGE Studio v1.1 (усі методи + Plato's Key + Повний звіт + кнопка Копіювати) встановлено!")
