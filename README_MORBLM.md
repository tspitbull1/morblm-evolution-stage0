# 🧬 MorbLM Evolution Lab

Локальна дослідницька платформа для аудиту, навчання, геометричної та модульної модернізації власної 10.3M-параметрової мовної моделі **MorbLM** на CPU-only обладнанні (локальне CPU-середовище: Ubuntu Linux, Intel Core 5 120U, 32 GB RAM, 1 TB SSD, FP32).

> **Зв'язок із CGE Studio:** `MorbLM Evolution Lab` використовує дослідницьку інфраструктуру [`CGE Studio`](README.md) (`v1.29.2`), але ваги моделі **MorbLM** (`v0.2`–`v0.4b+`) версіонуються незалежно.
> **Науковий контроль:** `GuppyLM_baseline.pt` (10,348,032 params, ~41.4 MB FP32) залишається незмінним; усі перевірки йдуть через `Train / Validation / Blind` та стандарт **Training Passport v2**.

## Ключові результати
- **SFT (`MorbLM_v0.4b_sft`):** `stage2_v1` Blind **`94.53%`** (`value_exact = 89.06%`, `abstain = 100%`); зовнішній `MEM-10 Blind` (`N=360`): `22.78%` (`insuff = 91.11%`, `value = 0.0%` — зафіксовано зсув шаблону).
- **Stage 12 — Portable Geometric Organs (`GOR-01`–`GOR-06b`):**
  - `GOR-01` (CKA): пік узгодження `GuppyLM` vs `MorbLM_v0.4b` на `layer_5` (**`0.6400`**).
  - `GOR-04` (Socket-only Control): заморожене донорське ядро + `HostSocket` (**`0.57 ± 0.097`**) проти випадкового ядра + `Socket-only` (**`0.00`**) за ідентичних `36,865` параметрів (`0%` змін базових ваг).
  - `GOR-05` (INT8): стиснення органа `162.38 KB → 40.89 KB` (`3.97×`) без втрати точності (`Δ = 0.0000`).
  - `GOR-06b` (Gated Router): лінійний роутер (`1,155` params, `4.51 KB`) усунув інтерференцію композиції (`s2` відновлено `0.000 → 0.900`, routing `96.7–100%`).
- **Stage 13 — Interpretable Weight-Space Programming (`iWSP`):**
  - `IWS-01` (`a == b`, 9 params) та `IWS-02` (`max(a,b)` & `b-a`, 17 params + 57-word Text Bottleneck): **`100.0%`** на In-Dist та 10× OOD Blind (`N=1000`) проти `0.0–49.8%` у градієнтного `AdamW`.

- **Stage 13 `IWS-06` (Unified Controller) vs Stage 5 Full SFT:** лінійний Gated Router + iWSP (`1,181` params / `4.61 KB`, `0%` змін базових ваг) дали **`100% / 100% / 98.33%`** E2E на 3 сліпих наборах, тоді як Full SFT (`v0.5`) дав лише `13%` на арифметиці й обвалив `stage2_v1` до `10%`.

- **Stage 13 `IWS-07` & `IWS-08`:** усі 3 iWSP-органи (`32` params / `128 B`) пройшли перевірку **Text Bottleneck** зі 100% збігом SHA-256, а нейро-символічний гібрид `IWS-08` дав **`100.0%`** (`FA=0`, `0.056s`) на зовнішньому `MEM-10 Blind (N=360)`.

## Навігація
- Повний журнал етапів і таблиця результатів: [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md)
- Відтворюваність і контрольні суми CGE Studio: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- Загальна документація CGE Studio: [`README.md`](README.md)
- Порівняльний звіт **Full SFT vs GOR vs iWSP**: [`reports/stage12_13_synthesis.md`](reports/stage12_13_synthesis.md)
- Фінальний звіт **Feature Geometry Lab (`FGL-01`–`FGL-10`)**: [`reports/fgl_final_synthesis.md`](reports/fgl_final_synthesis.md)
- Фінальний звіт **Stage 14–15 (Portable Program Induction & JEPA)**: [`reports/stage14_15_synthesis.md`](reports/stage14_15_synthesis.md)

## ⚡ Продуктивність MorbLM Runtime v1.0 (Stage 16.1–16.2, CPU-only)

**Розділення версій:**
- **Backbone weights:** `MorbLM v0.4b_sft` (`34,301.8 KB`, заморожені, `0%` змін)
- **Unified Runtime:** `MorbLM Runtime v1.0` (`+694.4 KB` бандл, `+2.02%`, `SHA-256` перевірено)
- **CGE Studio:** `v1.29.2`

**Чесний парний бенчмарк (однакові запити та `N=20`):**
| Задача (`N=20`) | `MorbLM Runtime v1.0` | `Baseline Gen` (`v0.4b`) | Прискорення |
|---|---:|---:|---:|
| **Арифметика (`IWS-03` vs 8 tok)** | `0.093 ms` (`100.0%`) | `54.741 ms` (`0.0%`) | **588.6×** |
| **`MEM-10` Blind (`IWS-08` vs 12 tok)** | `0.750 ms` (`100.0%`) | `97.653 ms` (`0.0%`) | **130.2×** |

- Повний звіт: [`reports/morblm_v1_performance_benchmark.json`](reports/morblm_v1_performance_benchmark.json)
- Фінальний звіт **Stage 16 (Modular Runtime & Organ Protocol)**: [`reports/stage16_final_synthesis.md`](reports/stage16_final_synthesis.md)
- Фінальний звіт **Stage 17 (Reliability, Benchmark v2 & Protocol Ablation)**: [`reports/stage17_final_synthesis.md`](reports/stage17_final_synthesis.md)
- Технічний препринт **v1.29.2** (UA / EN): [`docs/PREPRINT_v1_29_0.md`](docs/PREPRINT_v1_29_0.md) · [`docs/PREPRINT_v1_29_0_EN.md`](docs/PREPRINT_v1_29_0_EN.md)
- Release Notes **v1.29.2**: [`docs/RELEASE_NOTES_v1_29_0.md`](docs/RELEASE_NOTES_v1_29_0.md)
