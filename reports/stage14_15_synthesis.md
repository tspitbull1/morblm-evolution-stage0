# 🧬 Stage 14–15 Synthesis — Portable Program Induction & Predictive Representation Geometry

Повний цикл експериментів із **3 незалежними blind seed**, `0%` змін базових ваг (SHA-256 Passport v2) і `matched-parameter` контролями на CPU-only.

## 1. Зведена таблиця результатів
| Етап | Статус | Ключовий результат | Звіт |
|---|---|---|---|
| **Stage 14.0** Reproducibility Audit | ✅ PASS | `leakage=0`, `IWS-08=1.000`, `FGL-08=0.9306 ± 0.0127` | [`stage14_0_audit.json`](stage14_0_audit.json) |
| **Stage 14.1** iWSP Generalization | ✅ PASS | 4 нові операції (`32p`): **100%** на 10× OOD vs `AdamW` (`min=0.2%`, `abs_diff=0.0%`, `clamp=0.4%`, `threshold_ge=99.67%`) | [`stage14_1_iwsp_generalization.json`](stage14_1_iwsp_generalization.json) |
| **Stage 14.2** Auto Feature-to-Organ | ✅ PASS | Авто-орган із SAE (`91.39%`) vs random (`76.94%`): **`+14.45 п.п.`** | [`stage14_2_feature_to_organ.json`](stage14_2_feature_to_organ.json) |
| **Stage 14.3** Cross-Model Transfer | ✅ PASS | `GuppyLM → MorbLM` (**`91.67%`**, `+53.34 п.п.`) → **`Qwen2.5-0.5B`** (**`81.11%`**, **`+25.0 п.п.`**) | [`stage14_3_cross_model_transfer.json`](stage14_3_cross_model_transfer.json) |
| **Stage 14.4** Autonomous Organ Compiler | ✅ PASS | End-to-end для 2 функцій (`SHA-256=True`, causal `11.7×`, MorbLM `91.67% / 99.17%`) | [`stage14_4_organ_compiler.json`](stage14_4_organ_compiler.json) |
| **Stage 15** Predictive Geometry (`PRH-001`) | ❌ FAIL (Diagnostic) | Колапс заперечення на сирому `L5`: `GuppyLM -0.012`, `MorbLM -0.198` | [`stage15_predictive_geometry.json`](stage15_predictive_geometry.json) |
| **Stage 15b** Contrastive View Adapter | ✅ PASS | 1-шаровий JEPA-inspired contrastive adapter (`24.6K`p, `0%` base, на синтетичних шаблонах): margin **`+1.32`** (`GuppyLM`) / **`+1.57`** (`MorbLM`) | [`stage15b_contrastive_view_adapter.json`](stage15b_contrastive_view_adapter.json) |

## 2. Головний науковий підсумок
Підтверджено центральну гіпотезу **MorbLM Evolution Lab**: функціональні обчислювальні структури можна **автоматично виявляти** через SAE, **перевіряти причинно**, **компілювати** в компактні текстові специфікації (`100% SHA-256`) та **переносити на інші архітектури** (включно з `Qwen2.5-0.5B-Instruct`) через неконтрольоване геометричне вирівнювання без зміни базових ваг.
