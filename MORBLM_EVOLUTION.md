# MorbLM Evolution Lab

Локальна дослідницька система для аудиту, навчання, геометричної та архітектурної модернізації мовної моделі **MorbLM** у локальному CPU-середовищі (Ubuntu Linux, Intel Core 5 120U, 32 GB RAM, 1 TB SSD, CPU-first FP32).

> **Версіонування:** `CGE Studio` (дослідницька інфраструктура, `v1.29.2`) і `MorbLM` (ваги моделі, `v0.2`–`v0.4b+`) версіонуються **незалежно**.
> **Науковий принцип:** `GuppyLM_baseline.pt` зберігається як незмінний контроль; усі експерименти проходять через `Train / Validation / Blind`.

## Паспорт базової моделі (`GuppyLM_baseline` / `MorbLM`)
- **Архітектура:** `custom_gpt`, **10,348,032** параметрів (~41.4 MB FP32), 6 шарів, `d_model=384`, `n_heads=6`, FFN `768`, LayerNorm, learned `pos_emb`
- **Словник і контекст:** BPE **3,866** токенів у матриці **4,096**, `max_seq_len=256`

## Прогрес MorbLM (Stage 0 – Stage 4b)
| Етап | Статус | Ключовий результат | Артефакти |
|---|---|---|---|
| **Stage 0 — Audit & Passport** | ✅ Done | Паспорт 10.3M, SHA-256, `v0.2 == v0.2_LASER_win` | [`reports/stage0_audit.md`](reports/stage0_audit.md) |
| **Stage 1 — Behavioral Baseline** | ✅ Done | `v0.3c_sft`: `0.0000` на `numeric_direct` і `temporal_transition` (MEM-10 Blind) | [`reports/stage1_baseline.md`](reports/stage1_baseline.md) |
| **Stage 2 — Dataset Factory** | ✅ Done | `datasets/stage2_v1`: 3,600 ChatML прикладів, 569 унікальних відповідей, ≤200 BPE токенів | [`datasets/stage2_v1/manifest.json`](datasets/stage2_v1/manifest.json) |
| **Stage 4 — SFT v0.4** | ✅ Done | `stage2_v1` Blind: `strict=0.6797`, `value=0.3594`, `abstain=1.0000` | [`reports/stage4_sft_v04.md`](reports/stage4_sft_v04.md) |
| **Stage 4b — SFT v0.4b + MEM-10** | ✅ Done | `stage2_v1` Blind: `0.9453` (`value=0.8906`); MEM-10 Blind: `strict=0.2278` (`value=0.0`, `insuff=0.9111`) | [`reports/stage4b_sft_v04b.md`](reports/stage4b_sft_v04b.md) |
| **Stage 5 — Verified Reasoning SFT (`v0.5`)** | ✅ Done (Negative) | `format_valid=100%`, але `verifier_exact=13.0%` (`delta=0%`, `add_sub=2.9%`, `max=36.4%`) + катастрофічне забування `stage2_v1` (`100% → 10%`) | [`reports/stage5_reasoning_verifier.json`](reports/stage5_reasoning_verifier.json) |

## Stage 12 — Portable Geometric Organ (`GOR-01`–`GOR-07`, статус: 🔄 Partial / Active)
| Етап | Статус | Чесний результат | Артефакти |
|---|---|---|---|
| **GOR-01** Representation Mapping | ✅ Done | Пошаровий CKA `GuppyLM` vs `MorbLM_v0.4b`: `0.500 → 0.640` (пік на `layer_5`) | [`reports/stage12_gor01_cka.json`](reports/stage12_gor01_cka.json) |
| **GOR-02** Organ Extraction | ✅ Done | Орган `41,569` params (`162.38 KB`) на замороженому `GuppyLM`: `0.00 → 0.58` (Binary `L5`) | [`reports/stage12_gor_binary_L5_passport.json`](reports/stage12_gor_binary_L5_passport.json) |
| **GOR-03** Frozen Transfer | ❌ Negative | Перенесення без адаптації на `MorbLM`: `0.00` (`TPR_frozen = 0.0`) | [`reports/stage12_gor_binary_L5_passport.json`](reports/stage12_gor_binary_L5_passport.json) |
| **GOR-04** Socket Alignment | ✅ Verified | Donor Core + Socket **`0.57 ± 0.097`** (`ТАК=0.82`, `НІ=0.32`) vs Socket-only control **`0.00`** (`36,865` params, `Δ=+0.57`) | [`reports/stage12_gor04_socket_control.json`](reports/stage12_gor04_socket_control.json) |
| **GOR-05** INT8 Quantization | ✅ Done | `162.38 KB → 40.89 KB` (`3.97×`), `Δstrict_exact = 0.0000`, `Δloss = -0.00035` | [`reports/stage12_gor05_quant.json`](reports/stage12_gor05_quant.json) |
| **GOR-06** Organ Composition | ❌ Negative | Без роутера: деструктивна інтерференція (`s2: 1.000 → 0.000`) | [`reports/stage12_gor06_composition.json`](reports/stage12_gor06_composition.json) |
| **GOR-06b** Gated Router | ✅ Done | Роутер `1,155` params (`4.51 KB`): routing `96.7–100%`, `s2` відновлено `0.000 → 0.900` (`L=0.0024`) | [`reports/stage12_gor06b_gated_router.json`](reports/stage12_gor06b_gated_router.json) |
| **GOR-07** Blind Generalization | ✅ Done | Зовнішній `MEM-10 Blind` (N=360): `strict=0.0` (`Δ=-0.2278` vs `v0.4b`) | [`reports/stage12_gor07_mem10.json`](reports/stage12_gor07_mem10.json) |

## Stage 13 — Interpretable Weight-Space Programming (`iWSP`, статус: 🔄 Active)
| Етап | Статус | Мета | Артефакти |
|---|---|---|---|
| **IWS-01** Programmed Weights | ✅ Done | 9-param ReLU (`a == b`): iWSP **100.0%** (In-Dist & 10× OOD, `N=1000`) vs AdamW **49.8%** vs Random **50.0%** | [`reports/stage13_iws01_pilot.json`](reports/stage13_iws01_pilot.json) |
| **IWS-02** Arithmetic + Text Bottleneck | ✅ Done | 17-param ReLU (`max`, `delta`): iWSP & 57-word Text Bottleneck **100.0%** (In-Dist & 10× OOD, `MAE=0.0`) vs AdamW **0.0%** | [`reports/stage13_iws02_arithmetic.json`](reports/stage13_iws02_arithmetic.json) |
| **IWS-05** Hybrid MorbLM + iWSP | ✅ Done | 26 params (104 B) у гібриді з `MorbLM_v0.4b`: **100.0%** на Binary & Delta/Max vs `0.0–57%` у `GOR-04` (0.01s) | [`reports/stage13_iws05_hybrid_morblm.json`](reports/stage13_iws05_hybrid_morblm.json), [`reports/stage12_13_synthesis.md`](reports/stage12_13_synthesis.md) |
| **IWS-06** Unified Controller (`Router + iWSP`) | ✅ Done | 1,181 extra params (`4.61 KB`, 0% base change): E2E **`100.0%`** (`stage2_v1`), **`100.0%`** (`delta/max`), **`98.33%`** (`binary`) | [`reports/stage13_iws06_unified_controller.json`](reports/stage13_iws06_unified_controller.json) |
| **IWS-07** Full Text Bottleneck + `add_sub` | ✅ Done | 32 params (128 B): 3 органи відновлено з компактних матричних специфікацій (5–7 слів кожна; розширення 57-слівного прототипу `IWS-02`), **100% SHA-256 match** (In-Dist & 10× OOD), `add_sub` **100.0%** vs `2.94%` SFT | [`reports/stage13_iws07_text_bottleneck.json`](reports/stage13_iws07_text_bottleneck.json) |
| **IWS-08** Hybrid `MEM-10` Solver | ✅ Done | Детермінований нейро-символічний солвер на фіксованій схемі `MEM-10` (парсер + 26 params `IWS-01/02`): **`100.0%`** (`FA=0`, `0.056s`) — точне структуроване обчислення, не довільне NL-міркування | [`reports/stage13_iws08_mem10_hybrid.json`](reports/stage13_iws08_mem10_hybrid.json) |


## Feature Geometry Lab (`FGL-01`–`FGL-10`, базовий контроль: незмінний `GuppyLM_baseline`)
| Етап | Статус | Ключовий результат | Артефакти |
|---|---|---|---|
| **FGL-01** Sparse Autoencoder (`L5`, 4×) | ✅ Done | `cosine=0.9960`, `MSE=0.003457`, `L0=188.66` (12.28%), `dead=62.11%` (9.11s CPU) | [`reports/fgl01_sae_guppy.json`](reports/fgl01_sae_guppy.json) |
| **FGL-02** Feature Atlas | ✅ Done | Чіткі доменні фічі (`L5`): `facts=F973(0.229)`, `binary=F982(0.213)`, `reasoning=F265(0.371)` (0.79s) | [`reports/fgl02_feature_atlas.json`](reports/fgl02_feature_atlas.json) |
| **FGL-03** Causal Steering / Ablation | ✅ Done | Причинний KL vs контроль: `facts 4.29×`, `binary 18.87×`, `reasoning 24.25×` (Ablation) / `4.19–19.62×` (Amp3×) | [`reports/fgl03_causal_steering.json`](reports/fgl03_causal_steering.json) |
| **FGL-04** Multi-Layer SAE (`L2–L5`) | ✅ Done | Селективність росте `L2 (0.152) → L5 (0.210)`, пік на `L5` (`cos=0.977`, збіг із CKA `GOR-01`) | [`reports/fgl04_multilayer_sae.json`](reports/fgl04_multilayer_sae.json) |
| **FGL-05** TopK SAE / Dead-Feature Fix | ✅ Done (Partial) | `K=32`: `L0=31.97` (5.9× розрідженіше), `cos=0.9871`, але `dead=85.03%` (конкуренція TopK потребує AuxK) | [`reports/fgl05_topk_sae.json`](reports/fgl05_topk_sae.json) |
| **FGL-06** Cross-Model Feature Alignment | ✅ Done | Слабке пряме узгодження residual stream `L5` після SFT (`raw_cos=-0.0124`, zero-shot SAE `cos=0.0838`, `10.67%` фіч `>0.50`): вказує на зміщення/поворот координатного базису відносно `GuppyLM` і пояснює `GOR-03=0%` | [`reports/fgl06_cross_model_alignment.json`](reports/fgl06_cross_model_alignment.json) |
| **FGL-07** Feature-Guided Organ Placement | ✅ Done | Роутер на 15 SAE-фічах (`48` params, **24.06×** менше за raw `L5`): **`96.67%`** vs `88.0%` random control | [`reports/fgl07_feature_guided_placement.json`](reports/fgl07_feature_guided_placement.json) |
| **FGL-08** Abstention Detection & Causal Circuit | ✅ Done | `Top-10` контур (11 params): **`94.17%`** blind `MEM-10` (`Top-5 ABSTAIN` `[1459,67,256,974,1510]`, 6 params = `75.83%`); причинний KL **28.75×** (Abl) / **20.74×** (Amp3×, `60%` flip) | [`reports/fgl08_abstention_circuit.json`](reports/fgl08_abstention_circuit.json) |
| **FGL-09** Sparse Steering vs SFT | ✅ Done | 10 фіч (`0%` base): always-on дає `60%` target flip, але `47.5%` collateral (`1.55×`); **router-gated = `0.0%` forgetting** vs `90%` Full SFT | [`reports/fgl09_sparse_steering_vs_sft.json`](reports/fgl09_sparse_steering_vs_sft.json) |
| **FGL-10** Blind Causal Validation | ❌ Failed (Near-Miss) | Новий `seed=202699`: `acc=88.33%` (<90%), Abl `6.16×` (PASS), Amp `4.45×` (<5×), `0%` base change (Passport v2) | [`reports/fgl10_blind_causal_validation.json`](reports/fgl10_blind_causal_validation.json), [`reports/fgl_final_synthesis.md`](reports/fgl_final_synthesis.md) |


## Stage 14–15 — Portable Program Induction & Predictive Representation Geometry
| Етап | Статус | Ключовий результат (3 seeds, CPU) | Артефакти |
|---|---|---|---|
| **Stage 14.0** Reproducibility Audit | ✅ PASS | `leakage=0`, `IWS-08=1.000`, `FGL-08=0.9306 ± 0.0127`, `SHA-256` зафіксовано | [`reports/stage14_0_audit.json`](reports/stage14_0_audit.json) |
| **Stage 14.1** iWSP Generalization | ✅ PASS | 4 нові операції (`32p`): **100%** на 10× OOD vs `AdamW` (`min=0.2%`, `abs_diff=0.0%`, `clamp=0.4%`, `threshold_ge=99.67%`) | [`reports/stage14_1_iwsp_generalization.json`](reports/stage14_1_iwsp_generalization.json) |
| **Stage 14.2** Auto Feature-to-Organ | ✅ PASS | Авто-орган із SAE (`91.39%`) vs matched random (`76.94%`): **`+14.45 п.п.`** | [`reports/stage14_2_feature_to_organ.json`](reports/stage14_2_feature_to_organ.json) |
| **Stage 14.3** Cross-Model Transfer | ✅ PASS | Заморожений 10-нейронний орган `GuppyLM` → `MorbLM` (**`91.67%`** vs `38.33%`, `+53.34 п.п.`; Procrustes `80.55%`) → **`Qwen2.5-0.5B`** (**`81.11%`** vs `56.11%`, **`+25.0 п.п.`**) | [`reports/stage14_3_cross_model_transfer.json`](reports/stage14_3_cross_model_transfer.json) |
| **Stage 15** Predictive Geometry (`PRH-001`) | ❌ FAIL (Diagnostic) | Семантичний колапс заперечення на `L5`: `GuppyLM margin=-0.012`, `MorbLM=-0.198`; Procrustes `0.7373` | [`reports/stage15_predictive_geometry.json`](reports/stage15_predictive_geometry.json) |
| **Stage 14.4** Autonomous Organ Compiler | ✅ PASS | End-to-end цикл для 2 функцій (`SHA-256=True`, causal `11.7×`): `mem10_abstain` (`91.67%` MorbLM), `reasoning_vs_facts` (`99.17%` MorbLM) | [`reports/stage14_4_organ_compiler.json`](reports/stage14_4_organ_compiler.json) |
| **Stage 15b** Contrastive View Adapter | ✅ PASS | 1-шаровий JEPA-inspired contrastive adapter (`24.6K`p, `0%` base, синтетичні шаблони) вилікував колапс: `GuppyLM +1.3209`, `MorbLM +1.5727` | [`reports/stage15b_contrastive_view_adapter.json`](reports/stage15b_contrastive_view_adapter.json), [`reports/stage14_15_synthesis.md`](reports/stage14_15_synthesis.md) |

## Stage 16–18 — Modular Runtime, Adversarial Generalization & Shared Latent Spaces
| Етап | Статус | Ключовий результат (CPU-only) | Артефакти |
|---|---|---|---|
| **Stage 16.1** Runtime Integrity | ✅ PASS | Реальний generative fallback, суворий роутер, портативні шляхи, `SHA-256` manifest (`+694.4 KB`, `+2.02%`) | [`morblm_unified_cli.py`](morblm_unified_cli.py) |
| **Stage 16.2** Paired Benchmark | ✅ PASS | Однакові запити (`N=20`): арифметика `0.093 ms` (**588.6×**, `100%` vs `0%`), `MEM-10` `0.750 ms` (**130.2×**, `100%` vs `0%`) | [`reports/morblm_v1_performance_benchmark.json`](reports/morblm_v1_performance_benchmark.json) |
| **Stage 16.3** Multifunction Transfer | ✅ PASS | 3 функції (`Guppy→Morb→Qwen`): `abstain` (95.0% / 84.2%), `reasoning` (98.9% / 98.9%), `negation` (100.0% / 96.7%) | [`reports/stage16_3_multifunction_transfer.json`](reports/stage16_3_multifunction_transfer.json) |
| **Stage 16.4** Compositional Reasoning | ✅ PASS | Ланцюжок 3 органів: **`94.44%`** vs `33.33%` `iWSP-only` | [`reports/stage16_4_compositional_reasoning.json`](reports/stage16_4_compositional_reasoning.json) |
| **Stage 16.5** Adversarial Semantics | ❌ FAIL (Overfit) | Out-of-template стрес-тест (`45.83%`): адаптер Stage 15b перенавчився на шаблон `"НЕ"` (`subject_swap / number_change / causal = 0%`) | [`reports/stage16_5_adversarial_semantics.json`](reports/stage16_5_adversarial_semantics.json) |
| **Stage 16.6** Organ-to-Organ Protocol | ✅ PASS | 32-байтне латентне повідомлення (1 прохід `L5`): **`95.56%`**, `9.099 ms` (**1.55×** vs 2-pass) | [`reports/stage16_6_organ_communication.json`](reports/stage16_6_organ_communication.json) |
| **Stage 16.5b** Adversarial Fix | ⚠️ PARTIAL | Pair-adapter (`23153`p, zero-leakage, `0%` base): `45.83%` → **`79.17%`** (`+33.34 п.п.`) | [`reports/stage16_5b_adversarial_fix.json`](reports/stage16_5b_adversarial_fix.json), [`reports/stage16_final_synthesis.md`](reports/stage16_final_synthesis.md) |
| **Stage 17.2** Benchmark v2 | ✅ PASS | `1056` запитів (3 seeds): `arith OOD p99=0.0234 ms` (`100%`), `MEM-10 p99=0.3727 ms` (`100.0%`), RAM `324.5 MB`, cold `121.8 ms` | [`reports/stage17_2_benchmark_v2.json`](reports/stage17_2_benchmark_v2.json) |
| **Stage 17.5** Open-Ended Audit | ✅ PASS | `20` діалогових запитів: `false_iwsp_routing = 0.0`, fallback determinism `100%` (`0%` регресії) | [`reports/stage17_5_open_ended_audit.json`](reports/stage17_5_open_ended_audit.json) |
| **Stage 17.6** Protocol Ablation | ⚠️ +12.22 п.п. | `16B=82.78%` → **`32B=94.44%`** → `64B=95.00%` → `128B=95.00%` vs `Random 32B=82.22%` | [`reports/stage17_6_protocol_ablation.json`](reports/stage17_6_protocol_ablation.json) |
| **Stage 17.3** Semantic Generalization | ✅ PASS | Гібрид `IWS-01 + AdversarialPairAdapter`: **`87.50%`** (`+8.33 п.п.` vs Stage 16.5b) | [`reports/stage17_3_semantic_generalization.json`](reports/stage17_3_semantic_generalization.json) |
| **Stage 17.4** Error Propagation | ✅ PASS | Ін'єкція 3 типів збоїв (`N=100`): `error_propagation_rate = 0.0`, `valid_chain = 100%` | [`reports/stage17_4_compositional_error_propagation.json`](reports/stage17_4_compositional_error_propagation.json), [`reports/stage17_final_synthesis.md`](reports/stage17_final_synthesis.md) |
| **Stage 17.9** Open-Ended Regression | ✅ PASS | `300` запитів (240 UA/EN/Mixed + 60 structured): `FP=0.0`, `FN=0.0`, `paired raw vs runtime = 100%` | [`reports/stage17_9_open_ended_regression.json`](reports/stage17_9_open_ended_regression.json) |
| **Stage 18.1** Shared 32B Latent Space | ⚠️ PARTIAL | Заморожений 32B encoder (`abstain`+`reasoning`) → zero-shot новий орган `negation_detect`: `Guppy=75.0%`, **`MorbLM zero-shot=50.0%`** vs `Random=42.5%` | [`reports/stage18_1_shared_latent_space.json`](reports/stage18_1_shared_latent_space.json) |
| **Stage 18.2** Recon & Procrustes Space | ⚠️ PARTIAL | `64d/128d` AE + `Procrustes` на 72 прикладах: `Guppy=100%`, `MorbLM zero-shot=50%` (рангове обмеження 72×384) | [`reports/stage18_2_reconstruction_shared_space.json`](reports/stage18_2_reconstruction_shared_space.json) |
| **Stage 18.3** Whisper ASR Robustness | ✅ PASS | `16` ASR-сценаріїв: **`100.0%`** (`numeric=100%`, `semantic=100%`, `no_hijack=100%`) | [`reports/stage18_3_asr_whisper_robustness.json`](reports/stage18_3_asr_whisper_robustness.json) |
| **Stage 18.2b** Qwen+Morb PCA-32 Procrustes | ⚠️ PARTIAL | `180` стверджувальних якорів → `negation_detect`: `Guppy=100%`, `MorbLM=50%`, `Qwen2.5-0.5B=50%` (доведено Support Coverage Requirement) | [`reports/stage18_2b_qwen_procrustes.json`](reports/stage18_2b_qwen_procrustes.json) |

## Стандарт Training Passport (v2)
Кожен запуск зберігає: `donor_sha256`, `target_sha256`, `organ_sha256`, `trainable_params`, `control_trainable_params`, `base_output_hash`, `organ_output_hash`, `per_class_accuracy`, `confidence_interval_95`, `blind_seen_during_socket_training: false`, `TPR`, `TPR_loss`.
