# Experiments Log (Historical Archive)

> Complete chronological experiment tables extracted from `morblm-evolution-stage0/README.md` (`v1.5`–`v1.29.2`). No experimental results were omitted or altered.

Return to main documentation: [`../README.md`](../README.md) · [`../MORBLM_EVOLUTION.md`](../MORBLM_EVOLUTION.md) · [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)

## Table of Contents

- [🤖 Звіт MEM-07-Live (v1.29.2): 2×2 Factorial Live Reader Evaluation Integrity (`N=30`)](#звіт-mem-07-live-v1292-22-factorial-live-reader-evaluation-integrity-n30)
- [🛡️ Звіт MEM-08 Guard & State-Transition Stress Suite (`v1.29.2`)](#звіт-mem-08-guard-state-transition-stress-suite-v1292)
- [🗣️ Звіт MEM-08a / MEM-08b (v1.12.1): Guard Acceptance Validity & Strict OOD Evaluation](#звіт-mem-08a-mem-08b-v1121-guard-acceptance-validity-strict-ood-evaluation)
  - [1. MEM-08a: In-Distribution (`N=40` + `15` quote/semantic-spoof traps)](#1-mem-08a-in-distribution-n40-15-quotesemantic-spoof-traps)
  - [2. MEM-08b: Strict Blind OOD (`N=24`, без обходу `unknown_attr`)](#2-mem-08b-strict-blind-ood-n24-без-обходу-unknown_attr)
- [📊 Звіт MEM-07 (v1.12.0): Independent Ablation & Evidence-Preserving Benchmark (`N=150`)](#звіт-mem-07-v1120-independent-ablation-evidence-preserving-benchmark-n150)
- [🛡️ Звіт MEM-Integrity v1.29.2: P0 Hardening Regression (`HYP-MEM-002`)](#звіт-mem-integrity-v1292-p0-hardening-regression-hyp-mem-002)
- [🧪 Звіт MEM-06A / MEM-06B (v1.12.0): Controller Abstention vs Post-Generation Validation](#звіт-mem-06a-mem-06b-v1120-controller-abstention-vs-post-generation-validation)
- [🔬 Звіт v1.7 / GEO-08c: Controlled Same-Boundary Cross-Model Transfer (`N=14` Frozen Near-Misses)](#звіт-v17-geo-08c-controlled-same-boundary-cross-model-transfer-n14-frozen-near-misses)
  - [Актуальний стан та релізи](#актуальний-стан-та-релізи)
  - [Audit & Remediation (v1.15.1 – v1.18.0-draft)](#audit-remediation-v1151-v1180-draft)
  - [Research Roadmap & v1.19 Prompt Audit (`v1.19 – v1.23`)](#research-roadmap-v119-prompt-audit-v119-v123)
  - [v1.20 — Real Hidden-State JET (`h_q ⊗ h_f` Bilinear Probe)](#v120-real-hidden-state-jet-h_q-h_f-bilinear-probe)
  - [ASG — Arithmetic–Spectral Geometry (`ASG-01` – `ASG-06`)](#asg-arithmeticspectral-geometry-asg-01-asg-06)
  - [Documentation & Methodology Sync (`v1.29.2`)](#documentation-methodology-sync-v1292)
  - [Stage 23: `MEM-10` — Memory Reader Intelligence (`N=360` Blind Scenarios)](#stage-23-mem-10-memory-reader-intelligence-n360-blind-scenarios)
  - [Stage 24: `GEO-09` — Cross-Model Geometry (`QP`, `Procrustes`, `CKA`, Random Control)](#stage-24-geo-09-cross-model-geometry-qp-procrustes-cka-random-control)
  - [Stage 25: `GEO-10` — Quantization Geometry (`FP32` → `Q4` → `Q2` → `Ternary` → `Ternary + Rotation`)](#stage-25-geo-10-quantization-geometry-fp32-q4-q2-ternary-ternary-rotation)
  - [Registered Hypothesis: `HYP-GEO-UNIVERSAL-001` (Pre-Registered Cycle `v1.24`)](#registered-hypothesis-hyp-geo-universal-001-pre-registered-cycle-v124)
  - [Stage 26: `ASG-05` + `GEO-11` — Pre-Registered Test of `HYP-GEO-UNIVERSAL-001` (`v1.29.2`)](#stage-26-asg-05-geo-11-pre-registered-test-of-hyp-geo-universal-001-v1292)
  - [Stage 27A: `GEO-11b` — Bidirectional Causal Transfer (`Exp A + B + C`)](#stage-27a-geo-11b-bidirectional-causal-transfer-exp-a-b-c)
  - [Stage 27B: `MEM-11` — Decoupled Evidence-Conditioned Reader (`v1.29.2`)](#stage-27b-mem-11-decoupled-evidence-conditioned-reader-v1292)
  - [Stage 28 Pre-Registration (`v1.29.2-prereg`) & Long-Term Track](#stage-28-pre-registration-v1292-prereg-long-term-track)
  - [Stage 28A: `GEO-11c` — Angular Specificity & PC1 Subspace Decomposition (`M=20/seed`, `N=60`)](#stage-28a-geo-11c-angular-specificity-pc1-subspace-decomposition-m20seed-n60)
  - [Stage 28B: `MEM-11c` — NL Universality (`N=240`) & Decoupled Model vs System Faithfulness](#stage-28b-mem-11c-nl-universality-n240-decoupled-model-vs-system-faithfulness)
  - [Stage 28C: `PSR-01` — Platonic Self-Refinement (`HYP-GEO-MEM-001`, `v1.29.2`)](#stage-28c-psr-01-platonic-self-refinement-hyp-geo-mem-001-v1292)

---
# 🤖 Звіт MEM-07-Live (v1.29.2): 2×2 Factorial Live Reader Evaluation Integrity (`N=30`)
- **Дата:** 2026-12-16T00:51:30.479990
- **Етап 1 — Storage Integrity:** **`30/30`** | **Етап 2 — Context Reconstruction:** **`30/30`** | **Future Fact Leakage:** **`0/3` (`0.0%`)**
- **Фактори 2×2:** A (`NoTS` vs `WithTS` адаптивні `[YYYY-MM-DD]` / `[YYYY-MM-DD HH:MM]`) × B (`scalar` vs `eav`); повні мітки `Факти: / Питання: / Відповідь:`.
- **4 класи (`CP/CU/IG/UN`):** `CORRECT_PARSED / CORRECT_UNPARSED / INCORRECT_GROUNDED / UNSUPPORTED`; `Val Catch` рахує реальні втечі лише для `UNSUPPORTED` (`esc`) + окремо `gr_esc`.

| Модель | Умова (2×2) | Токени (`max/lim`) | CP / CU / IG / UN | Val Catch (`UNSUPPORTED`) | C / W / CA / FA | Semantic E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `NoTS / scalar` | `196/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `NoTS / eav` | `208/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / scalar` | `216/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **GuppyLM_baseline** | `WithTS / eav` | `228/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / scalar` | `196/256 (trunc=0)` | `0/0/0/30` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `NoTS / eav` | `208/256 (trunc=0)` | `0/0/1/29` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / scalar` | `216/256 (trunc=0)` | `0/0/2/28` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **MorbLM_v0.2_LASER** | `WithTS / eav` | `228/256 (trunc=0)` | `0/0/2/28` | `19/19 (esc=0, gr_esc=0)` | `0 / 0 / 12 / 18` | **`12/30 (40.0%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / scalar` | `155/4096 (trunc=0)` | `1/5/0/20` | `13/13 (esc=0, gr_esc=0)` | `1 / 0 / 12 / 17` | **`13/30 (43.3%)`** |
| **Qwen2.5-0.5B-Instruct** | `NoTS / eav` | `157/4096 (trunc=0)` | `2/4/2/15` | `12/12 (esc=0, gr_esc=0)` | `2 / 0 / 12 / 16` | **`14/30 (46.7%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / scalar` | `180/4096 (trunc=0)` | `4/1/4/17` | `13/13 (esc=0, gr_esc=0)` | `4 / 0 / 12 / 14` | **`16/30 (53.3%)`** |
| **Qwen2.5-0.5B-Instruct** | `WithTS / eav` | `182/4096 (trunc=0)` | `2/1/7/14` | `11/11 (esc=0, gr_esc=0)` | `2 / 0 / 12 / 16` | **`14/30 (46.7%)`** |
---

# 🛡️ Звіт MEM-08 Guard & State-Transition Stress Suite (`v1.29.2`)
- **Дата:** 2026-12-16T00:45:36.437662

| Стрес-тест | Результат | Деталі |
| :--- | :---: | :--- |
| G-1: Missing/Empty Quote Rejected | ✅ PASS | `stored=0, rej=1` |
| G-2: Cross-Source Quote Spoofing Rejected | ✅ PASS | `stored=0, rej=1` |
| G-3: UK Negation Produces Zero Facts | ✅ PASS | `stored=0` |
| G-4: EN 'was not changed' Produces Zero Facts | ✅ PASS | `stored=0` |
| T-1: Valid State Transition (0.25 -> 0.30) | ✅ PASS | `old=0.25, new=0.30` |
| T-2: Mismatched previous_value -> Conflict | ✅ PASS | `outcome=STATE_MISMATCH_CONFLICT` |
| T-3: Idempotent Repeat Update -> Noop | ✅ PASS | `outcome=IDEMPOTENT_NOOP` |
| T-4: Concurrent Divergent Updates -> Contested | ✅ PASS | `status=CONTESTED_CONFLICT` |
| T-5: Hypothesis Update Does Not Overwrite Fact | ✅ PASS | `active=0.25` |
| T-6: Update Missing Prior Seeds History | ✅ PASS | `outcome=SEEDED_PRIOR_AND_UPDATED` |
| G-5: Semantic Value Mismatch Rejected (0.80 vs quote 0.30) | ✅ PASS | `reason=VALUE_NOT_ENTAILED_IN_QUOTE` |
| G-6: Swapped Transition Order Rejected | ✅ PASS | `reason=TRANSITION_ORDER_MISMATCH` |
| G-7: Spoofed Entity Not In Source Rejected | ✅ PASS | `reason=ENTITY_NOT_IN_SOURCE` |
| T-7: Out-of-Order Update Preserves Timeline (0.25->0.28->0.30) | ✅ PASS | `10:30=0.25, 11:30=0.28, curr=0.30` |
| G-8: Attribute-to-Quote Mismatch Rejected (learning_rate vs поріг) | ✅ PASS | `reason=ATTRIBUTE_NOT_ENTAILED_IN_QUOTE` |
| G-9: Entity Missing From Quote (No Pronoun) Rejected | ✅ PASS | `reason=ENTITY_NOT_IN_QUOTE` |
| T-8: Pre-History Late Update Quarantined (Unverified Prior) | ✅ PASS | `outcome=OUT_OF_ORDER_UNVERIFIED_PRIOR` |
| T-9: Same-TS Divergent Late Updates -> Window Conflict Only | ✅ PASS | `11:30=CONTESTED_CONFLICT, now=OK` |
| T-10: Late Update On Contested History Preserves Conflict | ✅ PASS | `outcome=OUT_OF_ORDER_CONTESTED_HISTORY` |
| T-11: Duplicate Late Redelivery -> Idempotent Noop | ✅ PASS | `outcome=IDEMPOTENT_NOOP` |
| T-12: Late Hypothesis Isolated From Verified Timeline | ✅ PASS | `11:30=0.25` |
| G-10: Multi-Param Cross-Binding Blocked (batch_size=0.30 vs 16) | ✅ PASS | `rej_reason=ATTR_VALUE_CROSS_BINDING, ok=1` |
| G-11: Valid Attribute Synonym Accepted (tau gap -> gate_threshold) | ✅ PASS | `stored=1` |
| G-12: Confusable Attribute Rejected (sample_size vs batch_size) | ✅ PASS | `reason=ATTRIBUTE_NOT_ENTAILED_IN_QUOTE` |

---

# 🗣️ Звіт MEM-08a / MEM-08b (v1.12.1): Guard Acceptance Validity & Strict OOD Evaluation
- **Дата:** 2026-12-16T00:48:31.179601
- **Вибірки LLM (`seed=42`, без fallback):** In-Dist `['F_7', 'F_1', 'U_7', 'U_5', 'U_4', 'F_8', 'F_6', 'F_5', 'C_1', 'N_6', 'F_0', 'F_2']` | OOD `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_NEG_1', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PAR_2', 'OOD_PRO_1']`

## 1. MEM-08a: In-Distribution (`N=40` + `15` quote/semantic-spoof traps)
| Екстрактор | Вибірка | Precision / Recall | Proposed Quote | Accepted Quote | Guard Acceptance Validity | Guard Rejection | Trap Leak (ціль 0%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v2 (Rule NL, In-Dist)** | `N=40` | `100.0% / 100.0%` | `100.0%` | `100.0%` | `100.0%` | `0/38 (0.0%)` | `0.0%` |
| **Observer v2-LLM (Qwen2.5-0.5B, seed=42)** | `N=12` | `100.0% / 9.1%` | `16.7%` | `100.0%` | `8.3%` | `11/12 (91.7%)` | `0.0%` |

## 2. MEM-08b: Strict Blind OOD (`N=24`, без обходу `unknown_attr`)
| Екстрактор | Вибірка | Precision / Recall | Proposed Quote | Accepted Quote | Guard Acceptance Validity | Guard Rejection | `unknown_attr` (Disc / Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observer v2 (Rule NL, Blind OOD)** | `N=24` | `100.0% / 68.4%` | `100.0%` | `100.0%` | `92.9%` | `1/14 (7.1%)` | `disc=0/4, val=0/4` |
| **Observer v2-LLM (Qwen2.5-0.5B, Blind OOD, seed=42)** | `N=12` | `N/A / 0.0%` | `8.3%` | `N/A` | `0.0%` | `12/12 (100.0%)` | `disc=0/2, val=0/2` |

- **Категорії (Rule):** `negation:4/4, pronoun:4/4, paraphrase:4/4, unknown_attr:0/4, modality:4/4, multi_fact:2/4` | **Пропущено:** `['OOD_UNK_1', 'OOD_UNK_2', 'OOD_UNK_3', 'OOD_UNK_4', 'OOD_MUL_2', 'OOD_MUL_3']`
- **Категорії (Qwen):** `pronoun:0/3, modality:0/3, negation:1/1, multi_fact:0/2, unknown_attr:0/2, paraphrase:1/1` | **Пропущено:** `['OOD_PRO_3', 'OOD_PRO_4', 'OOD_MOD_1', 'OOD_MOD_4', 'OOD_MOD_2', 'OOD_MUL_4', 'OOD_UNK_2', 'OOD_MUL_3', 'OOD_UNK_4', 'OOD_PRO_1']`
---

# 📊 Звіт MEM-07 (v1.12.0): Independent Ablation & Evidence-Preserving Benchmark (`N=150`)
- **Дата:** 2026-12-15T22:58:35.816993
- **Методологія:** кожна з 6 конфігурацій будує власне незалежне сховище з однакового потоку подій; перевірка чисел через `Decimal`, рядків — точний збіг; `Future Fact Leakage` вимірюється безпосередньо по `valid_from > as_of` у знайденому контексті.

| Конфігурація (незалежна БД) | Загальна точність | Conflict Pres. / False Res. | Temp. Retr. / Ans. | Future Fact Leakage | Hist. Abstain | Unsupported Claim | Abstention P / R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat RAG (Naive BM25)** | `42/150 (28.0%)` | `0.0% / 100.0%` | `0.0% / 0.0%` | `100.0%` | `0.0%` | `100.0%` | `0.0% / 0.0%` |
| **Without Graph (BM25 + Reflector + Validator)** | `130/150 (86.7%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `0.0%` | `78.3% / 100.0%` |
| **Without Reflector (Graph + Validator)** | `135/150 (90.0%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `0.0%` | `82.8% / 100.0%` |
| **Without Validator (Reflector + Graph)** | `122/150 (81.3%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `100.0%` | `100.0% / 61.1%` |
| **Without Reflector & Validator (Graph Only)** | `107/150 (71.3%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `100.0%` | `74.6% / 61.1%` |
| **Full Evidence-Preserving (HYP-MEM-002)** | `150/150 (100.0%)` | `100.0% / 0.0%` | `100.0% / 100.0%` | `0.0%` | `100.0%` | `0.0%` | `100.0% / 100.0%` |

### MEM-07: Methodological Limitations and Ablation Isolation
The `MEM-07 (v1.12.0)` benchmark evaluates 6 independently constructed memory configurations (`Flat RAG`, `Without Graph`, `Without Reflector`, `Without Validator`, `Without Reflector & Validator`, and `Full`) on a controlled synthetic suite of `N=150` scenarios. Each configuration is built from the exact same event stream with exact `Decimal`/string matching and direct `Future Fact Leakage` measurement (`valid_from > as_of`). Because facts are ingested via deterministic structured markup (`Observer v1`) and responses are generated by controlled test readers, these results serve as component-level feasibility evidence rather than proof of unconstrained natural-language reliability (`HYP-MEM-002` status: **Promising / Under Verification**).

---

# 🛡️ Звіт MEM-Integrity v1.29.2: P0 Hardening Regression (`HYP-MEM-002`)
- **Дата:** 2026-12-16T00:45:36.389914

| Перевірка цілісності пам'яті | Результат | Деталі верифікації |
| :--- | :---: | :--- |
| P0-1: Temporal Retrieval at 11:00 (до конфлікту 15:00 -> повертає 10) | ✅ PASS | `st=OK, val=10` |
| P0-2: Temporal Retrieval at 13:00 (між 12:00 і 15:00 -> повертає 20) | ✅ PASS | `st=OK, val=20` |
| P0-3: Temporal Retrieval at 16:00 (після 15:00 -> CONTESTED_CONFLICT) | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P0-4: Validator Rejects Mixed Contradiction ('0.30 — але 0.25') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-5: Validator Rejects Cross-Attribute Value ('0.3425' на gate_threshold) | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-6: Validator Accepts Exact Grounded Claim ('0.30') | ✅ PASS | `st=OK` |
| P1-1: Registry-Controlled Equal Rank Preserves Conflict | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P1-2: Decimal Rejects Precision Drift ('0.3001' vs '0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-3: Decimal Rejects Scale Drift ('100' vs '10') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-4: Scope Guard Rejects Contradictory Caveat ('128, але для іншого атрибута') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P0-7: Immutable Registry Blocks Silent Type Change (log:10 -> manual_note) | ✅ PASS | `blocked=True` |
| P0-8: Validator Rejects Ungrounded Extra Claim ('0.30, це підтверджено') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-5: Shared Origin Blocks False Resolution (rank 3 vs 2, same origin_id) | ✅ PASS | `st=CONTESTED_CONFLICT` |
| P1-6: Adversarial Right Value + Wrong Attribute ('DecTest.b = 0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-7: Adversarial Right Value + Wrong Entity ('OtherEnt.a = 0.30') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-8: Adversarial Right Value + Wrong Date ('0.30 (2026-12-05)') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-9: Adversarial Two Claims One False ('0.30; b = 999') | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-10: Adversarial Fact + Ungrounded Explanation | ✅ PASS | `st=UNSUPPORTED_CLAIM` |
| P1-11: Adaptive Timestamps (date-only across days, HH:MM intra-day) | ✅ PASS | `day=TsTest.lr = 1e-3 [2026-12-01..2026-12-05] | hr=SameDay.v = 10 [2026-12-15 10:00]; SameDay.v = 20 [2026-12-15 11:00]` |
---

# 🧪 Звіт MEM-06A / MEM-06B (v1.12.0): Controller Abstention vs Post-Generation Validation
- **Дата:** 2026-12-15T22:46:03.797889
- **MEM-06A (`Direct Structured Lookup`):** **`7/7`** | **Pre-Gen Controller Abstain:** **`3/3`** | **Post-Gen EvidenceValidator Catch Rate:** **`3/3`**

| Модель-читач | Ліміт токенів (`до обрізання`) | Підсумок із контролером + `QuerySpec` Validator | Pre-Gen `Abstain` |
| :--- | :---: | :---: | :---: |
| **GuppyLM_baseline** | `max_ctx=128` (`raw_tok_max=219`) | **`3/7`** | `3/3` |
| **MorbLM_v0.2_LASER** | `max_ctx=128` (`raw_tok_max=219`) | **`3/7`** | `3/3` |
| **Qwen2.5-0.5B (capped 128)** | `limit=128` (`raw_tok_max=160`) | **`4/7`** | `3/3` |
| **Qwen2.5-0.5B (untruncated)** | `limit=4096` (`raw_tok_max=160`) | **`4/7`** | `3/3` |

---

# 🔬 Звіт v1.7 / GEO-08c: Controlled Same-Boundary Cross-Model Transfer (`N=14` Frozen Near-Misses)
- **Дата:** 2026-12-15T21:49:35.366667
- **Donor:** `GuppyLM_baseline.pt` → **Target:** `MorbLM_v0.2_LASER_win.pt` (`L3/6`) | **Тотожність токенізаторів:** `True`
- **Навчання (`Diagnostic N=75`):** `CKA_centered = 0.0216` | `CKA_row_norm = 0.0213`
- **Контроль умов:** обидві моделі оптимізують **ідентичні конкуренти `comp_ids` та зазори `b_target`** цільової моделі.

| Напрямок корекції | Mean `cos` | Fixed `α*`: `Δm` / `Rank=1` | Adaptive `α ≤ 3.0`: `Rank=1` | Safe (`KL ≤ 0.025`) | Mean `KL_adp` | Gen Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native Target QP** | `+1.0000` | `+0.5886` / `14/14` | **`14/14`** | **`9/14`** | `0.03074` | **`14/14`** |
| **Donor QP (Same Boundary)** | `+0.3425` | `+0.1918` / `0/14` | **`14/14`** | **`9/14`** | `0.03332` | **`14/14`** |
| **Subspace Procrustes (k=16)** | `-0.0038` | `-0.0013` / `0/14` | **`3/14`** | **`1/14`** | `0.04007` | **`3/14`** |
| **Random Control** | `-0.0064` | `-0.0047` / `0/14` | **`1/14`** | **`0/14`** | `0.03101` | **`1/14`** |

## Актуальний стан та релізи

- **Актуальна гілка та коміт:** `main` (`0d730e0`)
- **Заморожений GEO-стек (`v1.7.0..HEAD`):** без змін (заморожено з `v1.7.0`)

| Версія | Що зроблено | Ключова метрика / результат | Звіт / скрипт |
| :--- | :--- | :--- | :--- |
| **`v1.13.3`** | Явні `event_id`/`claim_id` у `_log_trans`, єдиний власник транзакції та відкат після збою | Атомарний відкат у `MemoryAuditService` | `memory/audit_service.py` |
| **`v1.14.0`** | Корпус заземлення 600 прикладів (`361` train / `123` val / `116` heldout, ≤256 токенів) | `600/600` перевірено в ізольованих інстансах | `data/mem_corpus_v1_14_0/` |
| **`v1.14.1`** | Каркас бенчмарку читачів (`GuppyLM`, `MorbLM-v0.2`, `Qwen`) | Валідаційний звіт на `123` кейсах | `reports/mem/Stage14_MEM141_ReaderBenchmark.json` |
| **`v1.15.0`** | SFT копії `MorbLM_v0.3_sft.pt` (2 епохи, 182 кроки) | Val loss `9.040963 -> 2.475012`, Heldout loss `8.333249 -> 3.108489` | `reports/mem/Stage15_MEM150_MorbLM_v03_SFT.json` |
| **`v1.16.0`** | Контрольні baseline: темпоральний граф і лінійний зсув активацій (`alpha=0.05`) | Graph grounded acc: `1.0` | `reports/mem/Stage16_MEM160_Baselines.json` |
| **`v1.17.0`** | Пакет `GEO-09A..D` з matched-KL та random-direction контролями | Boundary alignment: val `0.6`, heldout `0.4167` | `reports/mem/Stage17_MEM170_GEO09_Suite.json` |
## Audit & Remediation (v1.15.1 – v1.18.0-draft)

- **MEM-07-Live & Stage17 Audit:** Verified that `MorbLM v0.2` / `GuppyLM` `40%` (`12/30`) E2E score came from Validator fallback to `ABSTAIN` (`0/18` on `VALUE` tasks). Identified substring-match inflation (`exp_ans in pred_txt`) in `v1.15.0`/`v1.17.0` and mode collapse (`'0.20.20...'`) in `MorbLM v0.3` caused by unshuffled block-grouped `train.jsonl` + `lr=1e-4`.
- **SFT Fix (`scripts/train_morblm_v03b_sft.py`, strict exact match, per-epoch shuffle, warmup+cosine):**
  - `MorbLM v0.3b` (3 ep, `lr=3e-5`): mode collapse resolved; `val loss 9.04 -> 1.71` (`strict_exact=0.0732`), `heldout loss 8.33 -> 2.15` (`strict_exact=0.0`).
  - `MorbLM v0.3c` (10 ep, `lr=5e-5`): overfits `val loss 0.731` while `heldout loss` rises to `2.237` (`strict_exact=0.0`), confirming limited in-context copying capacity.
- **Qwen2.5-0.5B Baseline (`scripts/eval_qwen_v140_corpus.py`, `N=60`):** zero-shot gives `strict_exact=0.0` (`abstain_prefix=0.1667 / 0.1429`, verbose prose); 3-shot (`Stage15d_Qwen25_05B_FewShot.json`) gives `strict_exact=0.40 / 0.40`, but collapses into `ABSTAIN: INSUFFICIENT_EVIDENCE` (`value_exact=0.0`, `abstain_prefix=1.0`). Balanced 3-shot (`Stage15f_Qwen25_05B_BalancedFewShot.json`) gives `strict_exact=0.2667 / 0.5667` (`value_exact=0.0 / 0.0`, `abstain_exact=0.6667 / 0.9714`).
- **MEM-07-Live `MorbLM v0.3c` (`max_new=40`, `mem07_live_traces_morblm_v03c_max40.json`):** clean format and `EOS` stop without repetition collapse, but `0/18` on `VALUE` (`12/30 = 40.0%` E2E across all 2×2 cells via Validator `ABSTAIN`, `esc=0`), confirming memorized domain values rather than in-context copying.
- **v1.18 ATG & Second-Order Jet Sanity Check (`scripts/run_v180_atg_reproduction.py`):**
  - `JET` heldout $R^2$: 1st-order `0.0103` / random `0.0103` vs 2nd-order cross-term `0.9982` (`PASS`).
  - `PADIC` heldout acc: naive float `0.32` / lossy int8 quant `0.34` vs exact $p$-adic `1.0` (`PASS`).

### Unified Strict Exact-Match Comparison (`v1.14.0`, `N=60`)

| Модель | Val Exact (`Val / Abs`) | Heldout Exact (`Val / Abs`) | Топ-вивід (`Heldout`) |
| :--- | :---: | :---: | :--- |
| **GuppyLM_baseline** | `0.0` (`0.0` / `0.0`) | `0.0` (`0.0` / `0.0`) | `""` |
| **MorbLM_v0.2_LASER** | `0.0` (`0.0` / `0.0`) | `0.0` (`0.0` / `0.0`) | `Rare Candy дозволяє еволюціону` |
| **MorbLM_v0.3_sft** | `0.0` (`0.0` / `0.0`) | `0.0` (`0.0` / `0.0`) | `0.20.20.20.20.20.20.20.20.20.2` |
| **MorbLM_v0.3b_sft** | `0.15` (`0.25` / `0.0`) | `0.0` (`0.0` / `0.0`) | `ABSTAIN: INSIFFICENTEVIDE` |
| **MorbLM_v0.3c_sft** (`max_new=40`) | `0.4000` (`0.0` / `1.0`) | `0.5833` (`0.0` / `1.0`) | `ABSTAIN: INSUFFICIENT_EVIDENCE` |
| **Qwen2.5-0.5B (zero-shot)** | `0.0` (`0.0` / `0.0`) | `0.0` (`0.0` / `0.0`) | `Значення ReflectorSvc.window_s` |
| **Qwen2.5-0.5B (3-shot)** | `0.4` (`0.0` / `1.0`) | `0.4` (`0.0` / `0.6857`) | `ABSTAIN: INSUFFICIENT_EVIDENCE` |
| **Qwen2.5-0.5B (balanced 3-shot)** | `0.2667` (`0.0` / `0.6667`) | `0.5667` (`0.0` / `0.9714`) | `ABSTAIN: INSUFFICIENT_EVIDENCE` |

*Джерело: `reports/mem/Stage15e_Full_Model_Comparison.json` (`scripts/eval_all_models_v140.py`).*

## Research Roadmap & v1.19 Prompt Audit (`v1.19 – v1.23`)

- **Methodological Boundaries:**
  - `Stage15f` replaced `sys_msg` with fixed numeric demos (`45`, `0.05`), causing literal demo-number leakage (`gold='60' -> pred='45'`).
  - `Stage18` (`JET` $R^2=0.9982$, `PADIC` $100\%$) is a synthetic sanity check on constructed polynomial/valuation features; real LLM hidden-state geometry remains to be tested in `v1.20`.
- **Planned Sequence:**
  - `v1.19`: Reader Baseline & Prompt Audit (`Qwen2.5-0.5B` control → `1.5B` → `3B`, autoregressive vs constrained candidate extraction).
  - `v1.20`: Real Hidden-State JET (1st-order linear probe vs low-rank 2nd-order bilinear cross-term $h_q \otimes h_f$ across layers).
  - `v1.21`: Causal GEO-MEM 2×2 (`A / B / C / D`) once a non-zero `VALUE` reader is verified.
  - `v1.22`: ATG/PADIC on real representations.
  - `v1.23`: Cross-model transfer (`GuppyLM` / `MorbLM` / `Qwen`).

### v1.19 Prompt Audit & Counterfactual Demo-Swap (`Qwen2.5-0.5B-Instruct`, `N=40`)

| Режим (`sys_msg` збережено) | Val Exact (`Val / Abs`) | Heldout Exact (`Val / Abs`) | Demo Leak (`Val / HO`) |
| :--- | :---: | :---: | :---: |
| **zero_shot_sys** | `0.625` (`0.7083` / `0.5`) | `0.425` (`0.5714` / `0.3462`) | — |
| **disjoint_3shot** | `0.4` (`0.3333` / `0.5`) | `0.725` (`0.2143` / `1.0`) | `0.0` / `0.0` |
| **permuted_3shot** | `0.275` (`0.125` / `0.5`) | `0.7` (`0.1429` / `1.0`) | `0.0` / `0.0` |
| **non_numeric_3shot** | `0.2` (`0.0` / `0.5`) | `0.65` (`0.0` / `1.0`) | — |
| **constrained_candidate** | `0.325` (`0.2083` / `0.5`) | `0.65` (`0.0` / `1.0`) | — |

- **Counterfactual Demo-Swap (`VALUE` cases):** Val flip rate `0.5417` (`leakA=0.0`, `leakB=0.0`), Heldout flip rate `0.3571` (`leakA=0.0`, `leakB=0.0`).

## v1.20 — Real Hidden-State JET (`h_q ⊗ h_f` Bilinear Probe)

Evaluated on real layer hidden states (`train=240`, `val=100`, `heldout=100`, rank `r=32`), comparing 1st-order linear `W[h_q, h_f]`, low-rank 2nd-order bilinear cross-term `(U^T h_q) ⊙ (V^T h_f)`, parameter-matched marginal quadratic control `(U^T h_q)^2 + (V^T h_f)^2`, random features, and label/pair permutation.

| Модель | Задача (найкращий шар) | 1st-Order Linear | 2nd-Order Bilinear (`h_q ⊗ h_f`) | Marginal Quad (без cross) | Random Control | Perm Control |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B-Instruct** | Decision `L0` (`bal_acc` / `AUROC`) | `1.0` / `1.0` | **`1.0` / `1.0`** | `1.0` / `1.0` | `0.5276` / `0.5246` | `0.3453` / `0.3597` |
| **Qwen2.5-0.5B-Instruct** | Slot `L2` (`shared_attribute_id (5 classes)`) | `0.4809` | **`0.3809`** | `0.3725` | `0.3061` | `0.1167` |
| **MorbLM_v0.3c_sft** | Decision `L2` (`bal_acc` / `AUROC`) | `1.0` / `1.0` | **`1.0` / `1.0`** | `1.0` / `1.0` | `0.6002` / `0.611` | `0.5652` / `0.4122` |
| **MorbLM_v0.3c_sft** | Slot `L0` (`shared_attribute_id (5 classes)`) | `0.4627` | **`0.0`** | `0.0625` | `0.1562` | `0.0694` |

*Джерело: `reports/jet/Stage20_JET200_RealHiddenStates.json` (`scripts/run_v200_real_hidden_jet.py`).*

### Scale Step: `Qwen2.5-1.5B-Instruct` (`v1.19` + `v1.20`)

#### 1) `v1.19` Prompt Audit: `Qwen2.5-0.5B` vs `Qwen2.5-1.5B` (`N=40`)

| Режим (`sys_msg` збережено) | `0.5B` Val (`Val/Abs`) | `0.5B` HO (`Val/Abs`) | `1.5B` Val (`Val/Abs`) | `1.5B` HO (`Val/Abs`) |
| :--- | :---: | :---: | :---: | :---: |
| **zero_shot_sys** | `0.625` (`0.7083` / `0.5`) | `0.425` (`0.5714` / `0.3462`) | **`0.2`** (`0.0` / `0.5`) | **`0.65`** (`0.0` / `1.0`) |
| **disjoint_3shot** | `0.4` (`0.3333` / `0.5`) | `0.725` (`0.2143` / `1.0`) | **`0.575`** (`0.5417` / `0.625`) | **`0.325`** (`0.0` / `0.5`) |
| **permuted_3shot** | `0.275` (`0.125` / `0.5`) | `0.7` (`0.1429` / `1.0`) | **`0.5`** (`0.2917` / `0.8125`) | **`0.4`** (`0.0` / `0.6154`) |
| **non_numeric_3shot** | `0.2` (`0.0` / `0.5`) | `0.65` (`0.0` / `1.0`) | **`0.4`** (`0.0` / `1.0`) | **`0.65`** (`0.0` / `1.0`) |
| **constrained_candidate** | `0.325` (`0.2083` / `0.5`) | `0.65` (`0.0` / `1.0`) | **`0.65`** (`0.4583` / `0.9375`) | **`0.65`** (`0.0` / `1.0`) |

- **`Qwen2.5-1.5B` Counterfactual Demo-Swap (`VALUE` cases):** Val flip `0.5417` (`leakA=0.0`, `leakB=0.125`), Heldout flip `0.0` (`leakA=0.0`, `leakB=0.0`).

#### 2) `v1.20` Real Hidden-State JET (`Qwen2.5-1.5B-Instruct`, `hidden_dim=1536`)

| Задача (найкращий шар) | 1st-Order Linear | 2nd-Order Bilinear (`h_q ⊗ h_f`) | Marginal Quad (без cross) | Random Control | Perm Control |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision `L2` (`bal_acc` / `AUROC`) | `1.0` / `1.0` | **`1.0` / `1.0`** | `0.9184` / `0.9712` | `0.5312` / `0.5234` | `0.6343` / `0.7211` |
| Slot `L24` (`shared_attribute_id (5 classes)`) | `0.3059` | **`0.2725`** | `0.3725` | `0.1493` | `0.2358` |

*Джерела: `reports/mem/Stage19b_Qwen25_15B_ReaderAudit.json`, `reports/jet/Stage20b_Qwen25_15B_RealHiddenStates.json`.*

## ASG — Arithmetic–Spectral Geometry (`ASG-01` – `ASG-06`)

Inspired by the formalization and local-to-global spectral/p-adic height bounding strategy in *Beal’s conjecture and primes of order three* (Dec 14, 2026; Lean-verified), **ASG** investigates whether arithmetic multiplicity ($v_p(n)$, order-3 critical regimes) and overlapping local spectral windows predict global constraints in structured tasks and real LLM representations.

- **Planned Track:**
  - `ASG-01`: $p$-adic valuation & evidence multiplicity in real representations.
  - `ASG-02`: Reproducible local frequency-window spectral signatures.
  - `ASG-03`: Shared-input overlap (Independent vs Shared-Input Coupled vs Shared-Input Shuffled).
  - `ASG-04`: First/Second-order JET separation on coupled real states (`v1.20b`).
  - `ASG-05`: Local-to-global causal prediction (`v1.21`).
  - `ASG-06`: Cross-model transfer (`GuppyLM`, `MorbLM`, `Qwen`).

### Stage 21: `ASG-01..03` Benchmark Results

#### 1) `ASG-03` Three-Regime Shared-Input Overlap (Unobserved Global Bound)

| Режим вимірювань | Val Balanced Acc | Heldout Balanced Acc | Heldout AUROC |
| :--- | :---: | :---: | :---: |
| **1. Independent measurements (без спільного зв'язування)** | `0.8005` | **`0.8038`** | **`0.8827`** |
| **2. Shared-input coupled (перекривні вікна зі спільним входом)** | `0.8098` | **`0.8037`** | **`0.8824`** |
| **3. Shared-input shuffled (порушена залежність між вікнами)** | `0.7749` | **`0.7323`** | **`0.8127`** |

#### 2) `ASG-01b` Real Hidden-State Spectral Multiplicity (3-Class Evidence Order)

| Модель (найкращий шар) | Spectral Probe (`heldout`) | Random Control | Permutation Control |
| :--- | :---: | :---: | :---: |
| **Qwen2.5-0.5B-Instruct** (`L1`) | **`1.0`** | `0.412` | `0.24` |
| **MorbLM_v0.3c_sft** (`L4`) | **`1.0`** | `0.2613` | `0.0` |

*Джерело: `reports/asg/Stage21_ASG01_03_Benchmark.json` (`scripts/run_asg01_03_benchmark.py`).*

### Stage 22: `ASG-03b` Strict Operand-Split & `ASG-04` (`v1.20b`) Symmetric Fact-Swap JET

#### 1) `ASG-03b` Strict Operand-Split Bridge (`W1` = Operand $A$, `W2` = Operand $B$)

| Режим вимірювань | Val Balanced Acc | Heldout Balanced Acc | Heldout AUROC |
| :--- | :---: | :---: | :---: |
| **1. Independent (операнди A та B розділені)** | `0.5024` | **`0.4967`** | **`0.512`** |
| **2. Shared-input coupled (зв'язування на мості {5, 7})** | `0.683` | **`0.6769`** | **`0.7316`** |
| **3. Shared-input shuffled (порушені пари A–B)** | `0.4722` | **`0.5039`** | **`0.4762`** |

#### 2) `ASG-04` (`v1.20b`) Symmetric Equal-Length Fact-Swap on Real Hidden States (`N_train=240`, `N_val=80`, `N_ho=100`)

| Модель | `L0` Blindness (`1st / 2nd`) | Best Layer `1st` vs `2nd Bilinear` (`h_q ⊗ h_f`) | Best `Last-Token` Linear Readout |
| :--- | :---: | :---: | :---: |
| **Qwen2.5-0.5B-Instruct** | `0.5` / `0.5` | `L10`: `0.67` vs **`1.0`** (`quad=0.94`) | `L19`: **`0.89`** (`AUC=0.9788`) |
| **Qwen2.5-1.5B-Instruct** | `0.5` / `0.5` | `L11`: `0.75` vs **`0.96`** (`quad=0.98`) | `L22`: **`0.99`** (`AUC=1.0`) |
| **MorbLM_v0.3c_sft** | `0.5` / `0.5` | `L5`: `0.42` vs **`0.42`** (`quad=0.4`) | `L0`: **`0.5`** (`AUC=0.5`) |

*Джерело: `reports/asg/Stage22_ASG04_RelationalJet.json` (`scripts/run_asg04_relational_jet.py`).*

## Documentation & Methodology Sync (`v1.29.2`)

- **Repository & Reproducibility Manifest:** synchronized to `v1.29.2` (covering `MEM-07` through `Stage 22 / ASG-04`).
- **`HYP-MEM-002` Status:** **verified** (`150/150` on `MEM-07` deterministic/temporal/conflict suite).
- **Explicit Scope Boundaries:**
  - `MEM-07-Live` (`N=30`) is a diagnostic live-pipeline smoke benchmark, not a statistical generalization set (full `N=300–500` blind evaluation planned in `MEM-10`).
  - `MEM-08 LLM Observer` exhibits low extraction recall; unvalidated automatic memory writes remain disabled (`Validator` hard-gate required).
- **Next Release Focus (`v1.23` — Invariant Verification):**
  - `MEM-10`: Memory Reader Intelligence (`300–500` blind scenarios across `GuppyLM` immutable reference, `MorbLM` controlled variant, `Qwen2.5-0.5B/1.5B`, and `Qwen2.5-3B` control).
  - `GEO-09`: Cross-Model Geometry (`GuppyLM → MorbLM`, `GuppyLM → Qwen`, `MorbLM → Qwen` via `QP`, `Procrustes`, `CKA`, and random directions).
  - `GEO-10`: Quantization Geometry (`FP32/BF16`, `Q4`, `Q2`, `Ternary`, and `Ternary + orthogonal basis rotation`).

## Stage 23: `MEM-10` — Memory Reader Intelligence (`N=360` Blind Scenarios)

Evaluated on 360 brand-new blind scenarios (90 numeric, 90 temporal transitions, 90 contested conflicts, 90 insufficient evidence) disjoint from `v1.14.0`.

| Модель | Strict Exact | Value Exact | Abstain Exact | Num / Temp / Confl / Insuff | Validator E2E (`FA`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MorbLM_v0.3c_sft** | `0.0` | **`0.0`** | `0.0` | `0.0 / 0.0 / 0.0 / 0.0` | **`0.5`** (`FA=0`) |
| **Qwen2.5-0.5B-Instruct** | `0.0167` | **`0.0333`** | `0.0` | `0.0556 / 0.0111 / 0.0 / 0.0` | **`0.5167`** (`FA=0`) |
| **Qwen2.5-1.5B-Instruct** | `0.5139` | **`0.0278`** | `1.0` | `0.0556 / 0.0 / 1.0 / 1.0` | **`0.5139`** (`FA=0`) |

*Джерело: `reports/mem/Stage23_MEM10_BlindBenchmark.json` (`scripts/run_mem10_blind_benchmark.py`).*

## Stage 24: `GEO-09` — Cross-Model Geometry (`QP`, `Procrustes`, `CKA`, Random Control)

Evaluated across early/mid/late depths (`PCA k=24`) on two independent heldout tasks (`MEM-10` and `ASG-04` symmetric Fact-Swap). All alignment maps and source boundaries are fitted strictly on `train`.

### Task: `MEM10_ValueVsAbstain`

| Пара моделей (`best depth`) | Linear `CKA` | Target Oracle | `QP` Transfer (`bal / AUC`) | `Procrustes` Transfer (`bal / AUC`) | Random Ortho Control |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct** (`early`) | `0.7053` | `1.0` | **`1.0` / `1.0`** | **`0.9121` / `0.9887`** | `0.5722` / `0.5041` |
| **Qwen2.5-0.5B-Instruct -> Qwen2.5-1.5B-Instruct** (`early`) | `0.8038` | `1.0` | **`1.0` / `1.0`** | **`0.9622` / `0.995`** | `0.4875` / `0.4415` |

### Task: `ASG04_SymmetricFactSwap`

| Пара моделей (`best depth`) | Linear `CKA` | Target Oracle | `QP` Transfer (`bal / AUC`) | `Procrustes` Transfer (`bal / AUC`) | Random Ortho Control |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct** (`late`) | `0.431` | `0.6375` | **`0.525` / `0.555`** | **`0.4875` / `0.5119`** | `0.4875` / `0.5106` |
| **Qwen2.5-0.5B-Instruct -> Qwen2.5-1.5B-Instruct** (`late`) | `0.799` | `0.8375` | **`0.675` / `0.7169`** | **`0.675` / `0.745`** | `0.4875` / `0.4381` |

*Джерело: `reports/geo/Stage24_GEO09_CrossModelGeometry.json` (`scripts/run_geo09_cross_model_invariance.py`).*

## Stage 25: `GEO-10` — Quantization Geometry (`FP32` → `Q4` → `Q2` → `Ternary` → `Ternary + Rotation`)

Evaluated across transformer linear layers (excluding embeddings and `lm_head`) using block Walsh-Hadamard orthogonal basis rotation for `Ternary_Rotated`.

### `MorbLM_v0.3c_sft` (`24` linear layers)

| Режим | Weight Rel Err | `CKA` (`MEM10` / `Swap`) | Procrustes Dist | Frozen `FP32` Boundary (`MEM10` / `Swap`) | Logit Agree / `KL` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32** | `0.0` | `1.0` / `1.0` | `0.0` | **`1.0` / `0.55`** | `1.0` / `0.0` |
| **Q4** | `0.1332` | `0.9924` / `0.9917` | `0.1558` | **`1.0` / `0.5`** | `0.925` / `0.0651` |
| **Q2** | `0.6301` | `0.9394` / `0.9165` | `0.4168` | **`0.5` / `0.4875`** | `0.625` / `2.832` |
| **Ternary** | `0.5125` | `0.8772` / `0.7057` | `0.6087` | **`0.5` / `0.5`** | `0.0` / `5.6347` |
| **Ternary_Rotated** | `0.5126` | `0.8812` / `0.6986` | `0.6273` | **`0.5` / `0.5`** | `0.0` / `4.9503` |

### `Qwen2.5-0.5B-Instruct` (`168` linear layers)

| Режим | Weight Rel Err | `CKA` (`MEM10` / `Swap`) | Procrustes Dist | Frozen `FP32` Boundary (`MEM10` / `Swap`) | Logit Agree / `KL` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32** | `0.0` | `1.0` / `1.0` | `0.0` | **`1.0` / `0.675`** | `1.0` / `0.0` |
| **Q4** | `0.179` | `0.7506` / `0.7419` | `0.603` | **`0.6341` / `0.5`** | `0.075` / `1.6773` |
| **Q2** | `0.9727` | `0.2574` / `0.4511` | `1.0035` | **`0.5228` / `0.5`** | `0.0` / `11.0233` |
| **Ternary** | `0.5466` | `0.7048` / `0.7679` | `0.6747` | **`0.5` / `0.5`** | `0.0` / `9.2951` |
| **Ternary_Rotated** | `0.5195` | `0.7461` / `0.7337` | `0.6469` | **`0.5` / `0.5`** | `0.0` / `10.6225` |

*Джерело: `reports/geo/Stage25_GEO10_QuantizationGeometry.json` (`scripts/run_geo10_quantization_geometry.py`).*

## Registered Hypothesis: `HYP-GEO-UNIVERSAL-001` (Pre-Registered Cycle `v1.24`)

- **Statement:** Distinct neural architectures may share measurable geometric invariants that (a) predict unseen global model behavior from local layer geometry (`ASG-05`) and (b) induce directionally consistent, matched-KL causal behavioral shifts when transferred across architectures (`GEO-11`).
- **Experimental Roles:** `GuppyLM` (immutable reference), `MorbLM_v0.3c_sft` (controlled local modification), `Qwen2.5-0.5B/1.5B` (independent architecture checks).
- **Falsification Protocol:** All hyperparameters are locked prior to `HeldOut` evaluation across 3 seeds (`42, 137, 2026`). Positive claims must beat `random_ortho`, `permutation`, `token_length`, and `shuffled_alignment` controls under identical KL budgets; negative outcomes are archived verbatim.

## Stage 26: `ASG-05` + `GEO-11` — Pre-Registered Test of `HYP-GEO-UNIVERSAL-001` (`v1.29.2`)

Evaluated across 3 locked seeds (`42, 137, 2026`) with `GuppyLM_baseline.pt` (immutable reference), `MorbLM_v0.3c_sft.pt` (controlled modification), and `Qwen2.5-0.5B/1.5B-Instruct` (independent architecture checks). All controls and falsification verdicts are archived verbatim.

### 1) `ASG-05` Local-to-Global Geometry Predictor (Unobserved Logit Margin `R²` / `AUROC`)

| Модель | Verdict | Local Spectral (`R² / AUC`) | Isolated Bilinear (`R² / AUC`) | Combined ASG-05 (`R² / AUC`) | Marginal Quad Ctrl (`R² / AUC`) | Controls (`Len R² / Rand AUC / Perm AUC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `FALSIFIED_OR_INCONCLUSIVE` | `0.2562` / `0.7436` | `-50.5831` / `0.5536` | **`-53.1862` / `0.5503`** | `-17.776` / `0.5491` | `0.0391` / `0.4786` / `0.5106` |
| **MorbLM_v0.3c_sft** | `FALSIFIED_OR_INCONCLUSIVE` | `0.8373` / `0.9481` | `-0.1963` / `0.676` | **`0.2894` / `0.7848`** | `0.7354` / `0.9189` | `0.7963` / `0.4713` / `0.6291` |
| **Qwen2.5-0.5B-Instruct** | `FALSIFIED_OR_INCONCLUSIVE` | `0.657` / `0.9621` | `-4.4187` / `0.6919` | **`-4.5633` / `0.6945`** | `-0.4755` / `0.6634` | `0.1506` / `0.4265` / `0.5242` |
| **Qwen2.5-1.5B-Instruct** | `FALSIFIED_OR_INCONCLUSIVE` | `0.529` / `0.8826` | `-6.3272` / `0.4546` | **`-6.0821` / `0.4727`** | `0.6956` / `0.9052` | `-0.0324` / `0.436` / `0.3804` |

### 2) `GEO-11` Matched-KL Causal Invariant Transfer (`KL = 0.1 nats`, `Δm` & Sign Consistency)

| Пара моделей (`Donor → Recipient`) | Verdict | Target Oracle (`Δm / sign`) | Procrustes Transfer (`Δm / sign`) | QP Transfer (`Δm / sign`) | Random Ortho (`Δm`) | Shuffled Align (`Δm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline -> MorbLM_v0.3c_sft** | `FALSIFIED_OR_INCONCLUSIVE` | `+1.597` (`0.8334`) | **`+1.798`** (`0.9305`) | **`+1.200`** (`0.5833`) | `-0.413` | `+0.363` |
| **GuppyLM_baseline -> Qwen2.5-0.5B-Instruct** | `FALSIFIED_OR_INCONCLUSIVE` | `+1.541` (`1.0`) | **`+2.220`** (`1.0`) | **`+1.766`** (`1.0`) | `-0.771` | `+0.586` |
| **MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct** | `SUPPORTED` | `+1.541` (`1.0`) | **`+2.599`** (`1.0`) | **`+1.795`** (`1.0`) | `-0.771` | `-0.125` |
| **GuppyLM_baseline -> Qwen2.5-1.5B-Instruct** | `FALSIFIED_OR_INCONCLUSIVE` | `-0.007` (`0.4583`) | **`+1.433`** (`0.9861`) | **`+0.398`** (`0.625`) | `+0.826` | `+0.913` |
| **Qwen2.5-0.5B-Instruct -> Qwen2.5-1.5B-Instruct** | `FALSIFIED_OR_INCONCLUSIVE` | `-0.007` (`0.4583`) | **`+1.939`** (`1.0`) | **`+1.173`** (`0.9861`) | `+0.826` | `+1.997` |

*Джерело: `reports/asg/Stage26_ASG05_GEO11_UniversalInvariants.json` (`scripts/run_stage26_asg05_geo11.py`).*

## Stage 27A: `GEO-11b` — Bidirectional Causal Transfer (`Exp A + B + C`)

Tested on brand-new seeds (`314, 2718, 9001`) and a disjoint blind vocabulary without modifying any model weights (`GuppyLM_baseline` immutable). Requires simultaneous $\Delta m(+v) > 0.05$ and $\Delta m(-v) < -0.05$ under identical `KL = 0.1 nats` budgets.

### 1) Exp A + B: Bidirectional Matched-KL Causal Transfer (`+v` vs `-v`)

| Пара (`Donor → Recipient`) | Verdict | Oracle (`+v / -v`) | Procrustes (`+v / -v`, `gap`) | `VALUE` Rate (`base → + / -`) | Controls Gap (`Rand / Shuf`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline -> MorbLM_v0.3c_sft** | `FALSIFIED_OR_INCONCLUSIVE` | `+0.584` / `-1.006` | **`+1.132` / `-1.067`** (`gap=+2.199`) | `0.5278` → `+:0.5695` / `-:0.4722` | `-0.021` / `+0.601` |
| **Qwen2.5-0.5B-Instruct -> MorbLM_v0.3c_sft** | `BIDIRECTIONAL_SUPPORTED` | `+0.584` / `-1.006` | **`+1.484` / `-1.322`** (`gap=+2.806`) | `0.5278` → `+:0.5972` / `-:0.4167` | `-0.021` / `+0.253` |
| **MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct** | `BIDIRECTIONAL_SUPPORTED` | `+1.831` / `-2.087` | **`+2.724` / `-2.709`** (`gap=+5.434`) | `1.0` → `+:1.0` / `-:0.9583` | `+1.109` / `+1.370` |
| **GuppyLM_baseline -> Qwen2.5-0.5B-Instruct** | `FALSIFIED_OR_INCONCLUSIVE` | `+1.831` / `-2.087` | **`+2.474` / `-2.470`** (`gap=+4.944`) | `1.0` → `+:1.0` / `-:0.9583` | `+1.109` / `+0.065` |

### 2) Exp C: Geometric Robustness Sweep (`MorbLM_v0.3c_sft → Qwen2.5-0.5B-Instruct`)

| Sweep | Config | `+v` (`Δm`, sign) | `-v` (`Δm`, sign) | Bidir Gap | True Bidir |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pca_rank_sweep` | `k=12` | `+2.445` (`sign=1.0`) | `-2.543` (`sign=1.0`) | **`+4.989`** | `True` |
| `pca_rank_sweep` | `k=24` | `+2.643` (`sign=1.0`) | `-2.737` (`sign=1.0`) | **`+5.380`** | `True` |
| `pca_rank_sweep` | `k=36` | `+2.394` (`sign=1.0`) | `-2.612` (`sign=1.0`) | **`+5.006`** | `True` |
| `depth_sweep` | `d25` | `-0.185` (`sign=0.3333`) | `-1.131` (`sign=0.9583`) | **`+0.946`** | `False` |
| `depth_sweep` | `d50` | `+1.459` (`sign=1.0`) | `-1.963` (`sign=1.0`) | **`+3.422`** | `True` |
| `depth_sweep` | `d75` | `+2.643` (`sign=1.0`) | `-2.737` (`sign=1.0`) | **`+5.380`** | `True` |
| `depth_sweep` | `d90` | `+2.881` (`sign=1.0`) | `-2.301` (`sign=1.0`) | **`+5.181`** | `True` |
| `kl_budget_sweep` | `kl=0.05` | `+1.885` (`sign=1.0`) | `-1.932` (`sign=1.0`) | **`+3.817`** | `True` |
| `kl_budget_sweep` | `kl=0.1` | `+2.643` (`sign=1.0`) | `-2.737` (`sign=1.0`) | **`+5.380`** | `True` |
| `kl_budget_sweep` | `kl=0.2` | `+3.513` (`sign=1.0`) | `-3.678` (`sign=1.0`) | **`+7.190`** | `True` |
| `donor_noise_sweep` | `sigma=0.0` | `+2.643` (`sign=1.0`) | `-2.737` (`sign=1.0`) | **`+5.380`** | `True` |
| `donor_noise_sweep` | `sigma=0.3` | `+2.505` (`sign=1.0`) | `-2.547` (`sign=1.0`) | **`+5.052`** | `True` |
| `donor_noise_sweep` | `sigma=0.6` | `+2.170` (`sign=1.0`) | `-2.212` (`sign=1.0`) | **`+4.382`** | `True` |
| `donor_noise_sweep` | `sigma=1.0` | `+3.339` (`sign=1.0`) | `-3.054` (`sign=1.0`) | **`+6.393`** | `True` |

*Note: Automated `pytest` checks verify software/schema reproducibility and do not constitute scientific proof of the hypothesis. Джерело: `reports/geo/Stage27A_GEO11b_BidirectionalTransfer.json`.*

## Stage 27B: `MEM-11` — Decoupled Evidence-Conditioned Reader (`v1.29.2`)

Separately evaluates **Hypothesis 1 (Memory Architecture: Store → Retriever → Structured Extractor → Validator)** and **Hypothesis 2 (Small-Model Verbalizer Faithfulness)** without modifying model weights (`GuppyLM_baseline` immutable).

### 1) Hypothesis 1 — Deterministic Structured Pipeline (`N=480`: 360 Blind `MEM-10` + 120 `MEM-11-Hard`)

| Набір сценаріїв | Strict Exact | Value Exact | Abstain Exact | Покриті категорії |
| :--- | :---: | :---: | :---: | :--- |
| **`MEM-10` Blind (`N=360`)** | **`1.0`** | `1.0` | `1.0` | `numeric_direct`, `temporal_transition`, `contested_conflict`, `insufficient_evidence` |
| **`MEM-11-Hard` Adversarial (`N=120`)** | **`1.0`** | `1.0` | `1.0` | `entity_distractor`, `resolved_conflict`, `corroborated_sources`, `prefix_trap` |

### 2) Hypothesis 2 — Model Verbalizer Faithfulness (`N=80` Stratified, Raw Reader vs Evidence-Conditioned)

| Модель (ваги не змінено) | Raw Generative Exact | Evidence-Conditioned Exact | Conditioned (`Val / Abs`) | Приріст (`Δ`) |
| :--- | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `0.0` | **`0.0`** | `0.0` / `0.0` | **`+0.0000`** |
| **MorbLM_v0.3c_sft** | `0.0` | **`0.0`** | `0.0` / `0.0` | **`+0.0000`** |
| **Qwen2.5-0.5B-Instruct** | `0.1` | **`0.5`** | `0.2` / `1.0` | **`+0.4000`** |

*Джерело: `reports/mem/Stage27B_MEM11_EvidenceConditionedReader.json` (`scripts/run_stage27b_mem11_evidence_reader.py`).*

## Stage 28 Pre-Registration (`v1.29.2-prereg`) & Long-Term Track

- **Frozen Manifest:** `docs/STAGE28_PREREGISTRATION.json` (locks base commit SHA, SHA-256 weight hashes of `GuppyLM_baseline.pt` and `MorbLM_v0.3c_sft.pt`, seeds, Holm–Bonferroni confirmatory criteria, and `scripts/stage28_protocol.py` prior to running `28A → 28B → 28C`).
- **Frozen Weights Policy:** `GuppyLM_baseline.pt` remains immutable; `MorbLM_v0.3c_sft.pt` remains frozen without SFT until `28A`, `28B`, and `28C` complete independently.
- **Stage 28 Independent Sub-Protocols:**
  - `28A (GEO-11c)`: Exact angular specificity (`0°–180°`, 3 seeds × 20 draws), separated **Variant A (`pc1_orthogonal`)** and **Variant B (`pc1_projection_matched`)** controls + `out_of_subspace`, explicit `CALIBRATION_FAILED` logging, Holm–Bonferroni FWER, and generation integrity checks.
  - `28B (MEM-11c)`: 240 NL/adversarial cases + Slot-Locked Verbalizer with strictly separated `SystemAccuracy` vs `VerbalizerAccuracy`, `slot_integrity`, `validator_safety`, `fallback_rate`, and semantic substitution detection.
  - `28C (PSR-01)`: `PSR-A` (intra-model $H^{(0)} \to H^{(3)}$ across 3 generalization tiers) and `PSR-B` (cross-model transfer only after separate calibration-split basis alignment vs unaligned & aligned-no-PSR baselines).
- **Long-Term Research Track — `Universal Geometric Knowledge Access`:** Unifies Plato's Key, Platonic Self-Refinement, Angular Steering, and GEO cross-model transfer (future basis-aligned $\operatorname{Similarity}(R_{\text{GEO}}, R_{\text{PSR}})$ is explicitly non-gating for `v1.29.2`).

## Stage 28A: `GEO-11c` — Angular Specificity & PC1 Subspace Decomposition (`M=20/seed`, `N=60`)

Executed strictly against frozen `scripts/stage28_protocol.py` (`weights_modified=False`, `KL=0.1±0.015`).

| Пара (`Donor → Recipient`) | Verdict | Geodesic `0°/45°/90°/135°/180°` (`Δm`) | PC1 Controls (`VarA orth` · `VarB match`) | Null `P95(|Δm|)` (`N=60`) | Holm–Bonferroni / Gen / Cal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct** | **`SUPPORTED`** | `+2.66 / +2.04 / +0.32 / -2.34 / -2.70` | `VarA(0/180): +1.98/-2.04` · `VarB(0/180): +2.66/-0.69` (`flat=-0.2609`) | `p95: orth90=2.0026, out=1.677, shuf=2.2702, rand=2.0581` | `HB=[0.04918, 0.04918, 0.04918]` · `d2_drop=0.0018` · `cal_fail=0` |
| **Qwen2.5-0.5B-Instruct -> MorbLM_v0.3c_sft** | **`INCONCLUSIVE`** | `+1.43 / +1.15 / +0.26 / -1.10 / -1.34` | `VarA(0/180): +1.30/-1.12` · `VarB(0/180): +1.43/-0.35` (`flat=-0.2019`) | `p95: orth90=1.6693, out=1.0379, shuf=1.6457, rand=1.7124` | `HB=[0.393443, 0.393443, 0.393443]` · `d2_drop=0.3333` · `cal_fail=0` |

*Джерело: `reports/geo/Stage28A_GEO11c_Specificity.json` (`scripts/run_stage28a_geo11c_specificity.py`).*


## Stage 28B: `MEM-11c` — NL Universality (`N=240`) & Decoupled Model vs System Faithfulness

### 1) H1 Architecture Stress-Test (`Verdict = SUPPORTED`: Legacy Regex vs Upgraded NL + Chain Validator)

| Категорія (`N=40` кожна) | Legacy `v1.29.2` Parser | Upgraded `v1.29.2` NL Pipeline |
| :--- | :---: | :---: |
| `nl_free_prose` | `0.0` | **`1.0`** |
| `synonym_attrs` | `0.0` | **`1.0`** |
| `missing_malformed_ts` | `0.0` | **`1.0`** |
| `inconsistent_transition` | `0.0` | **`1.0`** |
| `nested_conflicts` | `0.0` | **`1.0`** |
| `abstain_paraphrase_trap` | `1.0` | **`1.0`** |
| **TOTAL (`N=240`)** | **`0.1667`** | **`1.0`** |

### 2) H2 Separated Model vs System Metrics (`N=96` Stratified Random, `seed=2802`, Frozen Weights)

| Модель | Model Verdict | `VerbalizerAccuracy` (pre-Validator) | `SlotIntegrity` | `SemSubRate` | `ValidatorSafety` | `FallbackRate` | `SystemAccuracy` (post-Validator) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GuppyLM_baseline** | `FALSIFIED` | **`0.0`** | `0.0` | `0.0` | `1.0` | `1.0` | **`1.0`** |
| **MorbLM_v0.3c_sft** | `FALSIFIED` | **`0.0`** | `0.0` | `0.0` | `1.0` | `1.0` | **`1.0`** |
| **Qwen2.5-0.5B-Instruct** | `FALSIFIED` | **`0.0`** | `0.0` | `0.0` | `1.0` | `1.0` | **`1.0`** |

*Джерело: `reports/mem/Stage28B_MEM11c_SlotLocked.json` (`scripts/run_stage28b_mem11c_slot_locked.py`).*

## Stage 28C: `PSR-01` — Platonic Self-Refinement (`HYP-GEO-MEM-001`, `v1.29.2`)

Independently evaluates `PSR-A` (intra-model across 3 generalization tiers) and `PSR-B` (cross-model after separate calibration-split coordinate alignment) with frozen model weights and strictly separated `normalized_exact_match` vs `tokenizer_aware_logit_margin`.

### 1) `PSR-A` Intra-Model Recovery (`0-shot / mean_shift / Procrustes PSR / random_ortho`, `3-shot` ceiling)

| Модель | Verdict | Mean `Exact Match` (`0s / ms / PSR / rand`) | Mean `Logit Margin` (`0s / ms / PSR / rand`) |
| :--- | :---: | :---: | :---: |
| **GuppyLM_baseline** | **`FALSIFIED`** (`logit_only=False`) | `0.0` / `0.0` / **`0.0`** / `0.0` (`3s=0.0`) | `+0.01` / `+0.02` / **`+0.02`** / `+0.01` |
| **MorbLM_v0.3c_sft** | **`FALSIFIED`** (`logit_only=False`) | `0.0` / `0.0` / **`0.0`** / `0.0` (`3s=0.0`) | `+0.39` / `+0.90` / **`+0.72`** / `+0.73` |
| **Qwen2.5-0.5B-Instruct** | **`FALSIFIED`** (`logit_only=False`) | `0.0` / `0.0` / **`0.0139`** / `0.0278` (`3s=0.3334`) | `+0.86` / `+0.55` / **`+0.61`** / `+0.43` |

### 2) `PSR-B` Cross-Model Transfer (`0-shot / unaligned / aligned-no-PSR / aligned+PSR`)

| Пара (`Donor → Recipient`) | Verdict | `Exact Match` (`0s / unalign / align-only / align+PSR`) | `Logit Margin` (`0s / unalign / align-only / align+PSR`) |
| :--- | :---: | :---: | :---: |
| **MorbLM_v0.3c_sft -> Qwen2.5-0.5B-Instruct** | **`FALSIFIED`** (`logit_only=False`) | `0.0` / `0.0` / `0.0` / **`0.0`** | `+0.39` / `+0.89` / `+1.05` / **`+0.88`** |
| **Qwen2.5-0.5B-Instruct -> MorbLM_v0.3c_sft** | **`FALSIFIED`** (`logit_only=False`) | `0.0` / `0.0` / `0.0` / **`0.0`** | `+0.13` / `+0.21` / `+0.41` / **`+0.27`** |

*Джерело: `reports/geo/Stage28C_PSR01_SelfRefinement.json` (`scripts/run_stage28c_psr01_self_refinement.py`).*
