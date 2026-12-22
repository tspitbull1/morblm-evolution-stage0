# MorbLM Evolution Lab & Modular Runtime v1.0

![Runtime](https://img.shields.io/badge/runtime-MorbLM%20v1.0-purple)
![CGE Studio](https://img.shields.io/badge/CGE--Studio-v1.29.2-blue)
![Backbone](https://img.shields.io/badge/backbone-10.35M%20FP32%20%7C%200%25%20modified-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Hardware](https://img.shields.io/badge/compute-CPU--first-orange)

> **Applied LLM modernization and modular neuro-symbolic runtime layered atop a completely frozen 10.35M-parameter `MorbLM` backbone — built on top of [`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio) research.**

---

## Project Ecosystem

This project is split cleanly into two complementary repositories:

| Repository | Role | Scope |
| :--- | :--- | :--- |
| **[`morblm-evolution-stage0`](https://github.com/tspitbull1/morblm-evolution-stage0)** *(this repo)* | **Applied LLM Modification & Runtime** | Practical evolution of the `MorbLM` model (`Stage 0–5` baseline & Full SFT negative control → `Stage 12` Geometric Organs → `Stage 13` iWSP → `Stage 14–18` Organ Compiler, Cross-Model Socket Transfer, 32-Byte Latent Protocol, Whisper ASR Robustness, `MorbLM Runtime v1.0` CLI & Companion Adapter). |
| **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)** | **Underlying Research Laboratory** | Core research in neural representation geometry (`GEO-01`–`GEO-11c`), Arithmetic–Spectral Geometry (`ASG`), Platonic Self-Refinement (`PSR`), Feature Geometry Lab (`FGL-00`–`FGL-06` → `FGL-10`), and Evidence-Preserving Memory (`MEM-01`–`MEM-11c`). |

---

## Frozen Backbone Passport

| Property | Value |
| :--- | :--- |
| **Active Backbone** | `MorbLM_v0.4b_sft` (`0%` base weights modified at runtime) |
| **Immutable Control** | `GuppyLM_baseline.pt` (preserved read-only for all comparisons) |
| **Architecture** | `custom_gpt`, 6 layers, `d_model=384`, 6 heads, FFN `768`, LayerNorm, learned `pos_emb` |
| **Parameters** | `8,775,168` unique / `10,348,032` with tied `tok_emb`/`lm_head` (`FP32`) |
| **Context / Vocab** | `max_seq_len=256`, BPE `3,866` tokens in a `4,096` matrix |
| **Runtime Bundle** | `MorbLM_v1_0_bundle.pt` (`+694.41 KB` / `+2.02%` overhead, Ed25519 + SHA-256 verified) |

---

## Why Modular Organs Instead of Full SFT?

Full supervised fine-tuning (`MorbLM_v0.5`) on arithmetic and structured tasks caused severe **catastrophic forgetting**: base `stage2_v1` accuracy collapsed from **`100% → 10%`**, while arithmetic accuracy reached only **`13.0%`**.

**MorbLM Runtime v1.0** keeps base weights **100% frozen** and routes structured tasks through verified micro-organs:
- **Interpretable Weight-Space Programming (`iWSP`):** `32` exact analytical parameters (`IWS-01` eq, `IWS-02` max/delta, `IWS-03` add/sub) + `IWS-08` schema-guarded `MEM-10` solver — **`100.0%`** accuracy on In-Dist and `10× OOD`.
- **Portable Geometric Organs (`GOR`) & SAE Compiler:** 10-neuron organs compiled from donor `L5` SAEs and transferred across architectures (`GuppyLM → MorbLM → Qwen2.5-0.5B`) via an unsupervised linear `Socket`.
- **Hybrid Semantic Verification (Stage 17.3):** `IWS-01` numeric guard + zero-leakage `AdversarialPairAdapter` (`23,153` params) — **`87.50%`** (`100%` across all 5 Ukrainian categories).
- **Single-Pass 32-Byte Latent Protocol (Stage 16.6 / 17.6):** `8-float` latent message (`40 B` wire payload with 2 scalar flags) yielding **`94.44% ± 1.92%`** (`+12.22 pp` over Random 32B control) and `1.55×` speedup vs 2-pass.

---

## Runtime v1.0 CPU Benchmarks (`v1.29.2`)

| Benchmark / Stage | Sample Size | Accuracy | Runtime Latency | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 16.2 Arithmetic (paired)** | `N = 20` | **`100.0%`** vs `0%` gen | `0.093 ms` (mean) | **`588.6×`** faster than 8-tok gen (`54.74 ms`) |
| **Stage 16.2 MEM-10 (paired)** | `N = 20` | **`100.0%`** vs `0%` gen | `0.750 ms` (mean) | **`130.2×`** faster than 12-tok gen (`97.65 ms`) |
| **Stage 17.2 Arith `10× OOD`** | `N = 300` (3 seeds) | **`100.0%`** | **`0.0234 ms`** (`p99`) | Lazy cold-start: `1.05 ms` |
| **Stage 17.2 MEM-10 Blind** | `N = 456` (3 seeds) | **`100.0%`** | **`0.3727 ms`** (`p99`) | Full+SHA256: `121.8 ms`; Peak RSS: `324.5 MB` |
| **Stage 17.4 Error Propagation** | `N = 100` | **`100.0%`** valid chain | `0.0%` silent errors | 3 fault-injection classes |
| **Stage 17.9 Open-Ended Reg.** | `N = 300` | `FP=0%`, `FN=0%` | `100%` paired match | Raw `v0.4b` vs Runtime |
| **Stage 18.3 Whisper ASR** | `N = 16` | **`100.0%`** | — | Numeric, semantic & no-hijack checks |
| **Memory Foundation (`MEM-07`)** | `N = 150` | **`150/150` (`100.0%`)** | `0.0%` future leakage | Inherited from `CGE-Studio` `HYP-MEM-002` |

### Evolution Overview (`Stage 0` → `Stage 18`)

- **Stage 0–5:** Baseline audit, dataset factories, `MorbLM v0.4b` SFT (`94.53%` `stage2_v1`), and `v0.5` Full SFT negative control.
- **Stage 12 (`GOR-01`–`07`):** CKA mapping (`L5 = 0.64`), Socket-only control (`0.57` vs `0.00`), INT8 compression (`3.97×`), gated router (`0.000 → 0.900`).
- **Stage 13 (`iWSP`):** Analytical micro-organs, Text Bottleneck (`100%` SHA-256 match), unified controller (`100% / 100% / 98.33%`), `MEM-10` hybrid (`100.0%`).
- **Stage 14–15:** Reproducibility audit, `iWSP` generalization, SAE organ compiler, cross-model transfer to `Qwen2.5-0.5B`, contrastive view adapter.
- **Stage 16–18:** Runtime integrity & Ed25519 manifest, paired benchmarks, 32B latent protocol, hybrid semantic verification, 300-query regression, shared latent space Procrustes analysis, and Whisper ASR robustness.

> Detailed stage-by-stage tables live in **[`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md)** and the historical archive **[`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)**.

<!-- CGE_RELEASES_START -->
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
<!-- CGE_RELEASES_END -->

---

## Quick Start

```bash
# 1. Configure portable environment variables (no hardcoded user paths)
cp .env.example .env

# 2. Install base/dev tools (add [ml], [onnx], [ui] as needed)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 3. Verify Runtime v1.0 & Companion Adapter (requires external CGE_DATA_DIR weights)
python3 morblm_unified_cli.py --info
python3 morblm_unified_cli.py --prompt "347 + 589"
python3 integrations/morblm_companion_adapter.py

# 4. Run lightweight consistency, schema, and privacy tests
pytest tests/test_repo_consistency.py tests/test_privacy_hygiene.py \
       tests/test_stage26_invariants.py tests/test_stage28_results_invariants.py -v
```

### Companion Integration (`MorbLMCompanionAdapter`)

```python
from integrations.morblm_companion_adapter import MorbLMCompanionAdapter

adapter = MorbLMCompanionAdapter(escalate_open_ended=True, lazy_backbone=True)
print(adapter.handle_message("347 + 589"))
# -> {"handled": True, "route": "iws03_add_sub", "answer": "936", ...}
```

### Fail-Closed Ed25519 Integrity

Before loading model weights, `MorbLMv1Runtime` verifies `artifacts_manifest.json` against `artifacts_manifest.pub` and `artifacts_manifest.json.sig` (Ed25519) and validates `SHA-256` digests for the frozen backbone, runtime bundle, ONNX INT8 `L5` graph, and Stage 17.3 adapter.

---

## Repository Layout

```text
morblm-evolution-stage0/
├── morblm_unified_cli.py    # Canonical MorbLM Runtime v1.0 CLI
├── integrations/            # Drop-in MorbLMCompanionAdapter
├── artifacts_manifest.json  # Ed25519-signed SHA-256 manifest (.sig + .pub)
├── archive/legacy_setup/    # Historical v1.0–v1.3 setup/patch scripts (archival only)
├── audit/                   # Anonymized hardware profile, model passports & inventories
├── datasets/ data/          # Tracked manifests (heavy JSONL/weights live in CGE_DATA_DIR)
├── docs/                    # Preprints (PDF/LaTeX/MD), release notes, EXPERIMENTS_LOG.md
├── memory/ database/        # Evidence-preserving memory engine inherited from CGE-Studio
├── models/ adapters/        # GuppyLM/MorbLM loaders & adapters
├── reports/                 # Structured evaluation & synthesis reports (Stages 0–18)
├── scripts/                 # Training, evaluation, export & check_morblm.sh
├── tests/                   # Consistency, invariant, Ed25519 manifest & privacy tests
├── pyproject.toml           # PEP 621 packaging & optional extras
└── VERSION                  # Single source of truth (v1.29.2)
```

---

## Limitations

1. **Open-Ended Ceiling Unchanged:** Modular organs do not expand the general fluency or world knowledge of the frozen 10.35M backbone; open-ended queries escalate to larger local LLMs via `MorbLMCompanionAdapter`.
2. **Schema Dependence of `IWS-08`:** Sub-millisecond `100%` `MEM-10` accuracy requires structured `Entity.attr = value` inputs.
3. **Cross-Lingual Gap:** `english_paraphrase` remains at `25%` in Stage 17.3 due to the predominantly Ukrainian training corpus of the 10.35M backbone.
4. **Support Coverage (Stage 18.2b):** Zero-shot Procrustes transfer across architectures requires coverage of the target task subspace in calibration anchors.

---

## Documentation Index

- **Stage-by-Stage Evolution:** [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md) · [`README_MORBLM.md`](README_MORBLM.md)
- **Research Lab (`FGL-00..06+`):** [`tspitbull1/CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)
- **Experiment Archive:** [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md)
- **Reproducibility & Checksums:** [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- **Preprints & Release Notes:** [`docs/preprint_v1_29_1.pdf`](docs/preprint_v1_29_1.pdf) · [`docs/preprint_v1_29_1.tex`](docs/preprint_v1_29_1.tex) · [`docs/PREPRINT_v1_29_0_EN.md`](docs/PREPRINT_v1_29_0_EN.md) · [`docs/RELEASE_NOTES_v1_29_1.md`](docs/RELEASE_NOTES_v1_29_1.md)
- **Governance:** [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`LICENSE`](LICENSE)
