# Changelog

All notable milestones in **MorbLM — Модифікація мовної моделі та модульний Runtime v1.0** are documented here. Stage-by-stage metrics live in [`MORBLM_EVOLUTION.md`](MORBLM_EVOLUTION.md). Core neural geometry and memory research lives in [`tspitbull1/CGE-Studio`](https://github.com/tspitbull1/CGE-Studio).

## Unreleased — Project Separation, Management & Privacy Hygiene
- Physically separated `morblm-evolution-stage0` (applied MorbLM LLM modification & Runtime v1.0) from `CGE-Studio` (research lab): removed CGE-Studio-only research packages (`app/`, `causal/`, `memory/`, `database/`, `diagnostics/`, `donors/`, `interventions/`, `optimization/`, `research/`, `analyst/`, `benchmark/`, `core/`, `experiments/`, `adapters/`, `archive/`), 72 research scripts, and research-only reports/tests.
- Kept MorbLM fully standalone with `models/guppy/loader.py`, `scripts/run_mem10_blind_benchmark.py`, and the 2 baseline MEM JSONs needed by `scripts/build_stage1_baseline.py`.
- Removed all hardcoded local user paths (replaced with `~/...` / `CGE_DATA_DIR`), removed personal laptop hostname references, and anonymized `audit/hardware_report.txt`.
- Made `scripts/check_morblm.sh` portable across checkout locations and fixed fractured Stage 16–18 tables in `MORBLM_EVOLUTION.md`.
- Rewrote `README.md` in Ukrainian, added `LICENSE` (MIT), `pyproject.toml`, `.env.example`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/` templates, GitHub Actions CI, `tests/test_manifest_integrity.py`, and `tests/test_privacy_hygiene.py`.

## `v1.29.2` (December 2026)
- **Fail-Closed Hardening:** Ed25519-signed `artifacts_manifest.json`, pre-load SHA-256 verification of all 4 artifacts, strict `MEM-10` grammar validation, and reproducible `scripts/check_morblm.sh`.

## `v1.29.1` (December 2026)
- External `artifacts_manifest.json`, dynamic CLI `VERSION`, Stage 17.9 300-query open-ended regression (`FP=0%`, `FN=0%`), Stage 18.1–18.3 shared latent space & Whisper ASR robustness (`100%`), and compiled preprint PDF (`docs/preprint_v1_29_1.pdf`).

## `v1.29.0` (December 2026)
- Completed Stage 17 (`17.1`–`17.6`): Benchmark v2 (`1,056` queries, `p99 = 0.0234 / 0.3727 ms`, `324.5 MB` peak RSS), hybrid semantic verification (`87.50%`), error propagation isolation (`0%`), 32B latent protocol ablation (`+12.22 pp`), and `MorbLMCompanionAdapter`.

## `v1.28.0`–`v1.28.1` (December 2026)
- MorbLM Runtime v1.0 unified CLI, ONNX INT8 `L5` export, paired CPU benchmarks (`588.6×` arithmetic, `130.2×` `MEM-10`), multifunction Socket transfer (`GuppyLM → MorbLM → Qwen2.5-0.5B`), and Stage 16.5b adversarial pair adapter.

## `Stage 0`–`Stage 15b` (Foundational Evolution)
- Model passport & `GuppyLM_baseline` control (`Stage 0–1`), `MorbLM v0.4b` SFT (`94.53%` `stage2_v1`), `v0.5` Full SFT catastrophic forgetting negative control, Portable Geometric Organs (`GOR-01`–`07`), `iWSP` micro-organs (`IWS-01`–`08`), autonomous organ compiler (`Stage 14`), and contrastive view adapter (`Stage 15b`).
