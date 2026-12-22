# Contributing to MorbLM Evolution Lab & Runtime v1.0

Thank you for contributing to **MorbLM** — applied LLM modernization and modular Runtime v1.0 built upon [`CGE Studio`](https://github.com/tspitbull1/CGE-Studio) research!

## Repository Split

- Submit **applied `MorbLM` model evolution, `GOR`/`iWSP` organs, CLI, and `MorbLMCompanionAdapter`** changes to **`morblm-evolution-stage0`**.
- Submit **core research experiments** (`GEO`, `MEM`, `ASG`, `ATG`, `JET`, `PSR`, `FGL-00`–`FGL-10`) and preregistration manifests to **[`CGE-Studio`](https://github.com/tspitbull1/CGE-Studio)**.

## Branch & Pull Request Workflow

1. Create a focused feature branch from `main` (e.g., `feat/runtime-organ`, `fix/mem10-parser`, `chore/pii-cleanup`).
2. Keep pull requests scoped and never commit directly to `main`.
3. Use a GitHub noreply email in local git config (`git config user.email "<id>+<login>@users.noreply.github.com"`).
4. Ensure all lightweight CI checks (`pytest` including `test_manifest_integrity.py` and `test_privacy_hygiene.py`) pass before requesting review.

## Reproducibility & Integrity Standards

- **Frozen Backbone Policy:** Keep `GuppyLM_baseline.pt` immutable and `MorbLM_v0.4b_sft.pt` frozen (`0%` runtime weight modifications).
- **Single Source of Truth:** Keep `VERSION` aligned across `README.md`, `pyproject.toml`, `artifacts_manifest.json`, and `reports/**/*.json`.
- **Fail-Closed Verification:** Never bypass Ed25519 manifest signature or pre-load SHA-256 verification in `morblm_unified_cli.py`.
- **Honest Reporting:** Archive negative controls (such as Full SFT catastrophic forgetting in `v0.5`) alongside positive runtime metrics.

## Privacy & Portability Checklist (Mandatory)

- [ ] No hardcoded absolute home-directory paths (e.g., user-specific home folders or `C:\Users\...`) — use `Path.home()`, `CGE_DATA_DIR`, or `~/CGE_DATA`.
- [ ] No personal machine hostnames, email addresses, API keys, or tokens.
- [ ] No raw OS hardware/package/partition dumps in `audit/` or `reports/`.
- [ ] No edits to `artifacts_manifest.json`, `.sig`, or `.pub` unless intentionally re-signing released artifacts.
