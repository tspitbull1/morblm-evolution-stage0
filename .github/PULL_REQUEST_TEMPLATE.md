## Summary
- What does this PR change and why?
- Scope: [ ] Runtime / CLI / Adapter  [ ] Organ / Training / Eval  [ ] Hygiene / Docs / CI

## Reproducibility & Tests
- [ ] `VERSION`, `pyproject.toml`, and updated `reports/**/*.json` remain consistent.
- [ ] Frozen backbone policy (`0%` base weights modified at runtime) preserved.
- [ ] Automated checks ran locally (`pytest` lightweight suite + `py_compile`).

## Privacy & Portability Checklist
- [ ] No hardcoded absolute home-directory paths (e.g., user-specific home folders or `C:\Users\...`).
- [ ] No personal machine hostnames, email addresses, API keys, or tokens.
- [ ] No raw OS hardware/package/partition dumps added to `audit/` or `reports/`.
- [ ] `tests/test_privacy_hygiene.py` passes.

## Manifest Integrity
- [ ] `artifacts_manifest.json`, `artifacts_manifest.json.sig`, and `artifacts_manifest.pub` are unmodified (or intentionally re-signed).
