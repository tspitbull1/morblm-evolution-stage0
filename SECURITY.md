# Security Policy

## Cryptographic Artifact Integrity (Fail-Closed)

MorbLM Runtime v1.0 enforces **fail-closed Ed25519 verification** before loading external model weights or modular organ bundles:

- **Manifest:** `artifacts_manifest.json` records `SHA-256` digests for `MorbLM_v0.4b_sft.pt`, `MorbLM_v1_0_bundle.pt`, the pinned `ONNX INT8` `L5` graph, and the Stage 17.3 adversarial adapter.
- **Signature & Key:** `artifacts_manifest.json.sig` is verified against the repository-pinned public key `artifacts_manifest.pub`.
- **Behavior on Tamper or Missing Manifest:** Loading aborts immediately (`FileNotFoundError` / signature verification exception). Never disable `verify_integrity=True` when running untrusted checkpoints.

## Runtime & Input Safety Boundaries

- **Strict Routing:** `MorbLMv1Runtime` validates arithmetic patterns and full `MEM-10` (`Entity.attr = value`) schema before invoking deterministic `iWSP` organs.
- **Fault Isolation:** Intermediate `Validator Gate` blocks `ABSTAIN`, `CONFLICT`, malformed, and overflow (`|x| > 1e7`) values between chained organs.
- **Secrets & Privacy:** External checkpoints, databases, `.env` files, and local caches are excluded via `.gitignore`. Never commit credentials, private keys, or personal system paths.

## Reporting a Vulnerability

Please report security issues privately through **GitHub Security Advisories** on the repository (`Security` → `Report a vulnerability`). Do not open public issues for exploitable vulnerabilities, credential leaks, or manifest-bypass bugs.
