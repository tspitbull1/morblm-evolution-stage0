"""Standalone Ed25519 signature and schema test for artifacts_manifest.json (no torch required)."""

import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_KEYS = ("backbone", "bundle", "onnx_l5", "stage17_3_adv_adapter")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _verify_ed25519(pub_p: Path, manifest_p: Path, sig: bytes) -> None:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        with tempfile.NamedTemporaryFile() as tf:
            tf.write(sig)
            tf.flush()
            res = subprocess.run(
                [
                    "openssl", "pkeyutl", "-verify", "-pubin",
                    "-inkey", str(pub_p), "-rawin",
                    "-in", str(manifest_p), "-sigfile", tf.name,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"OpenSSL Ed25519 verification failed: {res.stdout} {res.stderr}"
        return

    pub = serialization.load_pem_public_key(pub_p.read_bytes())
    assert isinstance(pub, Ed25519PublicKey)
    pub.verify(sig, manifest_p.read_bytes())


def test_artifacts_manifest_ed25519_signature_and_digests():
    manifest_p = ROOT / "artifacts_manifest.json"
    sig_p = ROOT / "artifacts_manifest.json.sig"
    pub_p = ROOT / "artifacts_manifest.pub"
    assert manifest_p.is_file() and sig_p.is_file() and pub_p.is_file()

    sig = base64.b64decode(sig_p.read_bytes().strip())
    _verify_ed25519(pub_p, manifest_p, sig)

    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    digests = data["artifacts_sha256"]
    for key in EXPECTED_KEYS:
        assert key in digests, f"Missing SHA-256 entry for {key}"
        assert HEX64_RE.match(digests[key]), f"Invalid SHA-256 digest for {key}: {digests[key]}"
