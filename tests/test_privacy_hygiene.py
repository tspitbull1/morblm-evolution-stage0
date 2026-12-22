"""Privacy and portability regression test preventing leaked personal paths or identifiers."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".pt", ".pth", ".onnx", ".pyc", ".bin", ".zip", ".db", ".sqlite"}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache"}


def _forbidden_patterns() -> list[tuple[str, re.Pattern[str]]]:
    # Built via concatenation so this test file contains no literal sensitive tokens.
    return [
        ("local_username", re.compile(re.escape("brom" + "idze"), re.IGNORECASE)),
        ("machine_hostname", re.compile(re.escape("faso" + "lka"), re.IGNORECASE)),
        ("personal_email", re.compile(re.escape("@gma" + "il.com"), re.IGNORECASE)),
        ("hardware_vendor_fingerprint", re.compile(re.escape("acer " + "incorporated"), re.IGNORECASE)),
        ("desktop_snap_dump", re.compile(re.escape("/sn" + "ap/" + "thunderbird"), re.IGNORECASE)),
        ("hardcoded_home_path", re.compile(re.escape("/" + "ho" + "me" + "/") + r"[a-zA-Z0-9._-]+/")),
    ]


def test_no_personal_info_or_hardcoded_home_paths():
    patterns = _forbidden_patterns()
    violations: list[str] = []

    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if SKIP_DIRS.intersection(path.parts):
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(ROOT).as_posix()
        for line_no, line in enumerate(text.splitlines(), 1):
            for label, rx in patterns:
                if rx.search(line):
                    violations.append(f"{rel}:{line_no} [{label}]")

    assert not violations, "Privacy hygiene violations found:\n" + "\n".join(violations[:50])
