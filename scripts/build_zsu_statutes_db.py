#!/usr/bin/env python3
"""Build or update the offline ZSU Statutes SQLite FTS5 database and SHA-256 manifest.

Usage examples:
  # Build from curated offline built-in statutes into CGE_DATA/zsu_statutes.sqlite:
  .venv/bin/python scripts/build_zsu_statutes_db.py --verify

  # Import full local texts (.txt / .html / .pdf) for one or more statutes:
  .venv/bin/python scripts/build_zsu_statutes_db.py --svs path/to/svs.txt --sgvs path/to/sgvs.pdf

  # Attempt online fetch from official zakon.rada.gov.ua (graceful fallback to built-in if offline):
  .venv/bin/python scripts/build_zsu_statutes_db.py --fetch-rada --verify
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from morblm.zsu_statutes.importer import (
    DEFAULT_DB_PATH,
    DEFAULT_MANIFEST_PATH,
    ZSUStatutesImporter,
)
from morblm.zsu_statutes.kb import ABSTAIN_ANSWER, ZSUStatutesKB


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build offline MorbLM v2.0 ZSU Statutes SQLite FTS5 DB & SHA-256 manifest."
    )
    parser.add_argument(
        "--db-path",
        "--output",
        dest="db_path",
        type=Path,
        default=REPO_ROOT / DEFAULT_DB_PATH,
        help=f"Output SQLite path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--manifest",
        dest="manifest_path",
        type=Path,
        default=None,
        help=f"Output manifest JSON path (default: alongside DB as {DEFAULT_MANIFEST_PATH.name})",
    )
    parser.add_argument("--svs", type=Path, default=None, help="Local .txt/.html/.pdf for СВС (548-XIV)")
    parser.add_argument("--ds", type=Path, default=None, help="Local .txt/.html/.pdf for ДС (551-XIV)")
    parser.add_argument("--sgvs", type=Path, default=None, help="Local .txt/.html/.pdf for СГВС (550-XIV)")
    parser.add_argument("--ss", type=Path, default=None, help="Local .txt/.html/.pdf for СС (549-XIV)")
    parser.add_argument(
        "--fetch-rada",
        action="store_true",
        help="Attempt to fetch full texts from zakon.rada.gov.ua (falls back to built-in if offline)",
    )
    parser.add_argument(
        "--no-builtin",
        action="store_true",
        help="Do not pre-seed curated built-in articles before importing sources",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="HTTP timeout in seconds when --fetch-rada is used (default: 20)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-build smoke verification queries and print latency/status summary",
    )
    return parser.parse_args(argv)


def run_verification(db_path: Path) -> dict:
    kb = ZSUStatutesKB(db_path=db_path, auto_load_builtin=False)
    try:
        checks = {}
        r1 = kb.answer("ст. 11 СВС")
        checks["direct_svs_11"] = {
            "found": r1["found"],
            "latency_ms": r1["latency_ms"],
            "citations": [c["citation"] for c in r1["citations"]],
        }
        r2 = kb.answer("чатовому застосувати зброю")
        checks["inflection_sentinel_weapon"] = {
            "found": r2["found"],
            "latency_ms": r2["latency_ms"],
            "citations": [c["citation"] for c in r2["citations"]],
        }
        r3 = kb.answer("військове вітання Слава Україні")
        checks["repealed_ss_warning"] = {
            "found": r3["found"],
            "latency_ms": r3["latency_ms"],
            "has_warning": bool(r3["legal_warnings"]),
            "citations": [c["citation"] for c in r3["citations"]],
        }
        r4 = kb.answer("рецепт борщу")
        checks["abstain_off_domain"] = {
            "found": r4["found"],
            "answer": r4["answer"],
            "abstained_cleanly": (not r4["found"] and r4["answer"] == ABSTAIN_ANSWER),
            "latency_ms": r4["latency_ms"],
        }
        return checks
    finally:
        kb.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_files: dict[str, Path] = {}
    if args.svs:
        source_files["SVS"] = args.svs
    if args.ds:
        source_files["DS"] = args.ds
    if args.sgvs:
        source_files["SGVS"] = args.sgvs
    if args.ss:
        source_files["SS"] = args.ss

    importer = ZSUStatutesImporter()
    manifest = importer.build_database(
        db_path=args.db_path,
        source_files=source_files or None,
        fetch_online=args.fetch_rada,
        include_builtin=not args.no_builtin,
        manifest_path=args.manifest_path,
        timeout=args.timeout,
    )

    output = {
        "db_path": manifest["db_path"],
        "manifest_path": manifest["manifest_path"],
        "db_sha256": manifest["db_sha256"],
        "db_size_bytes": manifest["db_size_bytes"],
        "total_articles": manifest["total_articles"],
        "articles_per_statute": manifest["articles_per_statute"],
        "imported_sources": manifest["imported_sources"],
        "fetch_errors": manifest["fetch_errors"],
    }

    if args.verify:
        output["verification"] = run_verification(Path(manifest["db_path"]))

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
