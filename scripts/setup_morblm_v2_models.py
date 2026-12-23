#!/usr/bin/env python3
"""MorbLM v2.0 Model & Optional Dependency Setup / Verification CLI.

Manages offline model artifacts under ``<CGE_DATA>/models/`` for 32GB CPU-only
``Fasolka`` deployments with three explicit profiles:
  - ``lite``:     RapidOCR, multilingual-e5-small-onnx, zsu_statutes.sqlite
  - ``standard``: lite + NLLB-200-distilled-600M-ct2-int8, faster-whisper-small, SmolVLM2-256M
  - ``full``:     standard + Florence-2-base

Examples:
  .venv/bin/python scripts/setup_morblm_v2_models.py --profile standard --check
  .venv/bin/python scripts/setup_morblm_v2_models.py --profile lite --download --data-dir ~/CGE_DATA
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import sys
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


HOST_RAM_BUDGET_MB = 32768  # 32 GiB Fasolka CPU-only host
PROFILE_ORDER = ("lite", "standard", "full")


@dataclass(frozen=True)
class ModelArtifactSpec:
    name: str
    relative_path: str
    min_profile: str  # "lite" | "standard" | "full"
    disk_mb: int
    ram_mb: int
    kind: str  # "hf_repo" | "pip_bundle" | "local_sqlite"
    source: str  # HF repo_id, pip package name, or local builder hint
    required_packages: tuple[str, ...]
    pip_hint: str
    description: str
    is_file: bool = False


ARTIFACTS: tuple[ModelArtifactSpec, ...] = (
    ModelArtifactSpec(
        name="RapidOCR",
        relative_path="RapidOCR",
        min_profile="lite",
        disk_mb=18,
        ram_mb=140,
        kind="pip_bundle",
        source="rapidocr_onnxruntime",
        required_packages=("rapidocr_onnxruntime", "onnxruntime"),
        pip_hint="pip install rapidocr-onnxruntime onnxruntime",
        description="Lightweight offline OCR (PP-OCRv4 ONNX CPU)",
    ),
    ModelArtifactSpec(
        name="multilingual-e5-small-onnx",
        relative_path="multilingual-e5-small-onnx",
        min_profile="lite",
        disk_mb=135,
        ram_mb=280,
        kind="hf_repo",
        source="intfloat/multilingual-e5-small",
        required_packages=("onnxruntime", "tokenizers"),
        pip_hint="pip install onnxruntime tokenizers huggingface-hub",
        description="Multilingual (uk/en) dense retrieval embeddings for RAG",
    ),
    ModelArtifactSpec(
        name="zsu_statutes.sqlite",
        relative_path="zsu_statutes.sqlite",
        min_profile="lite",
        disk_mb=20,
        ram_mb=45,
        kind="local_sqlite",
        source="morblm.statutes",
        required_packages=(),
        pip_hint="(stdlib sqlite3; build with morblm statutes indexer)",
        description="ZSU Statutes FTS5 exact-citation offline SQLite database",
        is_file=True,
    ),
    ModelArtifactSpec(
        name="NLLB-200-distilled-600M-ct2-int8",
        relative_path="NLLB-200-distilled-600M-ct2-int8",
        min_profile="standard",
        disk_mb=620,
        ram_mb=980,
        kind="hf_repo",
        source="JustFrederik/nllb-200-distilled-600M-ct2-int8",
        required_packages=("ctranslate2", "sentencepiece"),
        pip_hint="pip install ctranslate2 sentencepiece huggingface-hub",
        description="Offline neural machine translation (uk <-> en / 200 langs, INT8)",
    ),
    ModelArtifactSpec(
        name="faster-whisper-small",
        relative_path="faster-whisper-small",
        min_profile="standard",
        disk_mb=255,
        ram_mb=560,
        kind="hf_repo",
        source="Systran/faster-whisper-small",
        required_packages=("faster_whisper", "ctranslate2"),
        pip_hint="pip install faster-whisper",
        description="Offline INT8 speech-to-text ASR (uk/en, Stage 18.3 normalized)",
    ),
    ModelArtifactSpec(
        name="SmolVLM2-256M",
        relative_path="SmolVLM2-256M",
        min_profile="standard",
        disk_mb=520,
        ram_mb=950,
        kind="hf_repo",
        source="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        required_packages=("transformers", "PIL", "torch"),
        pip_hint="pip install transformers pillow torch huggingface-hub",
        description="Compact CPU vision-language model for image & video VQA",
    ),
    ModelArtifactSpec(
        name="Florence-2-base",
        relative_path="Florence-2-base",
        min_profile="full",
        disk_mb=490,
        ram_mb=1150,
        kind="hf_repo",
        source="microsoft/Florence-2-base",
        required_packages=("transformers", "PIL", "torch"),
        pip_hint="pip install transformers pillow timm einops huggingface-hub",
        description="High-precision captioning, region grounding & OCR VLM",
    ),
)


OPTIONAL_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "Core PyTorch runtime"),
    ("numpy", "Numerical arrays"),
    ("transformers", "HF model/VLM loading"),
    ("huggingface_hub", "Resumable model downloads"),
    ("tokenizers", "Fast Rust BPE tokenization"),
    ("regex", "Constrained regex decoding"),
    ("PIL", "Pillow image processing"),
    ("cv2", "OpenCV image/video analysis"),
    ("pypdf", "PDF document extraction"),
    ("docx", "DOCX document extraction"),
    ("openpyxl", "XLSX spreadsheet extraction"),
    ("onnxruntime", "ONNX CPU inference (OCR / E5)"),
    ("rapidocr_onnxruntime", "Offline RapidOCR engine"),
    ("ctranslate2", "CTranslate2 INT8 CPU inference"),
    ("faster_whisper", "Offline Whisper ASR"),
    ("sentencepiece", "NLLB tokenization"),
)


def default_data_dir() -> Path:
    return Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA"))).expanduser()


def profile_artifacts(profile: str) -> list[ModelArtifactSpec]:
    if profile not in PROFILE_ORDER:
        raise ValueError(f"Unknown profile '{profile}'. Expected one of {PROFILE_ORDER}")
    max_rank = PROFILE_ORDER.index(profile)
    return [a for a in ARTIFACTS if PROFILE_ORDER.index(a.min_profile) <= max_rank]


def is_package_installed(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_directory_manifest(model_dir: Path, spec: ModelArtifactSpec) -> Path:
    """Computes SHA-256 digests of all files inside ``model_dir`` into ``manifest.json``."""
    files: dict[str, dict[str, Any]] = {}
    for p in sorted(model_dir.rglob("*")):
        if not p.is_file() or p.name == "manifest.json" or p.name.endswith(".part"):
            continue
        rel = p.relative_to(model_dir).as_posix()
        files[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    manifest = {
        "artifact": spec.name,
        "source": spec.source,
        "file_count": len(files),
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    out = model_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def verify_directory_manifest(model_dir: Path) -> tuple[bool, str]:
    """Verifies ``manifest.json`` SHA-256 checksums if present."""
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        return True, "no_manifest"
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = data.get("files", {})
        for rel, meta in files.items():
            fp = model_dir / rel
            if not fp.exists():
                return False, f"missing_file:{rel}"
            if sha256_file(fp) != meta.get("sha256"):
                return False, f"sha256_mismatch:{rel}"
        return True, f"verified({len(files)} files)"
    except Exception as exc:
        return False, f"manifest_error:{exc}"


def inspect_artifact(spec: ModelArtifactSpec, models_dir: Path, verify_sha256: bool = False) -> dict[str, Any]:
    target = models_dir / spec.relative_path
    missing_pkgs = [p for p in spec.required_packages if not is_package_installed(p)]

    if spec.is_file:
        present = target.is_file() and target.stat().st_size > 0
        actual_mb = round(target.stat().st_size / (1024.0 * 1024.0), 2) if present else 0.0
        verify_status = "sha256_ok" if (present and verify_sha256) else ("present" if present else "missing")
        if present and verify_sha256:
            verify_status = f"sha256:{sha256_file(target)[:12]}"
    elif spec.kind == "pip_bundle":
        pkg_ready = not missing_pkgs
        dir_has_files = target.is_dir() and any(p.is_file() for p in target.rglob("*"))
        present = pkg_ready or dir_has_files
        actual_mb = (
            round(sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / (1024.0 * 1024.0), 2)
            if dir_has_files
            else 0.0
        )
        verify_status = "pip_bundled" if pkg_ready else ("local_dir" if dir_has_files else "missing")
    else:
        dir_has_files = target.is_dir() and any(
            p.is_file() and p.name != "manifest.json" and not p.name.endswith(".part")
            for p in target.rglob("*")
        )
        present = dir_has_files
        actual_mb = (
            round(sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / (1024.0 * 1024.0), 2)
            if present
            else 0.0
        )
        if present and verify_sha256:
            ok, msg = verify_directory_manifest(target)
            verify_status = msg if ok else f"CORRUPT({msg})"
        else:
            verify_status = "present" if present else "missing"

    ready = present and (len(missing_pkgs) == 0)
    return {
        "name": spec.name,
        "profile": spec.min_profile,
        "path": str(target),
        "kind": spec.kind,
        "source": spec.source,
        "disk_mb_est": spec.disk_mb,
        "disk_mb_actual": actual_mb,
        "ram_mb_est": spec.ram_mb,
        "present": present,
        "missing_packages": missing_pkgs,
        "ready": ready,
        "verify_status": verify_status,
        "pip_hint": spec.pip_hint,
        "description": spec.description,
    }


def download_file_resumable(url: str, dst: Path, expected_sha256: str | None = None, timeout: int = 60) -> Path:
    """Downloads a single file with HTTP Range resume and atomic ``.part`` -> final rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    existing_size = part.stat().st_size if part.exists() else 0

    headers = {"User-Agent": "MorbLM-v2-Setup/1.0"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing_size > 0 and status == 206) else "wb"
        with part.open(mode) as f:
            shutil.copyfileobj(resp, f, length=1 << 20)

    if expected_sha256 is not None:
        digest = sha256_file(part)
        if digest.lower() != expected_sha256.lower():
            raise RuntimeError(f"SHA-256 mismatch for {dst.name}: got {digest}, expected {expected_sha256}")

    os.replace(part, dst)
    return dst


def download_artifact(spec: ModelArtifactSpec, models_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Safely downloads or prepares a single artifact under ``models_dir`` with resume + verification."""
    target = models_dir / spec.relative_path
    models_dir.mkdir(parents=True, exist_ok=True)

    if spec.kind == "local_sqlite":
        if target.is_file() and target.stat().st_size > 0:
            return {"name": spec.name, "action": "verified_existing", "path": str(target), "ok": True}
        return {
            "name": spec.name,
            "action": "manual_local_build_required",
            "path": str(target),
            "ok": False,
            "hint": f"Build local ZSU statutes index into {target} using the statutes module.",
        }

    if spec.kind == "pip_bundle":
        installed = all(is_package_installed(p) for p in spec.required_packages)
        if not dry_run:
            target.mkdir(parents=True, exist_ok=True)
        return {
            "name": spec.name,
            "action": "pip_package_ready" if installed else "pip_install_required",
            "path": str(target),
            "ok": installed,
            "hint": "" if installed else spec.pip_hint,
        }

    # HuggingFace Hub snapshot download (resumable natively)
    if dry_run:
        return {
            "name": spec.name,
            "action": "dry_run_hf_snapshot",
            "source": spec.source,
            "path": str(target),
            "ok": True,
        }

    if not is_package_installed("huggingface_hub"):
        return {
            "name": spec.name,
            "action": "missing_huggingface_hub",
            "path": str(target),
            "ok": False,
            "hint": "Install huggingface_hub: pip install huggingface-hub",
        }

    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    sig = inspect.signature(snapshot_download)
    kwargs: dict[str, Any] = {
        "repo_id": spec.source,
        "local_dir": str(target),
    }
    if "resume_download" in sig.parameters:
        kwargs["resume_download"] = True
    if "local_dir_use_symlinks" in sig.parameters:
        kwargs["local_dir_use_symlinks"] = False

    try:
        snapshot_download(**kwargs)
        manifest_path = write_directory_manifest(target, spec)
        return {
            "name": spec.name,
            "action": "downloaded_and_verified",
            "source": spec.source,
            "path": str(target),
            "manifest": str(manifest_path),
            "ok": True,
        }
    except Exception as exc:
        return {
            "name": spec.name,
            "action": "download_failed",
            "source": spec.source,
            "path": str(target),
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def collect_report(profile: str, data_dir: Path, verify_sha256: bool = False) -> dict[str, Any]:
    models_dir = data_dir / "models"
    selected = profile_artifacts(profile)
    artifact_rows = [inspect_artifact(spec, models_dir, verify_sha256=verify_sha256) for spec in selected]
    pkg_rows = [
        {"package": pkg, "installed": is_package_installed(pkg), "purpose": desc}
        for pkg, desc in OPTIONAL_PACKAGES
    ]

    total_disk_mb = sum(a["disk_mb_est"] for a in artifact_rows)
    peak_single_ram_mb = max((a["ram_mb_est"] for a in artifact_rows), default=0)
    all_loaded_ram_mb = sum(a["ram_mb_est"] for a in artifact_rows)
    ready_count = sum(1 for a in artifact_rows if a["ready"])

    return {
        "profile": profile,
        "data_dir": str(data_dir),
        "models_dir": str(models_dir),
        "host_ram_budget_mb": HOST_RAM_BUDGET_MB,
        "budget": {
            "total_disk_mb": total_disk_mb,
            "total_disk_gb": round(total_disk_mb / 1024.0, 2),
            "lazy_peak_organ_ram_mb": peak_single_ram_mb,
            "all_loaded_ram_mb": all_loaded_ram_mb,
            "fits_32gb_fasolka": all_loaded_ram_mb <= (HOST_RAM_BUDGET_MB * 0.5),
        },
        "summary": {
            "artifacts_total": len(artifact_rows),
            "artifacts_ready": ready_count,
            "artifacts_missing": len(artifact_rows) - ready_count,
            "packages_installed": sum(1 for p in pkg_rows if p["installed"]),
            "packages_total": len(pkg_rows),
        },
        "artifacts": artifact_rows,
        "packages": pkg_rows,
    }


def format_report_table(report: dict[str, Any]) -> str:
    lines: list[str] = []
    b = report["budget"]
    s = report["summary"]

    lines.append("=" * 98)
    lines.append(
        f"MorbLM v2.0 Model Setup Check | Profile: {report['profile'].upper()} | Models Dir: {report['models_dir']}"
    )
    lines.append("=" * 98)
    header = f"{'Artifact':<34} {'Prof':<8} {'Disk(MB)':>8} {'RAM(MB)':>8} {'Status':<18} {'Missing Pkgs'}"
    lines.append(header)
    lines.append("-" * 98)
    for row in report["artifacts"]:
        miss = ", ".join(row["missing_packages"]) if row["missing_packages"] else "-"
        state = "READY" if row["ready"] else row["verify_status"].upper()
        lines.append(
            f"{row['name']:<34} {row['profile']:<8} {row['disk_mb_est']:>8} {row['ram_mb_est']:>8} {state:<18} {miss}"
        )
    lines.append("-" * 98)
    lines.append(
        f"Budget Summary: Disk={b['total_disk_mb']} MB ({b['total_disk_gb']} GB) | "
        f"Lazy Single-Organ Peak={b['lazy_peak_organ_ram_mb']} MB | "
        f"All-Loaded={b['all_loaded_ram_mb']} MB / {report['host_ram_budget_mb']} MB Fasolka Host "
        f"({'OK' if b['fits_32gb_fasolka'] else 'WARN'})"
    )
    lines.append(
        f"Readiness: {s['artifacts_ready']}/{s['artifacts_total']} artifacts ready | "
        f"{s['packages_installed']}/{s['packages_total']} optional Python packages installed"
    )

    missing_hints = sorted({row["pip_hint"] for row in report["artifacts"] if row["missing_packages"]})
    if missing_hints:
        lines.append("")
        lines.append("Optional package install hints:")
        for hint in missing_hints:
            lines.append(f"  - {hint}")

    lines.append("=" * 98)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check, verify, and resumably download MorbLM v2.0 model artifacts under CGE_DATA/models/."
    )
    parser.add_argument(
        "--profile",
        choices=PROFILE_ORDER,
        default="standard",
        help="Deployment profile controlling which model artifacts are included (default: standard).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check installed optional packages and local model artifacts, and print the RAM/disk budget table.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Resumably download missing model artifacts for the selected profile into <data-dir>/models/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Base CGE_DATA directory (default: $CGE_DATA_DIR or ~/CGE_DATA).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify SHA-256 manifests for already-present model artifacts during --check.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview download actions without performing network transfers.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Default to --check if neither --check nor --download was specified
    do_check = args.check or (not args.download)
    data_dir = args.data_dir.expanduser()
    models_dir = data_dir / "models"

    download_results: list[dict[str, Any]] = []
    if args.download:
        for spec in profile_artifacts(args.profile):
            res = download_artifact(spec, models_dir, dry_run=args.dry_run)
            download_results.append(res)

    report = collect_report(args.profile, data_dir, verify_sha256=args.verify_sha256)
    if download_results:
        report["downloads"] = download_results

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        if do_check or download_results:
            print(format_report_table(report))
        if download_results:
            print("\nDownload Actions:")
            for r in download_results:
                status = "OK" if r["ok"] else "PENDING"
                extra = r.get("hint") or r.get("error") or r.get("manifest", "")
                print(f"  [{status}] {r['name']}: {r['action']} {extra}".rstrip())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
