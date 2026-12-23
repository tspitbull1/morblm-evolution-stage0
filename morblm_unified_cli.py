#!/usr/bin/env python3
"""
MorbLM Runtime v1.0 Unified CLI (CGE Studio, CPU-first; version read from VERSION)
- Frozen Backbone: MorbLM_v0.4b_sft (10.3M, 0% base weights modified, SHA-256 verified)
- Stage 13 iWSP Organs: IWS-01 (eq), IWS-02 (max/delta), IWS-03 (add/sub), IWS-08 (MEM-10)
- Stage 14.4 Compiled Organ: 10-neuron ABSTAIN detector + Unsupervised Socket (SHA-256 verified)
- Stage 15b JEPA-inspired Contrastive View Adapter (384->64, SHA-256 verified)
- Real autoregressive generative fallback for open-ended queries
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from models.guppy.loader import format_chatml, load_guppy
from scripts.run_iws07_text_bottleneck import SPECS, reconstruct_from_spec
from scripts.run_iws08_mem10_hybrid import iws01_equal, iws02_max_delta, solve_mem10_item
from scripts.run_stage14_2_feature_to_organ import ExtractedFeatureOrgan


def _repo_version() -> str:
    vf = ROOT / "VERSION"
    return vf.read_text(encoding="utf-8").strip() if vf.exists() else "unknown"


def _default_data_dir() -> Path:
    return Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensors_sha256(state_dict: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        h.update(k.encode("utf-8"))
        h.update(state_dict[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class MorbLMv1Runtime:
    """Unified CPU-first runtime for MorbLM Runtime v1.0 with full SHA-256 integrity verification."""

    _STRICT_ARITH_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-])\s*(-?\d+(?:\.\d+)?)\s*=?\s*$")
    _STRICT_CMP_RE = re.compile(
        r"^\s*(?:max|delta|порівняй)\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*$", re.I
    )
    _KEY_RE = r"[A-Za-zА-Яа-яІіЇїЄє0-9_]+\.[A-Za-zА-Яа-яІіЇїЄє0-9_]+"
    _STRICT_MEM10_FACT_LINE_RE = re.compile(rf"{_KEY_RE}\s*=\s*[^\s;\n]+")
    _STRICT_MEM10_TRANSITION_RE = re.compile(
        rf"{_KEY_RE}\s+змінився з\s+[^\s;\n]+\s+на\s+[^\s;\n]+\s+о\s+\d{{4}}-\d{{2}}-\d{{2}}T\d{{2}}:\d{{2}}:\d{{2}}"
    )
    _STRICT_MEM10_QUESTION_KEY_RE = re.compile(_KEY_RE)
    _STRICT_MEM10_SPLIT_RE = re.compile(r"[;\n]+")

    def __init__(
        self,
        model_path: str | Path | None = None,
        bundle_path: str | Path | None = None,
        onnx_l5_path: str | Path | None = None,
        adv_adapter_path: str | Path | None = None,
        lazy_backbone: bool = True,
        verify_integrity: bool = True,
        l5_cache_size: int = 64,
    ):
        data_dir = _default_data_dir()
        self.data_dir = data_dir
        self.model_path = Path(model_path) if model_path else data_dir / "validated_models/MorbLM_v0.4b_sft.pt"
        self.bundle_path = Path(bundle_path) if bundle_path else data_dir / "validated_models/MorbLM_v1_0_bundle.pt"
        self.onnx_l5_path = Path(onnx_l5_path) if onnx_l5_path else data_dir / "validated_models/MorbLM_v0.4b_L5_int8.onnx"
        self.adv_adapter_path = (
            Path(adv_adapter_path) if adv_adapter_path else data_dir / "validated_models/MorbLM_stage17_3_adv_adapter.pt"
        )
        self.verify_integrity = verify_integrity

        # Stage 13 iWSP organs (reconstructed deterministically from text specs)
        self.eq_net = reconstruct_from_spec("iws01_equality", SPECS["iws01_equality"])
        self.arith_net = reconstruct_from_spec("iws02_max_delta", SPECS["iws02_max_delta"])
        self.addsub_net = reconstruct_from_spec("iws03_add_sub", SPECS["iws03_add_sub"])
        self.eq_net.eval()
        self.arith_net.eval()
        self.addsub_net.eval()

        self._backbone_loaded = False
        self.model = None
        self.cfg = None
        self.tok = None
        self.layer_idx = 5
        self.abstain_organ = None
        self.socket = None
        self.view_adapter = None
        self.ort_session = None
        self.bundle_verified = False
        self.backbone_verified = False
        self.onnx_verified = False
        self.manifest_verified = False
        self._l5_cache_size = max(0, int(l5_cache_size))
        self._l5_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        if not lazy_backbone:
            self._ensure_backbone()

    @classmethod
    def is_valid_mem10_schema(cls, text: str) -> bool:
        q = (text or "").strip()
        if "Факти:" not in q or "Питання:" not in q:
            return False
        after_facts = q.split("Факти:", 1)[1]
        if "Питання:" not in after_facts:
            return False
        facts_block, q_block = after_facts.split("Питання:", 1)
        clauses = [c.strip().lstrip("-").strip() for c in cls._STRICT_MEM10_SPLIT_RE.split(facts_block) if c.strip()]
        if not clauses:
            return False
        if not all(
            cls._STRICT_MEM10_FACT_LINE_RE.search(c) or cls._STRICT_MEM10_TRANSITION_RE.search(c)
            for c in clauses
        ):
            return False
        return bool(cls._STRICT_MEM10_QUESTION_KEY_RE.search(q_block.strip()))

    def _verify_bundle(self, b: dict) -> None:
        m = b.get("manifest")
        if not m:
            raise ValueError("Runtime bundle is missing SHA-256 manifest (rebuild via build_morblm_v1_bundle.py)")

        # 1. Verify frozen backbone file SHA-256 against manifest
        if not self.model_path.exists():
            raise FileNotFoundError(f"Backbone file not found: {self.model_path}")
        got_backbone = _file_sha256(self.model_path)
        exp_backbone = m.get("backbone_sha256")
        if not exp_backbone or got_backbone != exp_backbone:
            raise ValueError(f"Backbone SHA-256 mismatch: {got_backbone} != {exp_backbone}")
        self.backbone_verified = True

        # 2. Verify all bundle tensor & spec hashes
        sae_slice = {"b_dec": b["sae_b_dec"], "w_rows": b["sae_w_rows"], "b_rows": b["sae_b_rows"]}
        checks = [
            ("sae_slice", _tensors_sha256(sae_slice), m["sae_slice_sha256"]),
            ("socket", _tensors_sha256(b["socket_morb_state"]), m["socket_sha256"]),
            ("view_adapter", _tensors_sha256(b["view_adapter_state"]), m["view_adapter_sha256"]),
            ("stage14_4_spec", hashlib.sha256(b["stage14_4_spec"].encode("utf-8")).hexdigest(), m["stage14_4_spec_sha256"]),
        ]
        for name, got, expected in checks:
            if got != expected:
                raise ValueError(f"Bundle integrity check failed for {name}: {got} != {expected}")
        self.bundle_verified = True

    def _load_verified_external_manifest(self) -> dict[str, str]:
        """Verifies Ed25519 signature of artifacts_manifest.json (fail-closed) and returns artifacts_sha256 map."""
        ext_p = ROOT / "artifacts_manifest.json"
        sig_p = ROOT / "artifacts_manifest.json.sig"
        pub_p = ROOT / "artifacts_manifest.pub"
        if not ext_p.exists():
            raise FileNotFoundError(f"Fail-closed: external manifest missing: {ext_p}")
        raw_bytes = ext_p.read_bytes()
        if sig_p.exists() and pub_p.exists():
            import base64
            from cryptography.hazmat.primitives import serialization
            pub = serialization.load_pem_public_key(pub_p.read_bytes())
            pub.verify(base64.b64decode(sig_p.read_text(encoding="utf-8").strip()), raw_bytes)
        else:
            raise FileNotFoundError("Fail-closed: Ed25519 signature or public key missing for artifacts_manifest.json")
        self.manifest_verified = True
        return json.loads(raw_bytes.decode("utf-8")).get("artifacts_sha256", {})

    def verify_artifact_sha256(self, key: str, fpath: Path) -> bool:
        """Verifies an individual artifact file against the Ed25519-signed external manifest before deserialization."""
        ext = self._load_verified_external_manifest()
        expected = ext.get(key)
        if not expected:
            raise ValueError(f"External manifest has no pinned SHA-256 for artifact key: {key}")
        if not fpath.exists():
            raise FileNotFoundError(f"Artifact file not found: {fpath}")
        got = _file_sha256(fpath)
        if got != expected:
            raise ValueError(f"External manifest {key} SHA-256 mismatch: {got} != {expected}")
        return True

    def verify_integrity_only(self) -> dict:
        """Runs fail-closed Ed25519 + SHA-256 verification of backbone + bundle without loading full model weights."""
        try:
            self._verify_external_manifest()
            if not self.bundle_path.exists():
                return {
                    "ok": False,
                    "manifest_verified_ed25519": self.manifest_verified,
                    "error": f"bundle_not_found: {self.bundle_path}",
                }
            b = torch.load(str(self.bundle_path), map_location="cpu", weights_only=False)
            self._verify_bundle(b)
            return {
                "ok": True,
                "manifest_verified_ed25519": self.manifest_verified,
                "backbone_verified_sha256": self.backbone_verified,
                "bundle_verified_sha256": self.bundle_verified,
            }
        except Exception as e:
            return {"ok": False, "manifest_verified_ed25519": self.manifest_verified, "error": str(e)}

    def _verify_external_manifest(self) -> None:
        ext = self._load_verified_external_manifest()
        base_data = getattr(self, "data_dir", self.model_path.parent.parent)
        onnx_path = getattr(self, "onnx_l5_path", base_data / "validated_models/MorbLM_v0.4b_L5_int8.onnx")
        adv_path = getattr(self, "adv_adapter_path", base_data / "validated_models/MorbLM_stage17_3_adv_adapter.pt")
        checks = [
            ("backbone", self.model_path, True),
            ("bundle", self.bundle_path, True),
            ("onnx_l5", onnx_path, False),
            ("stage17_3_adv_adapter", adv_path, False),
        ]
        for key, fpath, required in checks:
            expected = ext.get(key)
            if not expected:
                continue
            if not fpath.exists():
                if required:
                    raise FileNotFoundError(f"Fail-closed: required artifact missing: {fpath}")
                continue
            got = _file_sha256(fpath)
            if got != expected:
                raise ValueError(f"External manifest {key} SHA-256 mismatch: {got} != {expected}")
            if key == "backbone":
                self.backbone_verified = True
            elif key == "bundle":
                self.bundle_verified = True

    def _ensure_backbone(self) -> None:
        if self._backbone_loaded:
            return
        if self.verify_integrity:
            self._verify_external_manifest()
        self.model, self.cfg, self.tok, *_ = load_guppy(str(self.model_path))
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        manifest = {}
        if self.bundle_path.exists():
            b = torch.load(str(self.bundle_path), map_location="cpu", weights_only=False)
            manifest = b.get("manifest", {})
            if self.verify_integrity:
                self._verify_bundle(b)
            self.layer_idx = int(b["layer"])
            spec = json.loads(b["stage14_4_spec"])

            organ = ExtractedFeatureOrgan(b["sae_b_dec"], b["sae_w_rows"], b["sae_b_rows"])
            with torch.no_grad():
                organ.head.weight.copy_(torch.tensor([spec["head_weight"]], dtype=torch.float32))
                organ.head.bias.copy_(torch.tensor([spec["head_bias"]], dtype=torch.float32))
            organ.eval()
            self.abstain_organ = organ

            sock = nn.Linear(b["d_model"], b["d_model"])
            sock.load_state_dict(b["socket_morb_state"])
            sock.eval()
            self.socket = sock

            va = nn.Linear(b["d_model"], 64)
            va.load_state_dict(b["view_adapter_state"])
            va.eval()
            self.view_adapter = va

        # Only load ONNX L5 if its SHA-256 is explicitly pinned & verified in manifest
        exp_onnx = manifest.get("onnx_l5_sha256")
        if self.onnx_l5_path.exists() and exp_onnx and _file_sha256(self.onnx_l5_path) == exp_onnx:
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = 4
                self.ort_session = ort.InferenceSession(
                    str(self.onnx_l5_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.onnx_verified = True
            except Exception:
                self.ort_session = None

        self._l5_cache.clear()
        self._backbone_loaded = True

    def clear_l5_cache(self) -> None:
        self._l5_cache.clear()

    def _extract_l5(self, text: str, use_cache: bool = True) -> torch.Tensor:
        self._ensure_backbone()
        if use_cache and self._l5_cache_size > 0 and text in self._l5_cache:
            self._l5_cache.move_to_end(text)
            return self._l5_cache[text]

        ids = self.tok.encode(format_chatml(text)).ids[-self.cfg.max_seq_len:]
        if self.ort_session is not None:
            import numpy as np
            out = self.ort_session.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0]
            res = torch.from_numpy(out)
        else:
            rep = []

            def hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                rep.append(h[:, -1, :].detach().float().cpu())

            h_reg = self.model.blocks[self.layer_idx].register_forward_hook(hook)
            try:
                with torch.inference_mode():
                    self.model(torch.tensor([ids], dtype=torch.long))
            finally:
                h_reg.remove()
            res = rep[0]

        if use_cache and self._l5_cache_size > 0:
            self._l5_cache[text] = res
            if len(self._l5_cache) > self._l5_cache_size:
                self._l5_cache.popitem(last=False)
        return res

    def generate_fallback(self, text: str, max_new_tokens: int = 24) -> str:
        """Real autoregressive greedy fallback on frozen MorbLM_v0.4b_sft (with KV-cache when supported)."""
        self._ensure_backbone()
        ids = self.tok.encode(format_chatml(text)).ids[-self.cfg.max_seq_len:]
        x = torch.tensor([ids], dtype=torch.long)
        gen_ids: list[int] = []
        stop_ids: set[int] = set()
        im_end_id = self.tok.token_to_id("<|im_end|>")
        if im_end_id is not None:
            stop_ids.add(im_end_id)
        cfg_eos = getattr(self.cfg, "eos_id", None)
        if cfg_eos is not None:
            stop_ids.add(int(cfg_eos))

        use_kv = bool(getattr(self.model, "supports_kv_cache", False))
        with torch.inference_mode():
            if use_kv and (len(ids) + max_new_tokens <= self.cfg.max_seq_len):
                past_kv = None
                cur_in = x
                for _ in range(max_new_tokens):
                    logits, past_kv = self.model(cur_in, past_key_values=past_kv, use_cache=True)
                    nxt = int(logits[:, -1, :].argmax(dim=-1).item())
                    if nxt in stop_ids:
                        break
                    gen_ids.append(nxt)
                    cur_in = torch.tensor([[nxt]], dtype=torch.long)
            else:
                buf = torch.empty((1, len(ids) + max_new_tokens), dtype=torch.long)
                cur_len = len(ids)
                buf[0, :cur_len] = x[0]
                for _ in range(max_new_tokens):
                    start = max(0, cur_len - self.cfg.max_seq_len)
                    out = self.model(buf[:, start:cur_len])
                    logits = out[0] if isinstance(out, tuple) else out
                    nxt = int(logits[:, -1, :].argmax(dim=-1).item())
                    if nxt in stop_ids:
                        break
                    gen_ids.append(nxt)
                    buf[0, cur_len] = nxt
                    cur_len += 1
        return self.tok.decode(gen_ids).strip()

    def abstain_probability(self, text: str) -> float:
        h = self._extract_l5(text)
        if self.abstain_organ is None or self.socket is None:
            return -1.0
        with torch.inference_mode():
            logit = self.abstain_organ(self.socket(h))
            return round(float(torch.sigmoid(logit).item()), 4)

    def compare_views(self, text_a: str, text_b: str) -> dict:
        if self.view_adapter is None and not self.bundle_path.exists():
            return {"error": "view_adapter_unavailable", "verdict": "UNAVAILABLE"}
        self._ensure_backbone()
        if self.view_adapter is None:
            return {"error": "view_adapter_unavailable", "verdict": "UNAVAILABLE"}
        ha = self._extract_l5(text_a)
        hb = self._extract_l5(text_b)
        with torch.inference_mode():
            raw_cos = float(F.cosine_similarity(ha, hb, dim=-1).item())
            za = F.normalize(self.view_adapter(ha), dim=-1)
            zb = F.normalize(self.view_adapter(hb), dim=-1)
            jepa_cos = float((za * zb).sum(dim=-1).item())
        verdict = "EQUIVALENT (Good-view)" if jepa_cos >= 0.5 else "DIFFERENT_OR_UNRELATED (Use Stage 17.3 hybrid check for contradiction)"
        return {
            "raw_l5_cosine": round(raw_cos, 4),
            "stage15b_adapter_cosine": round(jepa_cos, 4),
            "verdict": verdict,
        }

    def _eval_addsub(self, a: float, b: float, op: str) -> float:
        with torch.inference_mode():
            use_fp64 = (abs(a) + abs(b) > 8_000_000.0 or not a.is_integer() or not b.is_integer())
            if use_fp64:
                x = torch.tensor([[a, b]], dtype=torch.float64)
                out = F.linear(x, self.addsub_net.fc.weight.double(), self.addsub_net.fc.bias.double())[0]
            else:
                out = self.addsub_net(torch.tensor([[a, b]], dtype=torch.float32))[0]
            return float(out[0].item() if op == "+" else out[1].item())

    def route_and_answer(
        self,
        query: str,
        with_abstain_audit: bool = False,
        max_new_tokens: int = 24,
        abstain_threshold: float = 0.75,
    ) -> dict:
        t0 = time.perf_counter()
        q = query.strip()

        # 1. Strict structured MEM-10 facts -> IWS-08 solver
        if self.is_valid_mem10_schema(q):
            ans = solve_mem10_item(q, self.eq_net, self.arith_net)
            res = {"route": "iws08_mem10", "answer": ans}
            if with_abstain_audit:
                res["stage14_4_abstain_prob"] = self.abstain_probability(q)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return res

        # 2. Strict pure arithmetic / comparison micro-queries -> IWS-01/02/03
        m_add = self._STRICT_ARITH_RE.match(q)
        if m_add:
            a, op, b = float(m_add.group(1)), m_add.group(2), float(m_add.group(3))
            if abs(a) <= 1e7 and abs(b) <= 1e7:
                val = self._eval_addsub(a, b, op)
                return {
                    "route": "iws03_add_sub",
                    "answer": str(int(round(val)) if abs(val - round(val)) < 1e-6 else round(val, 4)),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        m_cmp = self._STRICT_CMP_RE.match(q)
        if m_cmp:
            a, b = float(m_cmp.group(1)), float(m_cmp.group(2))
            if abs(a) <= 1e7 and abs(b) <= 1e7:
                max_val, delta_val = iws02_max_delta(self.arith_net, a, b)
                eq = iws01_equal(self.eq_net, a, b)
                return {
                    "route": "iws01_02_cmp",
                    "answer": f"max={round(max_val, 4)}, delta={round(delta_val, 4)}, equal={eq}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 3. Stage 14.4 ABSTAIN gate + real autoregressive generative fallback
        prob = self.abstain_probability(q)
        if prob >= abstain_threshold:
            return {
                "route": "stage14_4_abstain_gate",
                "stage14_4_abstain_prob": prob,
                "answer": "ABSTAIN (insufficient structured evidence)",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        gen_text = self.generate_fallback(q, max_new_tokens=max_new_tokens)
        return {
            "route": "backbone_generative_fallback",
            "stage14_4_abstain_prob": prob,
            "answer": gen_text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def info(self, run_verify: bool = True) -> dict:
        verify_err = None
        if run_verify and self.verify_integrity and not self.bundle_verified:
            vres = self.verify_integrity_only()
            if not vres.get("ok"):
                verify_err = vres.get("error")
        eq_p = sum(p.numel() for p in self.eq_net.parameters())
        ar_p = sum(p.numel() for p in self.arith_net.parameters())
        as_p = sum(p.numel() for p in self.addsub_net.parameters())
        bundle_kb = round(self.bundle_path.stat().st_size / 1024.0, 2) if self.bundle_path.exists() else 0.0
        model_kb = round(self.model_path.stat().st_size / 1024.0, 2) if self.model_path.exists() else 0.0
        res = {
            "repo_version": _repo_version(),
            "runtime_version": "MorbLM Runtime v1.0",
            "backbone_version": "MorbLM v0.4b_sft (frozen, 0% modified)",
            "backbone_size_kb": model_kb,
            "bundle_size_kb": bundle_kb,
            "bundle_overhead_pct": round((bundle_kb / max(model_kb, 1e-6)) * 100.0, 2),
            "iwsp_organs_exact_params": {
                "iws01_equality": eq_p,
                "iws02_max_delta": ar_p,
                "iws03_add_sub": as_p,
                "total_iwsp_params": eq_p + ar_p + as_p,
            },
            "bundle_loaded": self.bundle_path.exists(),
            "manifest_verified_ed25519": self.manifest_verified,
            "backbone_verified_sha256": self.backbone_verified,
            "bundle_verified_sha256": self.bundle_verified,
            "onnx_int8_l5_verified": self.onnx_verified,
        }
        if verify_err:
            res["integrity_error"] = verify_err
        return res


def main() -> None:
    parser = argparse.ArgumentParser(description=f"MorbLM Runtime v2.0 Unified CLI ({_repo_version()})")
    parser.add_argument("--model", type=str, default=None, help="Path to frozen MorbLM backbone .pt")
    parser.add_argument("--bundle", type=str, default=None, help="Path to MorbLM v1.0 bundle .pt")
    parser.add_argument("--info", action="store_true", help="Show MorbLM Runtime v1.0 passport & verify SHA-256")
    parser.add_argument("--v2-info", action="store_true", help="Show full MorbLM Runtime v2.0 status (plugins, Tier-1 LLM, caches)")
    parser.add_argument("--query", type=str, help="Run a single query through MorbLM Runtime")
    parser.add_argument("--tier1-llm", action="store_true", help="Enable Tier-1 Lapa/MamayLM/Qwen grounded fusion if local server is running")
    parser.add_argument("--abstain-audit", action="store_true", help="Attach Stage 14.4 ABSTAIN probability")
    parser.add_argument("--compare-views", nargs=2, metavar=("TEXT_A", "TEXT_B"), help="Compare two texts via Stage 15b adapter")
    # v2.0 multimodal, document, Ukrainian & ZSU Statutes commands
    parser.add_argument("--zsu", type=str, help="Query offline ZSU Statutes KB (e.g. 'ст. 11 СВС' or situational question)")
    parser.add_argument("--zsu-statute", type=str, default=None, help="Optional filter for --zsu (SVS|DS|SGVS|SS)")
    parser.add_argument("--doc-read", type=str, help="Read and inspect PDF/DOCX/XLSX/MD/TXT/HTML/JSON document")
    parser.add_argument("--doc-search", nargs=2, metavar=("PATH", "QUERY"), help="Index file/dir and run grounded evidence search")
    parser.add_argument("--image-analyze", type=str, help="Analyze image quality, EXIF/GPS OPSEC, dominant colors & dHash")
    parser.add_argument("--image-strip-exif", nargs=2, metavar=("SRC", "DST"), help="Strip EXIF/GPS metadata safely from image")
    parser.add_argument("--video-analyze", type=str, help="Extract scene keyframes and build searchable video timeline")
    parser.add_argument("--translate", nargs="+", metavar="TEXT", help="Offline glossary-protected translation (use --tgt-lang)")
    parser.add_argument("--src-lang", type=str, default="auto", help="Source language code for --translate (default: auto)")
    parser.add_argument("--tgt-lang", type=str, default="uk", help="Target language code for --translate (default: uk)")
    parser.add_argument("--proofread", type=str, help="Proofread and normalize Ukrainian text")
    args = parser.parse_args()

    if args.info:
        rt = MorbLMv1Runtime(model_path=args.model, bundle_path=args.bundle, lazy_backbone=True)
        print(json.dumps(rt.info(run_verify=True), indent=2, ensure_ascii=False))
        return
    if args.compare_views:
        rt = MorbLMv1Runtime(model_path=args.model, bundle_path=args.bundle, lazy_backbone=True)
        print(json.dumps(rt.compare_views(args.compare_views[0], args.compare_views[1]), indent=2, ensure_ascii=False))
        return

    from morblm.runtime_v2 import MorbLMv2Runtime

    rt2 = MorbLMv2Runtime(model_path=args.model, bundle_path=args.bundle, lazy_backbone=True)
    if args.v2_info:
        print(json.dumps(rt2.info(run_verify=True), indent=2, ensure_ascii=False))
        return
    if args.zsu:
        res = rt2.query_zsu_statutes(args.zsu, statute=args.zsu_statute, use_tier1_llm=args.tier1_llm)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    if args.doc_read:
        print(json.dumps(rt2.read_document(args.doc_read), indent=2, ensure_ascii=False))
        return
    if args.doc_search:
        rt2.index_documents(args.doc_search[0])
        print(json.dumps(rt2.search_documents(args.doc_search[1]), indent=2, ensure_ascii=False))
        return
    if args.image_analyze:
        print(json.dumps(rt2.analyze_image(args.image_analyze), indent=2, ensure_ascii=False))
        return
    if args.image_strip_exif:
        print(json.dumps(rt2.strip_image_exif(args.image_strip_exif[0], args.image_strip_exif[1]), indent=2, ensure_ascii=False))
        return
    if args.video_analyze:
        print(json.dumps(rt2.analyze_video(args.video_analyze), indent=2, ensure_ascii=False))
        return
    if args.translate:
        text = " ".join(args.translate)
        print(json.dumps(rt2.translate(text, src_lang=args.src_lang, tgt_lang=args.tgt_lang), indent=2, ensure_ascii=False))
        return
    if args.proofread:
        print(json.dumps(rt2.proofread_ukrainian(args.proofread), indent=2, ensure_ascii=False))
        return
    if args.query:
        print(
            json.dumps(
                rt2.route_and_answer(
                    args.query,
                    with_abstain_audit=args.abstain_audit,
                    use_tier1_llm=args.tier1_llm,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    print("MorbLM Runtime v2.0 Interactive CLI (type 'exit' to quit)")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        print(
            json.dumps(
                rt2.route_and_answer(
                    q,
                    with_abstain_audit=args.abstain_audit,
                    use_tier1_llm=args.tier1_llm,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
