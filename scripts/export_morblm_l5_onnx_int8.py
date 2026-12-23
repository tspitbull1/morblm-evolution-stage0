#!/usr/bin/env python3
"""
Exports frozen MorbLM_v0.4b_sft layer_5 last-token representation to ONNX FP32 & INT8,
verifies cosine similarity against PyTorch FP32, and benchmarks CPU latency (<10 ms target).
"""

import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_mem10_blind_benchmark import build_blind_suite


class MorbLML5Extractor(nn.Module):
    """Wraps MorbLM so ONNX export returns only blocks[layer_idx][:, -1, :] (prunes lm_head)."""
    def __init__(self, model: nn.Module, layer_idx: int = 5):
        super().__init__()
        self.model = model
        self.layer_idx = layer_idx
        self._captured = None
        self.model.blocks[self.layer_idx].register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self._captured = h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._captured = None
        _ = self.model(input_ids)
        return self._captured[:, -1, :].float()


def summarize(lats_ms: list[float]) -> dict:
    s = sorted(lats_ms)
    mean_ms = statistics.mean(s)
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(s[len(s) // 2], 3),
        "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 3),
        "qps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def main() -> None:
    import os
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    t0 = time.time()
    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))
    out_dir = data_dir / "validated_models"
    morb_p = out_dir / "MorbLM_v0.4b_sft.pt"
    fp32_onnx = out_dir / "MorbLM_v0.4b_L5_fp32.onnx"
    int8_onnx = out_dir / "MorbLM_v0.4b_L5_int8.onnx"

    model, cfg, tok, *_ = load_guppy(str(morb_p))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    extractor = MorbLML5Extractor(model, layer_idx=5).eval()
    dummy = torch.randint(0, 100, (1, 32), dtype=torch.long)

    print("Exporting ONNX FP32 (pruning lm_head)...", flush=True)
    torch.onnx.export(
        extractor,
        (dummy,),
        str(fp32_onnx),
        input_names=["input_ids"],
        output_names=["l5_last"],
        dynamic_axes={"input_ids": {1: "seq_len"}},
        opset_version=17,
        do_constant_folding=True,
    )

    print("Quantizing to ONNX INT8...", flush=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QInt8,
    )

    # Setup ONNX Runtime sessions (CPU optimized)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    # Benchmark on 60 blind MEM-10 prompts
    suite = build_blind_suite(n_per_cat=15, seed=202699)
    encoded = [tok.encode(format_chatml(it["user_msg"])).ids[-cfg.max_seq_len:] for it in suite]

    # Warmup
    w_pt = torch.tensor([encoded[0]], dtype=torch.long)
    w_np = np.array([encoded[0]], dtype=np.int64)
    with torch.no_grad():
        _ = extractor(w_pt)
    _ = sess_fp32.run(None, {"input_ids": w_np})
    _ = sess_int8.run(None, {"input_ids": w_np})

    pt_lats, fp32_lats, int8_lats = [], [], []
    cos_fp32, cos_int8 = [], []

    with torch.no_grad():
        for ids in encoded:
            x_pt = torch.tensor([ids], dtype=torch.long)
            x_np = np.array([ids], dtype=np.int64)

            ts = time.perf_counter()
            y_pt = extractor(x_pt)
            pt_lats.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            y_f32 = torch.from_numpy(sess_fp32.run(None, {"input_ids": x_np})[0])
            fp32_lats.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            y_i8 = torch.from_numpy(sess_int8.run(None, {"input_ids": x_np})[0])
            int8_lats.append((time.perf_counter() - ts) * 1000.0)

            cos_fp32.append(float(F.cosine_similarity(y_pt, y_f32, dim=-1).item()))
            cos_int8.append(float(F.cosine_similarity(y_pt, y_i8, dim=-1).item()))

    b_pt = summarize(pt_lats)
    b_f32 = {**summarize(fp32_lats), "cosine_vs_pt": round(statistics.mean(cos_fp32), 5), "size_mb": round(fp32_onnx.stat().st_size / 1e6, 2)}
    b_i8 = {**summarize(int8_lats), "cosine_vs_pt": round(statistics.mean(cos_int8), 5), "size_mb": round(int8_onnx.stat().st_size / 1e6, 2)}

    speedup_i8 = round(b_pt["mean_ms"] / max(b_i8["mean_ms"], 1e-6), 2)
    repo_ver = (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
    report = {
        "repo_version": repo_ver,
        "experiment": "MorbLM v1.0 L5 ONNX INT8 Acceleration Benchmark",
        "n_prompts": len(encoded),
        "pytorch_fp32_l5": b_pt,
        "onnx_fp32_l5": b_f32,
        "onnx_int8_l5": b_i8,
        "speedup_int8_vs_pt_x": speedup_i8,
        "target_lt_10ms_met": b_i8["mean_ms"] < 10.0,
        "onnx_int8_path": str(int8_onnx),
        "wall_sec": round(time.time() - t0, 2),
    }

    out = Path("reports/morblm_l5_onnx_int8_benchmark.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "pytorch_fp32_ms": b_pt["mean_ms"],
        "onnx_fp32_ms": b_f32["mean_ms"],
        "onnx_int8_ms": b_i8["mean_ms"],
        "speedup_x": speedup_i8,
        "int8_cosine_vs_pt": b_i8["cosine_vs_pt"],
        "int8_size_mb": b_i8["size_mb"],
        "target_lt_10ms_met": report["target_lt_10ms_met"],
    }, indent=2))


if __name__ == "__main__":
    main()
