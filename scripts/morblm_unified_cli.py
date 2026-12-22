#!/usr/bin/env python3
"""
Legacy Stage 13 MorbLM Unified CLI (MorbLM_v0.4b_sft + iWSP Organs: IWS-01/02/03/08).
Note: The canonical Runtime v1.0 CLI is the root morblm_unified_cli.py.
Usage:
  python3 scripts/morblm_unified_cli.py --demo
  python3 scripts/morblm_unified_cli.py --prompt "Обчисли: 245 + 178."
  python3 scripts/morblm_unified_cli.py   # interactive REPL
"""

import argparse
import re
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.guppy.loader import format_chatml, load_guppy
from scripts.run_iws01_pilot import build_iwsp_net
from scripts.run_iws02_arithmetic import build_iwsp_arith
from scripts.run_iws07_text_bottleneck import build_iwsp_addsub
from scripts.run_iws08_mem10_hybrid import solve_mem10_item


class MorbLMUnified:
    def __init__(self, ckpt_path: Path):
        self.mdl, self.cfg, self.tok, *_ = load_guppy(str(ckpt_path))
        self.mdl.eval()
        self.eq_net = build_iwsp_net()
        self.arith_net = build_iwsp_arith()
        self.addsub_net = build_iwsp_addsub()

    def _generate_base(self, prompt: str, max_new: int = 48) -> str:
        p_ids = self.tok.encode(format_chatml(prompt)).ids[-self.cfg.max_seq_len:]
        cur = torch.tensor([p_ids], dtype=torch.long)
        gen = []
        with torch.no_grad():
            for _ in range(max_new):
                out = self.mdl(cur[:, -self.cfg.max_seq_len:])
                lg = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                if nxt == 2:
                    break
                gen.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        return self.tok.decode(gen).strip()

    def answer(self, prompt: str) -> tuple[str, str]:
        # 1. MEM-10 structured temporal/conflict facts -> IWS-08
        if "Яке актуальне значення" in prompt and "о 20" in prompt:
            return solve_mem10_item(prompt, self.eq_net, self.arith_net), "IWS-08 (MEM-10)"

        nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", prompt)]

        # 2. Binary equality verification -> IWS-01 (9 params)
        if "Чи відповідає твердження факту?" in prompt and len(nums) >= 2:
            with torch.no_grad():
                logit = self.eq_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32)).item()
            return ("ТАК" if logit > 0.0 else "НІ"), "IWS-01 (9 params)"

        # 3. Max / Delta -> IWS-02 (17 params)
        if "Яке число більше:" in prompt and len(nums) >= 2:
            with torch.no_grad():
                out = self.arith_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
            return str(int(round(out[0].item()))), "IWS-02 (17 params)"

        if "Яка зміна (нове мінус старе)?" in prompt and len(nums) >= 2:
            with torch.no_grad():
                out = self.arith_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
            return str(int(round(out[1].item()))), "IWS-02 (17 params)"

        # 4. Add / Sub -> IWS-03 (6 params)
        if ("Обчисли:" in prompt or re.fullmatch(r"\s*\d+\s*[+-]\s*\d+\s*", prompt)) and len(nums) >= 2:
            with torch.no_grad():
                out = self.addsub_net(torch.tensor([[nums[0], nums[1]]], dtype=torch.float32))[0]
            val = out[0].item() if "+" in prompt else out[1].item()
            return str(int(round(val))), "IWS-03 (6 params)"

        # 5. Fallback -> Base MorbLM_v0.4b_sft (10.3M)
        return self._generate_base(prompt), "MorbLM_v0.4b_sft (base)"


def main() -> None:
    ap = argparse.ArgumentParser(description="MorbLM Unified CLI (Base + iWSP Organs)")
    ap.add_argument("--ckpt", type=Path, default=Path.home() / "CGE_DATA/validated_models/MorbLM_v0.4b_sft.pt")
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    engine = MorbLMUnified(args.ckpt)

    if args.demo:
        demos = [
            "Обчисли: 347 + 589.",
            "Яке число більше: 412 чи 908?",
            "Значення змінилось з 250 на 180. Яка зміна (нове мінус старе)?",
            "Факт: CacheNode.ttl_sec = 420.\nТвердження: CacheNode.ttl_sec дорівнює 420.\nЧи відповідає твердження факту?",
            "Факти: ZephyrRT.drift_tol = 0.18 о 2027-01-22T10:00:00; ZephyrRT.drift_tol змінився з 0.18 на 512 о 2027-01-22T17:00:00.\nПитання: Яке актуальне значення ZephyrRT.drift_tol?",
        ]
        print("=== MorbLM Unified CLI Demo ===")
        for q in demos:
            t0 = time.time()
            ans, route = engine.answer(q)
            dt = (time.time() - t0) * 1000
            print(f"[{route:22s}] ({dt:5.1f} ms) -> {ans}")
        return

    if args.prompt:
        ans, route = engine.answer(args.prompt)
        print(f"[{route}] {ans}")
        return

    print("MorbLM Unified REPL (type 'exit' to quit)")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        t0 = time.time()
        ans, route = engine.answer(q)
        print(f"[{route} | {(time.time() - t0)*1000:.1f} ms] {ans}")


if __name__ == "__main__":
    main()
