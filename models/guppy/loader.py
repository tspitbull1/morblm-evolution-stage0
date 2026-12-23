import os
import sys
import time
from pathlib import Path
import torch
from tokenizers import Tokenizer

GUPPY_ROOT = Path(os.environ.get("GUPPY_ROOT", str(Path.home() / "guppylm")))


def _import_guppy_classes():
    """Loads GuppyConfig/GuppyLM from ~/guppylm if available, else falls back to built-in models.guppy.model."""
    if GUPPY_ROOT.exists():
        if str(GUPPY_ROOT) not in sys.path:
            sys.path.insert(0, str(GUPPY_ROOT))
        try:
            from guppylm.model import GuppyConfig, GuppyLM
            return GuppyConfig, GuppyLM
        except ImportError:
            pass
    from models.guppy.model import GuppyConfig, GuppyLM
    return GuppyConfig, GuppyLM


def format_chatml(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def load_guppy(ckpt_path: str | Path | None = None, tokenizer_path: str | Path | None = None):
    GuppyConfig, GuppyLM = _import_guppy_classes()

    weight_path = Path(ckpt_path) if ckpt_path else (GUPPY_ROOT / "checkpoints" / "best_model.pt")
    if not weight_path.exists():
        raise FileNotFoundError(f"Чекпоінт не знайдено: {weight_path}")

    ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    config = GuppyConfig(**ckpt["config"])
    model = GuppyLM(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data_dir = Path(os.environ.get("CGE_DATA_DIR", str(Path.home() / "CGE_DATA")))
    tok_candidates = []
    if tokenizer_path is not None:
        tok_candidates.append(Path(tokenizer_path))
    tok_candidates.extend([
        GUPPY_ROOT / "data" / "tokenizer.json",
        GUPPY_ROOT / "docs" / "tokenizer.json",
        weight_path.parent / "tokenizer.json",
        data_dir / "tokenizer.json",
    ])
    tok_path = next((p for p in tok_candidates if p.exists()), None)
    if tok_path is None:
        raise FileNotFoundError("Файл tokenizer.json не знайдено в ~/guppylm або біля чекпоінта")

    tokenizer = Tokenizer.from_file(str(tok_path))
    return model, config, tokenizer, weight_path


def generate_reply(model, config, tokenizer, prompt: str, max_new_tokens: int = 40) -> dict:
    chat_prompt = format_chatml(prompt)
    encoded = tokenizer.encode(chat_prompt)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    max_prompt = max(1, config.max_seq_len - max(0, max_new_tokens))
    ids = ids[-max_prompt:]
    x = torch.tensor([ids], dtype=torch.long)

    im_end_id = tokenizer.token_to_id("<|im_end|>")
    stop_ids = {config.eos_id}
    if im_end_id is not None:
        stop_ids.add(im_end_id)

    t0 = time.perf_counter()
    generated: list[int] = []
    use_kv = bool(getattr(model, "supports_kv_cache", False))
    with torch.inference_mode():
        if use_kv:
            past_kv = None
            cur_in = x
            total_len = x.size(1)
            for _ in range(max_new_tokens):
                if total_len >= config.max_seq_len:
                    break
                logits, past_kv = model(cur_in, past_key_values=past_kv, use_cache=True)
                tok_val = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                if tok_val in stop_ids:
                    break
                generated.append(tok_val)
                cur_in = torch.tensor([[tok_val]], dtype=torch.long)
                total_len += 1
        else:
            # Pre-allocate fixed buffer to avoid O(N) torch.cat reallocations per decoding step
            buf = torch.empty((1, min(config.max_seq_len, x.size(1) + max_new_tokens)), dtype=torch.long)
            cur_len = x.size(1)
            buf[0, :cur_len] = x[0]
            for _ in range(max_new_tokens):
                if cur_len >= config.max_seq_len:
                    break
                logits = model(buf[:, :cur_len])
                if isinstance(logits, tuple):
                    logits = logits[0]
                tok_val = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                if tok_val in stop_ids:
                    break
                generated.append(tok_val)
                buf[0, cur_len] = tok_val
                cur_len += 1

    dt = time.perf_counter() - t0
    text = tokenizer.decode(generated).replace("<|im_end|>", "").strip()
    return {
        "text": text,
        "in_tokens": len(ids),
        "out_tokens": len(generated),
        "elapsed_sec": dt,
        "tok_per_sec": (len(generated) / dt) if dt > 0 else 0.0,
    }
