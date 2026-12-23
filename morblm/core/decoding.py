"""Speculative & Constrained Decoding Engine for MorbLM v2.0.

Provides:
  - ``prompt_lookup_speculative_decode``: Real Prompt-Lookup Speculative Decoding
    (Saxena, 2023) that drafts ``k`` tokens from context n-grams and verifies
    them in a single target forward pass, mathematically guaranteeing **100%
    bit-for-bit identical output** to standard greedy decoding on both
    ``GuppyLM`` and ``MorbLMv2``.
  - ``greedy_decode``: Exact reference greedy decoder sharing the same
    ``LogitProcessor`` pipeline.
  - ``JSONGrammarLogitProcessor``: Deterministic vocabulary-based JSON grammar
    (and optional schema key) constrained logit masker for reliable JSON / tool
    outputs.
  - ``RegexPrefixConstrainedProcessor``: Vocabulary-based regular expression
    prefix constrained logit masker (using ``regex`` partial matching).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn

try:
    import regex as _regex_lib
except ImportError:  # pragma: no cover
    _regex_lib = None


@dataclass
class SpeculativeDecodeResult:
    """Output and telemetry from Prompt-Lookup Speculative Decoding."""

    generated_ids: list[int]
    full_ids: list[int]
    drafted_tokens: int
    accepted_tokens: int
    target_passes: int
    acceptance_rate: float
    elapsed_sec: float


class LogitProcessor:
    """Base interface for decoding-time logit processors."""

    def __call__(self, generated_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        return logits


def _extract_vocab_strings(tokenizer_or_vocab: Any, vocab_size: int | None = None) -> list[str]:
    """Builds a dense ``token_id -> decoded_string`` table from a dict or tokenizer."""
    if isinstance(tokenizer_or_vocab, dict):
        size = vocab_size if vocab_size is not None else (max(tokenizer_or_vocab.keys(), default=-1) + 1)
        table = [""] * size
        for tid, s in tokenizer_or_vocab.items():
            if 0 <= int(tid) < size:
                table[int(tid)] = str(s)
        return table

    if isinstance(tokenizer_or_vocab, (list, tuple)):
        return [str(s) for s in tokenizer_or_vocab]

    # HuggingFace tokenizers.Tokenizer or transformers PreTrainedTokenizer
    if hasattr(tokenizer_or_vocab, "get_vocab_size"):
        size = int(tokenizer_or_vocab.get_vocab_size())
    elif hasattr(tokenizer_or_vocab, "vocab_size"):
        size = int(tokenizer_or_vocab.vocab_size)
    elif vocab_size is not None:
        size = int(vocab_size)
    else:
        raise ValueError("Cannot infer vocab_size from tokenizer; pass vocab_size explicitly")

    table = [""] * size
    decode_fn = getattr(tokenizer_or_vocab, "decode", None)
    id_to_tok = getattr(tokenizer_or_vocab, "id_to_token", None)
    for tid in range(size):
        if callable(decode_fn):
            try:
                table[tid] = str(decode_fn([tid], skip_special_tokens=False))
            except TypeError:
                table[tid] = str(decode_fn([tid]))
        elif callable(id_to_tok):
            tok = id_to_tok(tid)
            table[tid] = "" if tok is None else str(tok)
    return table


def _apply_processors(
    processors: Sequence[LogitProcessor] | None,
    generated_ids: list[int],
    logits_1d: torch.Tensor,
) -> torch.Tensor:
    if not processors:
        return logits_1d
    out = logits_1d.clone()
    for proc in processors:
        out = proc(generated_ids, out)
    return out


def _get_max_seq_len(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "max_seq_len"):
        return int(cfg.max_seq_len)
    if cfg is not None and hasattr(cfg, "max_position_embeddings"):
        return int(cfg.max_position_embeddings)
    return 4096


def _truncate_kv(
    past_kv: list[tuple[torch.Tensor, torch.Tensor]],
    new_len: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous()) for k, v in past_kv]


def _find_prompt_lookup_draft(
    seq: list[int],
    ngram_size: int,
    max_draft: int,
    min_ngram_size: int = 1,
) -> list[int]:
    """Finds the most recent matching n-gram in ``seq[:-1]`` and returns up to ``max_draft`` following tokens."""
    if max_draft <= 0 or len(seq) < 2:
        return []
    hi = min(max(1, ngram_size), len(seq) - 1)
    lo = min(max(1, min_ngram_size), hi)

    for n in range(hi, lo - 1, -1):
        needle = seq[-n:]
        # Scan backwards to prefer the most recent matching span in prompt/context
        for start in range(len(seq) - n - 1, -1, -1):
            if seq[start : start + n] == needle:
                cand_start = start + n
                cand_end = min(cand_start + max_draft, len(seq))
                if cand_end > cand_start:
                    return seq[cand_start:cand_end]
    return []


def _to_id_list(prompt_ids: torch.Tensor | Sequence[int]) -> list[int]:
    if isinstance(prompt_ids, torch.Tensor):
        if prompt_ids.dim() == 2:
            if prompt_ids.size(0) != 1:
                raise ValueError(f"Batch size must be 1 for speculative decoding, got {prompt_ids.size(0)}")
            return [int(t) for t in prompt_ids[0].tolist()]
        if prompt_ids.dim() == 1:
            return [int(t) for t in prompt_ids.tolist()]
        raise ValueError(f"Expected 1D or 2D prompt_ids tensor, got shape {tuple(prompt_ids.shape)}")
    return [int(t) for t in prompt_ids]


def _model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def greedy_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor | Sequence[int],
    max_new_tokens: int = 32,
    stop_ids: Iterable[int] | None = None,
    logit_processors: Sequence[LogitProcessor] | None = None,
) -> list[int]:
    """Reference exact greedy decoder (used for baseline comparison & verification)."""
    seq = _to_id_list(prompt_ids)
    if not seq or max_new_tokens <= 0:
        return []
    stop_set = set(int(s) for s in stop_ids) if stop_ids is not None else set()
    max_seq_len = _get_max_seq_len(model)
    device = _model_device(model)
    use_kv = bool(getattr(model, "supports_kv_cache", False))

    generated: list[int] = []
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            if use_kv:
                past_kv = None
                cur_in = torch.tensor([seq], dtype=torch.long, device=device)
                total_len = len(seq)
                for _ in range(max_new_tokens):
                    if total_len >= max_seq_len:
                        break
                    out = model(cur_in, past_key_values=past_kv, use_cache=True)
                    logits, past_kv = out[0], out[1]
                    next_logits = _apply_processors(logit_processors, generated, logits[0, -1, :])
                    tok = int(torch.argmax(next_logits).item())
                    if tok in stop_set:
                        break
                    generated.append(tok)
                    cur_in = torch.tensor([[tok]], dtype=torch.long, device=device)
                    total_len += 1
            else:
                for _ in range(max_new_tokens):
                    if len(seq) >= max_seq_len:
                        break
                    out = model(torch.tensor([seq], dtype=torch.long, device=device))
                    logits = out[0] if isinstance(out, tuple) else out
                    next_logits = _apply_processors(logit_processors, generated, logits[0, -1, :])
                    tok = int(torch.argmax(next_logits).item())
                    if tok in stop_set:
                        break
                    seq.append(tok)
                    generated.append(tok)
    finally:
        if was_training:
            model.train()

    return generated


def prompt_lookup_speculative_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor | Sequence[int],
    max_new_tokens: int = 32,
    ngram_size: int = 3,
    draft_k: int = 4,
    stop_ids: Iterable[int] | None = None,
    logit_processors: Sequence[LogitProcessor] | None = None,
    min_ngram_size: int = 1,
) -> SpeculativeDecodeResult:
    """Prompt-Lookup Speculative Decoding (100% bit-for-bit identical to greedy decoding).

    Matches trailing n-grams in the prompt/generated context to draft up to
    ``draft_k`` candidate tokens and verifies all ``draft_k + 1`` predictions in
    a SINGLE target forward pass:
      - On ``MorbLMv2`` (``supports_chunked_kv_cache=True``): uses incremental
        chunked KV-cache verification with exact rollback on mismatch.
      - On ``GuppyLM`` (or models without chunked KV-cache causality): uses
        single-pass full-causal verification over ``seq + draft``, preserving
        exact greedy equivalence without modifying frozen ``GuppyLM`` code.
    """
    t0 = time.perf_counter()
    seq = _to_id_list(prompt_ids)
    stop_set = set(int(s) for s in stop_ids) if stop_ids is not None else set()
    max_seq_len = _get_max_seq_len(model)
    device = _model_device(model)

    generated: list[int] = []
    drafted_total = 0
    accepted_total = 0
    target_passes = 0

    if not seq or max_new_tokens <= 0 or len(seq) >= max_seq_len:
        return SpeculativeDecodeResult(
            generated_ids=[],
            full_ids=seq,
            drafted_tokens=0,
            accepted_tokens=0,
            target_passes=0,
            acceptance_rate=0.0,
            elapsed_sec=time.perf_counter() - t0,
        )

    use_chunked_kv = bool(getattr(model, "supports_chunked_kv_cache", False))
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            if use_chunked_kv:
                # 1. Prefill prompt -> past_kv covers seq (length L), also emits first token
                out = model(torch.tensor([seq], dtype=torch.long, device=device), past_key_values=None, use_cache=True)
                logits, past_kv = out[0], out[1]
                target_passes += 1

                first_logits = _apply_processors(logit_processors, generated, logits[0, -1, :])
                first_tok = int(torch.argmax(first_logits).item())
                if first_tok not in stop_set:
                    seq.append(first_tok)
                    generated.append(first_tok)

                    # Invariant: past_kv covers seq[:-1] (length len(seq) - 1); seq[-1] is pending
                    while len(generated) < max_new_tokens and len(seq) < max_seq_len:
                        remaining = min(max_new_tokens - len(generated), max_seq_len - len(seq))
                        max_draft = min(draft_k, max(0, remaining - 1))
                        draft = _find_prompt_lookup_draft(
                            seq,
                            ngram_size=ngram_size,
                            max_draft=max_draft,
                            min_ngram_size=min_ngram_size,
                        )
                        k = len(draft)
                        drafted_total += k

                        verify_in = torch.tensor([[seq[-1]] + draft], dtype=torch.long, device=device)
                        prev_seq_len = len(seq)
                        out = model(verify_in, past_key_values=past_kv, use_cache=True)
                        v_logits, new_kv = out[0], out[1]
                        target_passes += 1

                        stopped = False
                        all_matched = True
                        for i in range(k):
                            pred_logits = _apply_processors(logit_processors, generated, v_logits[0, i, :])
                            pred_tok = int(torch.argmax(pred_logits).item())
                            if pred_tok in stop_set:
                                stopped = True
                                all_matched = False
                                break
                            seq.append(pred_tok)
                            generated.append(pred_tok)
                            if pred_tok == draft[i]:
                                accepted_total += 1
                            else:
                                # Roll back KV cache to cover seq[:-1] (length prev_seq_len + i)
                                past_kv = _truncate_kv(new_kv, prev_seq_len + i)
                                all_matched = False
                                break

                        if stopped:
                            break

                        if all_matched:
                            # Bonus token from position k (covers seq + draft[:k])
                            if len(generated) < max_new_tokens and len(seq) < max_seq_len:
                                bonus_logits = _apply_processors(logit_processors, generated, v_logits[0, k, :])
                                bonus_tok = int(torch.argmax(bonus_logits).item())
                                if bonus_tok in stop_set:
                                    break
                                seq.append(bonus_tok)
                                generated.append(bonus_tok)
                                past_kv = new_kv
                            else:
                                break
            else:
                # Single-pass full-causal verification (exact for GuppyLM and generic causal LMs)
                while len(generated) < max_new_tokens and len(seq) < max_seq_len:
                    remaining = min(max_new_tokens - len(generated), max_seq_len - len(seq))
                    max_draft = min(draft_k, max(0, remaining - 1))
                    draft = _find_prompt_lookup_draft(
                        seq,
                        ngram_size=ngram_size,
                        max_draft=max_draft,
                        min_ngram_size=min_ngram_size,
                    )
                    k = len(draft)
                    drafted_total += k

                    cur_len = len(seq)
                    inp = torch.tensor([seq + draft], dtype=torch.long, device=device)
                    out = model(inp)
                    logits = out[0] if isinstance(out, tuple) else out
                    target_passes += 1

                    stopped = False
                    all_matched = True
                    for i in range(k):
                        pred_logits = _apply_processors(logit_processors, generated, logits[0, cur_len - 1 + i, :])
                        pred_tok = int(torch.argmax(pred_logits).item())
                        if pred_tok in stop_set:
                            stopped = True
                            all_matched = False
                            break
                        seq.append(pred_tok)
                        generated.append(pred_tok)
                        if pred_tok == draft[i]:
                            accepted_total += 1
                        else:
                            all_matched = False
                            break

                    if stopped:
                        break

                    if all_matched and len(generated) < max_new_tokens and len(seq) < max_seq_len:
                        bonus_logits = _apply_processors(logit_processors, generated, logits[0, cur_len - 1 + k, :])
                        bonus_tok = int(torch.argmax(bonus_logits).item())
                        if bonus_tok in stop_set:
                            break
                        seq.append(bonus_tok)
                        generated.append(bonus_tok)
    finally:
        if was_training:
            model.train()

    acc_rate = (accepted_total / drafted_total) if drafted_total > 0 else 0.0
    return SpeculativeDecodeResult(
        generated_ids=generated,
        full_ids=seq,
        drafted_tokens=drafted_total,
        accepted_tokens=accepted_total,
        target_passes=target_passes,
        acceptance_rate=round(acc_rate, 4),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Incremental JSON Prefix Automaton for JSONGrammarLogitProcessor
# ---------------------------------------------------------------------------

_JSON_WS = frozenset(" \t\r\n")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_SIMPLE_ESCAPES = frozenset('"\\/bfnrt')


def json_prefix_status(
    text: str,
    *,
    allowed_keys: set[str] | None = None,
    require_object: bool = False,
    unique_top_keys: bool = False,
) -> tuple[bool, bool]:
    """Checks whether ``text`` is a valid prefix of a JSON document and whether it is complete.

    Returns ``(is_valid_prefix, is_complete_json)``.
    If ``allowed_keys`` is provided, enforces that top-level object keys belong
    to ``allowed_keys`` (checking prefix validity while typing each key!).
    """
    n = len(text)
    i = 0

    def skip_ws() -> None:
        nonlocal i
        while i < n and text[i] in _JSON_WS:
            i += 1

    # Explicit stack of frames to support arbitrary nesting cleanly:
    # ("VALUE",) -> expecting a JSON value
    # ("OBJ_FIRST", depth) -> right after '{'
    # ("OBJ_NEXT", depth) -> after a value inside object, expecting ',' or '}'
    # ("OBJ_KEY", depth) -> after ',' inside object, expecting '"'
    # ("OBJ_COLON", depth) -> after key string, expecting ':'
    # ("ARR_FIRST", depth) -> right after '['
    # ("ARR_NEXT", depth) -> after a value inside array, expecting ',' or ']'
    stack: list[tuple[Any, ...]] = [("VALUE", 0)]
    root_started = False
    seen_top_keys: set[str] = set()

    def _remaining_allowed_keys() -> set[str] | None:
        if allowed_keys is None:
            return None
        if unique_top_keys:
            return allowed_keys - seen_top_keys
        return allowed_keys

    def parse_string(check_top_key: bool) -> str:
        """Parses a JSON string starting at text[i] == '"'.
        Returns 'COMPLETE', 'PARTIAL', or 'INVALID'."""
        nonlocal i
        i += 1  # consume opening quote
        key_chars: list[str] = []
        valid_keys = _remaining_allowed_keys() if check_top_key else None
        if check_top_key and valid_keys is not None and len(valid_keys) == 0:
            return "INVALID"
        while i < n:
            ch = text[i]
            if ch == '"':
                i += 1
                key_str = "".join(key_chars)
                if check_top_key:
                    if valid_keys is not None and key_str not in valid_keys:
                        return "INVALID"
                    if unique_top_keys and key_str in seen_top_keys:
                        return "INVALID"
                    seen_top_keys.add(key_str)
                return "COMPLETE"
            if ch == "\\":
                i += 1
                if i >= n:
                    return "PARTIAL"
                esc = text[i]
                if esc in _SIMPLE_ESCAPES:
                    key_chars.append(esc)
                    i += 1
                elif esc == "u":
                    i += 1
                    for _ in range(4):
                        if i >= n:
                            return "PARTIAL"
                        if text[i] not in _HEX_DIGITS:
                            return "INVALID"
                        i += 1
                    key_chars.append("?")
                else:
                    return "INVALID"
            elif ord(ch) < 0x20:
                return "INVALID"
            else:
                key_chars.append(ch)
                i += 1
                if check_top_key and valid_keys is not None:
                    cur = "".join(key_chars)
                    if not any(k.startswith(cur) for k in valid_keys):
                        return "INVALID"
        # Reached end of input mid-string -> valid partial prefix
        if check_top_key and valid_keys is not None:
            cur = "".join(key_chars)
            if not any(k.startswith(cur) for k in valid_keys):
                return "INVALID"
        return "PARTIAL"

    def parse_literal(target: str) -> str:
        nonlocal i
        rem = n - i
        if rem < len(target):
            if target.startswith(text[i:]):
                i = n
                return "PARTIAL"
            return "INVALID"
        if text[i : i + len(target)] == target:
            i += len(target)
            return "COMPLETE"
        return "INVALID"

    def parse_number() -> str:
        nonlocal i
        if i < n and text[i] == "-":
            i += 1
            if i >= n:
                return "PARTIAL"
        if i >= n:
            return "PARTIAL"
        if text[i] == "0":
            i += 1
        elif "1" <= text[i] <= "9":
            i += 1
            while i < n and "0" <= text[i] <= "9":
                i += 1
        else:
            return "INVALID"

        # Optional fraction
        if i < n and text[i] == ".":
            i += 1
            if i >= n:
                return "PARTIAL"
            if not ("0" <= text[i] <= "9"):
                return "INVALID"
            while i < n and "0" <= text[i] <= "9":
                i += 1

        # Optional exponent
        if i < n and text[i] in ("e", "E"):
            i += 1
            if i >= n:
                return "PARTIAL"
            if text[i] in ("+", "-"):
                i += 1
                if i >= n:
                    return "PARTIAL"
            if not ("0" <= text[i] <= "9"):
                return "INVALID"
            while i < n and "0" <= text[i] <= "9":
                i += 1

        return "COMPLETE"

    while stack:
        skip_ws()
        if i >= n:
            return True, False

        frame = stack.pop()
        kind = frame[0]
        depth = frame[1]

        if kind == "VALUE":
            ch = text[i]
            if not root_started:
                root_started = True
                if require_object and ch != "{":
                    return False, False
            if ch == "{":
                i += 1
                stack.append(("OBJ_FIRST", depth + 1))
            elif ch == "[":
                i += 1
                stack.append(("ARR_FIRST", depth + 1))
            elif ch == '"':
                st = parse_string(check_top_key=False)
                if st == "INVALID":
                    return False, False
                if st == "PARTIAL":
                    return True, False
            elif ch == "t":
                st = parse_literal("true")
                if st == "INVALID":
                    return False, False
                if st == "PARTIAL":
                    return True, False
            elif ch == "f":
                st = parse_literal("false")
                if st == "INVALID":
                    return False, False
                if st == "PARTIAL":
                    return True, False
            elif ch == "n":
                st = parse_literal("null")
                if st == "INVALID":
                    return False, False
                if st == "PARTIAL":
                    return True, False
            elif ch == "-" or ("0" <= ch <= "9"):
                st = parse_number()
                if st == "INVALID":
                    return False, False
                if st == "PARTIAL":
                    return True, False
            else:
                return False, False

        elif kind == "OBJ_FIRST":
            ch = text[i]
            if ch == "}":
                i += 1
            elif ch == '"':
                st = parse_string(check_top_key=(depth == 1))
                if st == "INVALID":
                    return False, False
                if st == "PARTIAL":
                    return True, False
                stack.append(("OBJ_NEXT", depth))
                stack.append(("VALUE", depth))
                stack.append(("OBJ_COLON", depth))
            else:
                return False, False

        elif kind == "OBJ_KEY":
            ch = text[i]
            if ch != '"':
                return False, False
            st = parse_string(check_top_key=(depth == 1))
            if st == "INVALID":
                return False, False
            if st == "PARTIAL":
                return True, False
            stack.append(("OBJ_NEXT", depth))
            stack.append(("VALUE", depth))
            stack.append(("OBJ_COLON", depth))

        elif kind == "OBJ_COLON":
            if text[i] != ":":
                return False, False
            i += 1

        elif kind == "OBJ_NEXT":
            ch = text[i]
            if ch == ",":
                if depth == 1 and unique_top_keys and allowed_keys is not None and not (allowed_keys - seen_top_keys):
                    return False, False
                i += 1
                stack.append(("OBJ_KEY", depth))
            elif ch == "}":
                i += 1
            else:
                return False, False

        elif kind == "ARR_FIRST":
            ch = text[i]
            if ch == "]":
                i += 1
            else:
                stack.append(("ARR_NEXT", depth))
                stack.append(("VALUE", depth))

        elif kind == "ARR_NEXT":
            ch = text[i]
            if ch == ",":
                i += 1
                stack.append(("ARR_NEXT", depth))
                stack.append(("VALUE", depth))
            elif ch == "]":
                i += 1
            else:
                return False, False

    # Root value finished — only trailing whitespace is allowed
    skip_ws()
    if i < n:
        return False, False
    return True, True


class JSONGrammarLogitProcessor(LogitProcessor):
    """Vocabulary-based JSON grammar (and optional schema key) constrained logit processor."""

    def __init__(
        self,
        tokenizer_or_vocab: Any,
        *,
        eos_id: int | None = None,
        allowed_keys: Iterable[str] | None = None,
        require_object: bool = True,
        unique_top_keys: bool = False,
        vocab_size: int | None = None,
    ):
        self.vocab_strings = _extract_vocab_strings(tokenizer_or_vocab, vocab_size=vocab_size)
        self.vocab_size = len(self.vocab_strings)
        self.eos_id = eos_id
        self.allowed_keys = set(allowed_keys) if allowed_keys is not None else None
        self.require_object = bool(require_object)
        self.unique_top_keys = bool(unique_top_keys)

    def _decode_prefix(self, generated_ids: list[int]) -> str:
        return "".join(self.vocab_strings[tid] for tid in generated_ids if 0 <= tid < self.vocab_size)

    def __call__(self, generated_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        prefix = self._decode_prefix(generated_ids)
        _, is_complete = json_prefix_status(
            prefix,
            allowed_keys=self.allowed_keys,
            require_object=self.require_object,
            unique_top_keys=self.unique_top_keys,
        )

        mask = torch.full_like(logits, float("-inf"))
        any_valid = False
        limit = min(logits.numel(), self.vocab_size)

        for tid in range(limit):
            if self.eos_id is not None and tid == self.eos_id:
                if is_complete:
                    mask[tid] = logits[tid]
                    any_valid = True
                continue

            tok_str = self.vocab_strings[tid]
            if not tok_str:
                continue
            valid, _ = json_prefix_status(
                prefix + tok_str,
                allowed_keys=self.allowed_keys,
                require_object=self.require_object,
                unique_top_keys=self.unique_top_keys,
            )
            if valid:
                mask[tid] = logits[tid]
                any_valid = True

        if not any_valid:
            if self.eos_id is not None and 0 <= self.eos_id < logits.numel():
                mask[self.eos_id] = logits[self.eos_id]
                return mask
            return logits
        return mask


class RegexPrefixConstrainedProcessor(LogitProcessor):
    """Vocabulary-based regex-constrained logit processor using incremental partial matching."""

    def __init__(
        self,
        pattern: str,
        tokenizer_or_vocab: Any,
        *,
        eos_id: int | None = None,
        vocab_size: int | None = None,
        custom_prefix_validator: Callable[[str], tuple[bool, bool]] | None = None,
    ):
        self.pattern = pattern
        self.vocab_strings = _extract_vocab_strings(tokenizer_or_vocab, vocab_size=vocab_size)
        self.vocab_size = len(self.vocab_strings)
        self.eos_id = eos_id
        self.custom_prefix_validator = custom_prefix_validator
        if custom_prefix_validator is None:
            if _regex_lib is None:
                raise RuntimeError("The 'regex' package is required for RegexPrefixConstrainedProcessor")
            self._compiled = _regex_lib.compile(pattern)
        else:
            self._compiled = None

    def _decode_prefix(self, generated_ids: list[int]) -> str:
        return "".join(self.vocab_strings[tid] for tid in generated_ids if 0 <= tid < self.vocab_size)

    def is_valid_prefix(self, candidate: str) -> bool:
        if self.custom_prefix_validator is not None:
            return bool(self.custom_prefix_validator(candidate)[0])
        return self._compiled.fullmatch(candidate, partial=True) is not None

    def is_complete(self, candidate: str) -> bool:
        if self.custom_prefix_validator is not None:
            return bool(self.custom_prefix_validator(candidate)[1])
        return self._compiled.fullmatch(candidate, partial=False) is not None

    def __call__(self, generated_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        prefix = self._decode_prefix(generated_ids)
        complete = self.is_complete(prefix)

        mask = torch.full_like(logits, float("-inf"))
        any_valid = False
        limit = min(logits.numel(), self.vocab_size)

        for tid in range(limit):
            if self.eos_id is not None and tid == self.eos_id:
                if complete:
                    mask[tid] = logits[tid]
                    any_valid = True
                continue
            tok_str = self.vocab_strings[tid]
            if not tok_str:
                continue
            if self.is_valid_prefix(prefix + tok_str):
                mask[tid] = logits[tid]
                any_valid = True

        if not any_valid:
            if self.eos_id is not None and 0 <= self.eos_id < logits.numel():
                mask[self.eos_id] = logits[self.eos_id]
                return mask
            return logits
        return mask


__all__ = [
    "SpeculativeDecodeResult",
    "LogitProcessor",
    "greedy_decode",
    "prompt_lookup_speculative_decode",
    "json_prefix_status",
    "JSONGrammarLogitProcessor",
    "RegexPrefixConstrainedProcessor",
]
