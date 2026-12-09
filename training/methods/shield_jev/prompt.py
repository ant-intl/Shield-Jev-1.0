"""Single-pass slot-LM prompt formatting and two-block bidirectional attention masks.

Standardizes Choice, Noul, Score, Multi-Choice, and explicit-option Abstention
into a single-pass prompt where Block 0 encodes `<state>` (reusable prefix) and
Block 1 encodes the question and candidate options with bidirectional interaction.
"""
from __future__ import annotations

import bisect
import json
import os
import time
from functools import lru_cache

import torch

from core.api import evidence_response_state

SYSTEM = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
MULTI_SYSTEM = (
    "Apply the question to the state. Select all listed options that apply. "
    "Each option is an independent yes/no decision; zero or more options may apply."
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
EXCLUDED = set("BQ BZ CJ CQ CZ DQ DZ EJ EY FJ FQ FV FZ GJ GK GQ GZ HJ IY JF JG JH JL JN JQ".split())
SLOTS = tuple(list(LETTERS) + [a + b for a in LETTERS for b in LETTERS if a + b not in EXCLUDED][:230])


def render_entry(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, indent=2)


def render_prompt(tokenizer, row: dict, *, system: str | None = None, need_prefix: bool = True) -> tuple[list[int], int]:
    """Render a five-field decision record into `(input_ids, prefix_len)`."""
    kind = row["kind"]
    opts = row["options"]
    instruction = render_entry(row["question"])
    if kind not in ("choice", "multi-choice", "noul", "score"):
        raise ValueError(f"Unsupported decision kind: {kind!r}")
    if not 1 <= len(opts) <= 255 or ("target" in row and len(row["target"]) != len(opts)):
        raise ValueError("Invalid option/target count")

    if kind == "noul":
        if len(opts) != 2:
            raise ValueError("Noul requires [false, true]")
        instruction = instruction or "Is the statement true, or is the answer to the question yes?"
        true_desc = "the statement is true / the answer is yes"
        false_desc = "the statement is false / the answer is no"
        if "\nYes means: " in instruction and "\nNo means: " in instruction:
            instruction, criteria = instruction.rsplit("\nYes means: ", 1)
            true_desc, false_desc = criteria.rsplit("\nNo means: ", 1)
        lines = [f"A. yes: {true_desc}", f"B. no: {false_desc}"]
    else:
        instruction = instruction or (
            "Which level describes the state?" if kind == "score" else "Which option applies to the state?"
        )
        lines = [
            f"{SLOTS[i]}. "
            + (
                (f"level {i}: {render_entry(o)}" if render_entry(o) else f"level {i}")
                if kind == "score"
                else render_entry(o)
            )
            for i, o in enumerate(opts)
        ]

    header = "Rate the state:" if kind == "score" else "Question:"
    if kind == "multi-choice":
        answer_tpl = "Select all applicable labels: {letters}."
    elif len(opts) <= 26:
        answer_tpl = "Answer with one letter: {letters}."
    else:
        answer_tpl = "Answer with one label: {letters}."
    answer = answer_tpl.format(letters=", ".join(SLOTS[: len(opts)]))

    body = f"{header} {instruction}\n\nOptions:\n" + "\n".join(lines)
    suffix = body + "\n\n" + answer
    state = row["state"]
    state_str = state if isinstance(state, str) else "" if state is None else json.dumps(state, ensure_ascii=False, indent=2)
    sys_msg = system if system is not None else (MULTI_SYSTEM if kind == "multi-choice" else SYSTEM)
    user_content = f"<state>\n{state_str}\n</state>\n\n" + suffix
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_content}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    if not need_prefix:
        return tokenizer(prompt, add_special_tokens=False)["input_ids"], 0

    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    start = prompt.rindex(suffix)
    prefix = bisect.bisect_right([b for _, b in enc["offset_mapping"]], start)
    return enc["input_ids"], prefix


@lru_cache(maxsize=32768)
def _encoded_input_cached(tokenizer, content: str, need_prefix: bool = True) -> tuple[list[int], int]:
    return render_prompt(tokenizer, json.loads(content), need_prefix=need_prefix)


def encode_row(tokenizer, row: dict, *, need_prefix: bool = True, use_cache: bool = True) -> tuple[list[int], int]:
    """Encode a decision row with optional LRU caching for inference."""
    payload = {key: row[key] for key in ("kind", "state", "question", "options")}
    evidence = evidence_response_state(payload["state"])
    if evidence is not None:
        payload["state"] = evidence
    if not use_cache:
        return render_prompt(tokenizer, payload, need_prefix=need_prefix)
    content = json.dumps(payload, ensure_ascii=False, sort_keys=evidence is None)
    return _encoded_input_cached(tokenizer, content, need_prefix)


def attention_masks(prefixes, lengths, width, device, *, inference: bool = False, query_offset: int = 0):
    """Build two-block bidirectional attention masks for Qwen3.5 hybrid layers."""
    if inference:
        from training.runtime.inference_attention import inference_block_masks_from_spans

        masks = inference_block_masks_from_spans(prefixes, lengths, width, device, query_offset=query_offset)
        if masks is not None:
            return masks
    elif os.environ.get("SHIELD_JEV_TRAIN_BLOCK_ATTN", "1") != "0":
        from training.runtime.inference_attention import training_block_masks_from_spans

        masks = training_block_masks_from_spans(prefixes, lengths, width, device, query_offset=query_offset)
        if masks is not None:
            return masks

    pos = torch.arange(width, device=device)[None, :]
    blocks = (pos >= torch.tensor(prefixes, device=device)[:, None]).long()
    valid = pos < torch.tensor(lengths, device=device)[:, None]
    if query_offset > 0:
        q_blocks = blocks[:, query_offset:]
        q_valid = valid[:, query_offset:]
        allow = (q_blocks[:, :, None] >= blocks[:, None, :]) & valid[:, None, :] & q_valid[:, :, None]
        q_len = width - query_offset
        pad_eye = torch.zeros((1, q_len, width), device=device, dtype=torch.bool)
        pad_eye[0, torch.arange(q_len, device=device), torch.arange(query_offset, width, device=device)] = True
        allow = allow | ((~q_valid)[:, :, None] & pad_eye)
        return {"full_attention": allow[:, None], "linear_attention": q_valid.long()}
    allow = (blocks[:, :, None] >= blocks[:, None, :]) & valid[:, None, :] & valid[:, :, None]
    allow = allow | ((~valid)[:, :, None] & torch.eye(width, device=device, dtype=torch.bool)[None])
    return {"full_attention": allow[:, None], "linear_attention": valid.long()}


def filter_context(rows, tokenizer, limit: int, split: str, encoder=None):
    """Filter out rows exceeding the configured max sequence length (never truncates evidence)."""
    started = last = time.monotonic()
    print(json.dumps({"event": "context_check_begin", "split": split, "total": len(rows)}), flush=True)
    keep, skipped = [], []
    for i, row in enumerate(rows):
        ids, _ = render_prompt(tokenizer, row) if encoder is None else encoder(tokenizer, row)
        if len(ids) > limit:
            skipped.append(
                {
                    "index": i,
                    "id": row["id"],
                    "split": split,
                    "tokens": len(ids),
                    "limit": limit,
                    "reason": "context_overflow",
                }
            )
        else:
            keep.append(i)
        if time.monotonic() - last >= 15:
            last = time.monotonic()
            print(
                json.dumps(
                    {
                        "event": "context_check_progress",
                        "split": split,
                        "checked": i + 1,
                        "total": len(rows),
                        "skipped": len(skipped),
                        "elapsed": round(last - started, 1),
                    }
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "event": "context_check_done",
                "split": split,
                "checked": len(rows),
                "skipped": len(skipped),
                "elapsed": round(time.monotonic() - started, 1),
            }
        ),
        flush=True,
    )
    return keep, skipped
