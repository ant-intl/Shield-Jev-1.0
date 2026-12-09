"""Inference-only candidate prefix reuse for Qwen3.5's hybrid cache.

The token IDs are identical to independent-candidate scoring. Every branch owns
its convolution/recurrent states as well as its attention K/V. Continuations
must use single-token steps: this Transformers version resets the recurrent
state when a multi-token continuation is passed to the model.
"""
import copy
import torch
from torch.nn.attention.bias import causal_lower_right
from .api import candidate_prompts


def encode_candidates(model, record):
    texts = [model.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
        for prompt in candidate_prompts(record)]
    ids = model.tokenizer(texts, truncation=False)["input_ids"]
    longest = max(map(len, ids))
    if longest > model.max_length:
        raise ValueError(f"Input length {longest} exceeds max_length={model.max_length}; no silent truncation")
    return ids


def common_prefix(rows):
    if len(rows) < 2:
        return 0
    length = 0
    for values in zip(*rows):
        if any(value != values[0] for value in values[1:]):
            break
        length += 1
    return min(length, min(map(len, rows)) - 1)


def eligible_prefix(ids, *, min_prefix_tokens=2048, min_saved_prefix_tokens=32768,
                    max_suffix_tokens=128):
    if len(ids) < 2 or min(map(len, ids)) <= min_prefix_tokens:
        return 0
    prefix = common_prefix(ids)
    if (prefix >= min_prefix_tokens and prefix * (len(ids) - 1) >= min_saved_prefix_tokens
            and max(map(len, ids)) - prefix <= max_suffix_tokens):
        return prefix
    return 0


def clone_hybrid_cache(cache, indices, *, share_attention=False):
    state_names = ("conv_states", "recurrent_states", "is_conv_states_initialized",
                   "is_recurrent_states_initialized", "has_previous_state", "conv_kernel_size")
    branch = copy.copy(cache)
    branch.layers = [copy.copy(layer) for layer in cache.layers]
    for layer in branch.layers:
        if hasattr(layer, "conv_states"):
            for name in state_names:
                setattr(layer, name, getattr(layer, name).copy())
            layer.reorder_cache(indices)
        elif not share_attention:
            layer.reorder_cache(indices)
    return branch


def prefill_hybrid(model, ids, *, shared_prefill=None):
    if shared_prefill is None:
        tokens = torch.tensor([ids], device=model.device_name)
        return model.backbone(input_ids=tokens, use_cache=True).past_key_values
    length, cache = shared_prefill
    if length == len(ids):
        return cache
    tokens = torch.tensor([ids[length:]], device=model.device_name)
    # 动态 KV 追加时分配新张量，线性注意力原地更新的状态需要独立副本。
    branch = clone_hybrid_cache(cache, torch.zeros(1, dtype=torch.long, device=tokens.device),
                                share_attention=True)
    mask = causal_lower_right(tokens.shape[1], len(ids))
    return model.backbone(input_ids=tokens, past_key_values=branch, use_cache=True,
                          attention_mask={"full_attention": mask, "linear_attention": None}).past_key_values


def score_hybrid_branches(model, ids, prefix, batch_size, *, forward_batch_sizes=None, shared_prefill=None):
    device = model.device_name
    cache = prefill_hybrid(model, ids[0][:prefix], shared_prefill=shared_prefill)
    tensors = []
    for layer in cache.layers:
        if hasattr(layer, "conv_states"):
            tensors.extend(layer.conv_states.values())
            tensors.extend(layer.recurrent_states.values())
        if hasattr(layer, "keys"):
            tensors.extend((layer.keys, layer.values))
    state_bytes = sum(t.numel() * t.element_size() for t in tensors if t is not None)
    if torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        batch_size = min(batch_size, max(1, int(free * .35) // state_bytes))
    scores = []
    if forward_batch_sizes is not None:
        forward_batch_sizes.append(1)
    for start in range(0, len(ids), batch_size):
        rows = [row[prefix:] for row in ids[start:start + batch_size]]
        if forward_batch_sizes is not None:
            forward_batch_sizes.append(len(rows))
        branch = clone_hybrid_cache(cache, torch.zeros(len(rows), dtype=torch.long, device=device))
        width = max(map(len, rows))
        tokens = torch.tensor([row + [model.tokenizer.pad_token_id] * (width - len(row))
                               for row in rows], device=device)
        # 自定义 SDPA 的多 token 续算需要带前缀偏移的因果掩码。
        mask = torch.arange(prefix + width, device=device) <= (
            prefix + torch.arange(width, device=device)[:, None])
        outputs = model.backbone(input_ids=tokens, past_key_values=branch, use_cache=True,
            attention_mask={"full_attention": mask[None, None], "linear_attention": None})
        last = torch.tensor([len(row) - 1 for row in rows], device=device)
        hidden = outputs.last_hidden_state[torch.arange(len(rows), device=device), last]
        scores.append(model.head(hidden.float().to(model.head.weight.device)).squeeze(-1))
        del branch, outputs
    return torch.cat(scores), 1 + len(scores)


def fork_cache(cache, batch_size):
    """Clone all mutable hybrid states; never mutate the shared prefix cache."""
    branch = copy.copy(cache)
    for name in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
        values = getattr(cache, name, None)
        if values is None:
            raise TypeError(f"Unsupported hybrid cache: missing {name}")
        setattr(branch, name, [None if value is None else value.repeat_interleave(batch_size, dim=0)
                              for value in values])
    return branch


def cache_bytes(cache):
    return sum(value.numel() * value.element_size()
               for name in ("key_cache", "value_cache", "conv_states", "recurrent_states")
               for value in getattr(cache, name) if value is not None)


def _cached_record(model, ids, prefix, branch_batch):
    device = model.device_name
    prefill = torch.tensor([ids[0][:prefix]], device=device)
    outputs = model.backbone(input_ids=prefill, use_cache=True, return_dict=True)
    cache = outputs.past_key_values
    del outputs, prefill
    branch_batch = min(branch_batch, len(ids))
    if str(device).startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(device)
        # Reserve room for torch.cat while each attention K/V grows by one token.
        branch_batch = min(branch_batch, max(1, int(free * .35) // max(cache_bytes(cache), 1)))
    scores = []
    for start in range(0, len(ids), branch_batch):
        suffixes = [row[prefix:] for row in ids[start:start + branch_batch]]
        branch = fork_cache(cache, len(suffixes))
        result = [None] * len(suffixes)
        for index in range(max(map(len, suffixes))):
            tokens = [[row[index] if index < len(row) else model.tokenizer.pad_token_id]
                      for row in suffixes]
            outputs = model.backbone(
                input_ids=torch.tensor(tokens, device=device), past_key_values=branch,
                cache_position=torch.tensor([prefix + index], device=device),
                use_cache=True, return_dict=True)
            branch = outputs.past_key_values
            logits = model.head(outputs.last_hidden_state[:, -1].float().to(model.head.weight.device)).squeeze(-1)
            for owner, row in enumerate(suffixes):
                if index + 1 == len(row):
                    result[owner] = logits[owner].clone()
            del outputs, logits
        scores.extend(result)
        del branch
    return torch.stack(scores)


@torch.inference_mode()
def score_cached(model, records, *, batch_size=32, min_prefix_tokens=2048,
                 min_saved_prefix_tokens=32768, max_suffix_tokens=128):
    """Encode once, batch short candidates and reuse long shared prefixes."""
    values = [[] for _ in records]
    pending = []
    stats = {"prefix_records": 0, "prefix_tokens": 0, "independent_tokens": 0,
             "avoided_prefix_tokens": 0, "candidate_count": 0}

    def flush():
        while pending:
            end, longest, count = 0, 0, 0
            while end < len(pending):
                item = pending[end]
                width = max(longest, max(map(len, item[2])))
                if end and width * (count + len(item[2])) > model.candidate_token_budget:
                    break
                longest, count, end = width, count + len(item[2]), end + 1
            chosen = pending[:end]
            del pending[:end]
            ids = [row for _, _, rows in chosen for row in rows]
            encoded = model.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
            chunks = model._forward_encoded([row for _, row, _ in chosen], encoded,
                                             [len(rows) for _, _, rows in chosen])
            for (owner, _, _), logits in zip(chosen, chunks):
                values[owner].append(logits)

    for owner, record in enumerate(records):
        ids = encode_candidates(model, record)
        stats["independent_tokens"] += sum(map(len, ids))
        stats["candidate_count"] += len(ids)
        prefix = eligible_prefix(ids, min_prefix_tokens=min_prefix_tokens,
            min_saved_prefix_tokens=min_saved_prefix_tokens, max_suffix_tokens=max_suffix_tokens)
        if prefix:
            flush()
            values[owner].append(_cached_record(model, ids, prefix, batch_size))
            stats["prefix_records"] += 1
            stats["prefix_tokens"] += prefix
            stats["avoided_prefix_tokens"] += prefix * (len(ids) - 1)
        else:
            size = max(1, model.candidate_token_budget // max(map(len, ids)))
            for offset in range(0, len(ids), size):
                part = {**record, "options": record["options"][offset:offset + size]}
                pending.append((owner, part, ids[offset:offset + size]))
    flush()
    model.last_prefix_stats = stats
    return [torch.cat(pieces) for pieces in values]
