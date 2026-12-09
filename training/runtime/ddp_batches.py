"""Exact DDP batches, including partial final updates without repeated examples."""

_PLAN_CACHE = {}


def rank_micro_indices(step, micro, rank, world_size, microbatch, accumulation, total, cycle=False):
    if min(world_size, microbatch, accumulation, total) < 1 or not 0 <= rank < world_size:
        raise ValueError('Invalid DDP geometry')
    start = (step * accumulation * world_size + micro * world_size + rank) * microbatch
    return [i % total for i in range(start, start + microbatch) if cycle or i < total]


def _refusal_pair_id(row):
    if not isinstance(row, dict):
        return None
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for key in ("shield_jev_abstention", "abstention_v6"):
            info = meta.get(key)
            if isinstance(info, dict):
                pid = info.get("pair_id")
                if pid is not None and info.get("role") in ("present", "missing"):
                    return str(pid)
    return None


def _is_general_kl_row(row):
    if not isinstance(row, dict):
        return False
    meta = row.get("metadata")
    if not isinstance(meta, dict):
        return False
    return (
        meta.get("training_family") == "general"
        and meta.get("joint_component", "general") == "general"
    )


def _row_compute_cost(length, is_general=False, attention_scale=8192.0):
    width = ((int(length) + 63) // 64) * 64
    cost = width + (width * width) / attention_scale
    return cost * 1.35 if is_general else cost


def _effective_length(length, read_twice_max_tokens=0, max_length=16384):
    val = int(length)
    if read_twice_max_tokens > 0 and val <= read_twice_max_tokens:
        return min(int(max_length), val * 2)
    return val


def _manifest_can_skip_row_scan(rows):
    manifest = getattr(rows, "manifest", None)
    if not isinstance(manifest, dict):
        return False
    sup = manifest.get("supervision_counts")
    if sup is None:
        sup = (manifest.get("train") or {}).get("supervision_counts")
    if not isinstance(sup, dict):
        return False
    if int(sup.get("present", 0)) > 0 or int(sup.get("missing", 0)) > 0:
        return False
    fam = manifest.get("training_family_counts")
    if isinstance(fam, dict) and int(fam.get("general", 0)) > 0:
        return False
    return True


def _paired_length_balanced_plan(
    rows,
    step,
    rank,
    world_size,
    microbatch,
    accumulation,
    cycle=False,
    max_pair_length=6144,
    pack_token_budget=6144,
    max_pack_rows=4,
    max_padding_ratio=1.25,
    attention_scale=8192.0,
    read_twice_max_tokens=0,
    max_length=16384,
):
    """Balance a global update across ranks while preserving genuine refusal (present, missing) pairs.

    Only rows sharing a refusal pair_id are bound into indivisible 2-row units; ordinary rows
    (including ultra-long GRC documents) are scheduled individually across ranks using hybrid
    linear+quadratic cost and variable row counts per rank (always >=1 microbatch per rank).
    Short non-refusal rows on each rank are length-packed into dense microbatches.
    """
    lengths = getattr(rows, "lengths", None)
    if lengths is None or len(lengths) != len(rows):
        raise ValueError("Paired length-balanced assignment requires prepared exact lengths")
    global_size = world_size * microbatch * accumulation
    if microbatch != 2 or global_size % 2 != 0:
        raise ValueError("paired-length-balanced requires train_batch_size=2")
    start = step * global_size
    stop = start + global_size if cycle else min(start + global_size, len(rows))
    if stop <= start or (stop - start) % 2 != 0:
        raise ValueError("Empty or odd global update for paired-length-balanced")

    cache_key = (
        id(rows),
        len(rows),
        step,
        world_size,
        microbatch,
        accumulation,
        cycle,
        max_pair_length,
        pack_token_budget,
        max_pack_rows,
        max_padding_ratio,
        attention_scale,
        read_twice_max_tokens,
        max_length,
    )
    cached = _PLAN_CACHE.get(cache_key)
    if cached is not None:
        return [list(pack) for pack in cached[rank]]

    indices = [index % len(rows) for index in range(start, stop)]
    by_pair_id = {}
    free_rows = []
    skip_scan = _manifest_can_skip_row_scan(rows)
    for pos, idx in enumerate(indices):
        raw_length = int(lengths[idx])
        if raw_length <= 0:
            raise ValueError("Prepared token lengths must be positive")
        length = _effective_length(raw_length, read_twice_max_tokens, max_length)
        if skip_scan:
            free_rows.append((pos, idx, length, False))
            continue
        row = rows[idx]
        pid = _refusal_pair_id(row)
        if pid is not None:
            by_pair_id.setdefault(pid, []).append((pos, idx, length))
        else:
            free_rows.append((pos, idx, length, _is_general_kl_row(row)))

    eff_len = lambda i: _effective_length(lengths[i], read_twice_max_tokens, max_length)

    # Build scheduling units: genuine refusal pairs (indivisible) + individual non-refusal rows.
    units = []
    for items in by_pair_id.values():
        if len(items) == 2:
            (pos0, i0, l0), (pos1, i1, l1) = items
            ml = max(l0, l1)
            if ml <= max_pair_length:
                w = ((ml + 63) // 64) * 64
                cost = 2.0 * (w + (w * w) / attention_scale)
            else:
                cost = _row_compute_cost(l0, False, attention_scale) + _row_compute_cost(l1, False, attention_scale)
            units.append((min(pos0, pos1), [i0, i1], True, cost))
        else:
            for pos, idx, length in items:
                units.append((pos, [idx], False, _row_compute_cost(length, False, attention_scale)))

    for pos, idx, length, is_gen in free_rows:
        units.append((pos, [idx], False, _row_compute_cost(length, is_gen, attention_scale)))

    units.sort(key=lambda item: (-item[3], item[0]))

    assigned_pairs = [[] for _ in range(world_size)]
    assigned_singles = [[] for _ in range(world_size)]
    loads = [0.0] * world_size
    unit_counts = [0] * world_size
    total_units = len(units)

    for k, (_, idxs, is_pair, cost) in enumerate(units):
        remaining = total_units - k
        empty_ranks = [r for r in range(world_size) if unit_counts[r] == 0]
        candidates = empty_ranks if (empty_ranks and remaining <= len(empty_ranks)) else range(world_size)
        worker = min(candidates, key=lambda r: (loads[r], (r - step) % world_size))
        if is_pair:
            assigned_pairs[worker].append(idxs)
        else:
            assigned_singles[worker].extend(idxs)
        loads[worker] += cost
        unit_counts[worker] += 1

    all_plans = []
    for r in range(world_size):
        packs = []
        for i0, i1 in assigned_pairs[r]:
            if max(eff_len(i0), eff_len(i1)) <= max_pair_length:
                packs.append([i0, i1])
            else:
                packs.append([i0])
                packs.append([i1])
        singles = sorted(assigned_singles[r], key=lambda i: (-eff_len(i), i))
        current = []
        current_sum = 0
        current_max = 0
        for idx in singles:
            length = eff_len(idx)
            if not current:
                current = [idx]
                current_sum = length
                current_max = length
                continue
            cand_count = len(current) + 1
            cand_max = max(current_max, length)
            cand_width = ((cand_max + 63) // 64) * 64
            cand_sum = current_sum + length
            if (
                cand_count <= max_pack_rows
                and cand_max <= max_pair_length
                and cand_count * cand_width <= pack_token_budget
                and cand_count * cand_width <= max_padding_ratio * cand_sum
            ):
                current.append(idx)
                current_sum = cand_sum
                current_max = cand_max
            else:
                packs.append(current)
                current = [idx]
                current_sum = length
                current_max = length
        if current:
            packs.append(current)
        # Run longest microbatches first to warm allocator cleanly and reduce tail sync jitter.
        packs.sort(key=lambda p: (-max(eff_len(i) for i in p), -len(p)))
        if not packs:
            packs.append([])
        all_plans.append(packs)

    if len(_PLAN_CACHE) >= 4:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[cache_key] = all_plans
    return [list(pack) for pack in all_plans[rank]]


def _original_plan(rows, step, rank, world_size, microbatch, accumulation, cycle=False):
    return [
        rank_micro_indices(step, micro, rank, world_size, microbatch, accumulation, len(rows), cycle)
        for micro in range(accumulation)
    ]


def _length_balanced_plan(rows, step, rank, world_size, microbatch, accumulation, cycle=False):
    lengths = getattr(rows, "lengths", None)
    if lengths is None or len(lengths) != len(rows):
        raise ValueError("Length-balanced assignment requires prepared exact lengths")
    global_size = world_size * microbatch * accumulation
    start = step * global_size
    stop = start + global_size if cycle else min(start + global_size, len(rows))
    if stop <= start:
        raise ValueError("Empty global update")
    indices = [index % len(rows) for index in range(start, stop)]
    capacities = [
        sum(
            len(rank_micro_indices(step, micro, worker, world_size, microbatch, accumulation, len(rows), cycle))
            for micro in range(accumulation)
        )
        for worker in range(world_size)
    ]
    work = [
        (position, index, ((int(lengths[index]) + 63) // 64) * 64)
        for position, index in enumerate(indices)
    ]
    if any(cost <= 0 for _, _, cost in work):
        raise ValueError("Prepared token lengths must be positive")
    work.sort(key=lambda item: (-item[2], item[0]))
    assigned = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for position, index, cost in work:
        worker = min(
            (r for r in range(world_size) if len(assigned[r]) < capacities[r]),
            key=lambda r: (loads[r], r),
        )
        assigned[worker].append(index)
        loads[worker] += cost
    selected = assigned[rank]
    return [selected[micro * microbatch:(micro + 1) * microbatch] for micro in range(accumulation)]


BATCH_ASSIGNERS = {
    "original": _original_plan,
    "length-balanced": _length_balanced_plan,
    "paired-length-balanced": _paired_length_balanced_plan,
}


def rank_micro_plan(rows, step, rank, world_size, microbatch, accumulation,
                    cycle=False, assignment="original", **plan_kwargs):
    """Reassign only the existing global batch, keeping each rank's row count."""
    planner = BATCH_ASSIGNERS.get(assignment)
    if planner is None:
        raise ValueError("Unknown batch assignment: " + str(assignment))
    if assignment == "paired-length-balanced":
        return planner(rows, step, rank, world_size, microbatch, accumulation, cycle, **plan_kwargs)
    return planner(rows, step, rank, world_size, microbatch, accumulation, cycle)


def _resolve_vision_prefetcher(ddp):
    mod = getattr(ddp, 'module', ddp)
    scorer = getattr(mod, 'scorer', mod)
    return scorer if getattr(scorer, 'vision_enabled', False) and hasattr(scorer, 'submit_vision_prefetch') else None


def backward_update(ddp, rows, step, rank, world_size, microbatch, accumulation,
                    cycle=False, assignment="original", **plan_kwargs):
    """Scale rank means so DDP averaging yields the exact global example mean."""
    from contextlib import nullcontext
    import torch
    batch_size = world_size * microbatch * accumulation
    count = batch_size if cycle else min(batch_size, len(rows) - step * batch_size)
    if count < 1:
        raise ValueError('Empty global update')
    plan = rank_micro_plan(rows, step, rank, world_size, microbatch, accumulation, cycle, assignment, **plan_kwargs)
    num_packs = len(plan)
    prefetcher = _resolve_vision_prefetcher(ddp)
    batches = [[rows[i] for i in indices] for indices in plan]
    if prefetcher is not None and batches and batches[0]:
        prefetcher.submit_vision_prefetch(batches[0])
    values = []
    for micro, batch in enumerate(batches):
        if prefetcher is not None and micro + 1 < num_packs and batches[micro + 1]:
            prefetcher.submit_vision_prefetch(batches[micro + 1])
        context = ddp.no_sync() if micro + 1 < num_packs else nullcontext()
        with context:
            loss = ddp(batch or rows[:1])
            weighted = loss * (len(batch) * world_size / count)
            weighted.backward()
        values.append(weighted.detach() / world_size)
    return torch.stack(values).sum().item(), count


def backward_update_plan(
    ddp,
    rows,
    packs,
    world_size,
    global_count,
    timer,
    allow_empty=False,
    *,
    first_batch=None,
    next_step_batch_0=None,
):
    from contextlib import nullcontext
    import torch
    if (not packs and not allow_empty) or global_count < 1 or world_size < 1:
        raise ValueError('分配计划或全局批次无效')
    if not packs:
        packs = [()]
    prefetcher = _resolve_vision_prefetcher(ddp)
    next_batch = first_batch
    values = []
    for number, indices in enumerate(packs):
        if not indices and not allow_empty:
            raise ValueError('训练微批次不能为空')
        with timer.phase('data_loading'):
            if next_batch is not None:
                batch = next_batch
                next_batch = None
            else:
                batch = [rows[index] for index in indices]
            if prefetcher is not None:
                if number + 1 < len(packs) and packs[number + 1]:
                    next_batch = [rows[index] for index in packs[number + 1]]
                    prefetcher.submit_vision_prefetch(next_batch)
                elif number + 1 == len(packs) and next_step_batch_0:
                    prefetcher.submit_vision_prefetch(next_step_batch_0)
        context = ddp.no_sync() if number + 1 < len(packs) else nullcontext()
        with context:
            with timer.phase('forward'):
                loss = ddp(batch or rows[:1])
                weighted = loss * (len(batch) * world_size / global_count)
            with timer.phase('backward'):
                weighted.backward()
        values.append(weighted.detach() / world_size)
    return torch.stack(values).sum().item()
