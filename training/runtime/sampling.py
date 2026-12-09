"""Bounded family/task/kind sampling for the existing Open-Jev trainer."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import random


FAMILIES = ("openjev", "distill", "finrisk", "chinese_jev", "grc")


def sampling_key(row):
    metadata = row["metadata"]
    family = metadata.get("corpus_family")
    if family not in FAMILIES:
        raise ValueError(f"Row {row['id']} has no recognized metadata.corpus_family")
    return family, metadata.get("sampling_task", row["source"]), row["kind"]


def parse_family_weights(value):
    weights = json.loads(value) if isinstance(value, str) else dict(value)
    if not weights or set(weights) - set(FAMILIES):
        raise ValueError(f"family weights must use {FAMILIES}")
    if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("family weights must be finite, nonnegative numbers")
    if not math.isfinite(sum(weights.values())) or sum(weights.values()) <= 0:
        raise ValueError("at least one family weight must be positive")
    return weights


def sample_training_rows(rows, count, seed, weights):
    """Interleave families; cycle tasks/kinds and reshuffle exhausted small pools.

    Repeated rows exist only in the in-memory training schedule. Stored datasets,
    IDs, validation rows and calibration rows are never duplicated or relabeled.
    """
    if count < 1:
        raise ValueError("the balanced training schedule needs a positive row count")
    weights = parse_family_weights(weights)
    rng = random.Random(seed)
    pools = defaultdict(lambda: defaultdict(dict))
    ids = set()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("only train rows may enter the training sampler")
        if row["id"] in ids:
            raise ValueError(f"duplicate population ID: {row['id']}")
        ids.add(row["id"])
        family, task, kind = sampling_key(row)
        pools[family][task].setdefault(kind, []).append(row)
    active = sorted(family for family, weight in weights.items() if weight > 0)
    if any(not pools[family] for family in active):
        raise ValueError("a positively weighted family has no training rows")
    total = sum(weights[family] for family in active)
    weights = {family: weights[family] / total for family in active}
    rng.shuffle(active)
    tasks, kinds, offsets = {}, {}, Counter()
    for family in active:
        tasks[family] = sorted(pools[family])
        rng.shuffle(tasks[family])
        for task in tasks[family]:
            kinds[family, task] = sorted(pools[family][task])
            rng.shuffle(kinds[family, task])
            for bucket in pools[family][task].values():
                rng.shuffle(bucket)
    family_counts, task_counts = Counter(), Counter()
    selected = []
    for index in range(count):
        # Largest deficit keeps even short prefixes close to the requested mix.
        family = max(active, key=lambda f: (index + 1) * weights[f] - family_counts[f])
        task = tasks[family][family_counts[family] % len(tasks[family])]
        kind_list = kinds[family, task]
        kind = kind_list[task_counts[family, task] % len(kind_list)]
        key = family, task, kind
        bucket = pools[family][task][kind]
        offset = offsets[key] % len(bucket)
        if offsets[key] and offset == 0:
            rng.shuffle(bucket)
        selected.append(bucket[offset])
        offsets[key] += 1
        family_counts[family] += 1
        task_counts[family, task] += 1
    return selected


def sampling_report(population, selected, seed, weights):
    def counts(rows):
        result = Counter("/".join(sampling_key(row)) for row in rows)
        return dict(sorted(result.items()))

    ids = [row["id"] for row in selected]
    return {
        "strategy": "family_task_kind_cycle_v1", "seed": seed,
        "family_weights": parse_family_weights(weights),
        "population_rows": len(population), "selected_rows": len(selected),
        "unique_selected_ids": len(set(ids)), "repeated_presentations": len(ids) - len(set(ids)),
        "population_by_bucket": counts(population), "selected_by_bucket": counts(selected),
        "population_by_family": dict(Counter(sampling_key(row)[0] for row in population)),
        "selected_by_family": dict(Counter(sampling_key(row)[0] for row in selected)),
        "schedule_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
    }
