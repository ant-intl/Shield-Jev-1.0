"""Semantic-safe multi-choice subset resampling and cross-option reference guards.

Safety invariants:
1. Detects and skips rows containing cross-option positional/aggregate references
   (e.g., "All of the above", "None of the above", "Both A and B", "以上全选",
   "上述均不正确", "选项A和B") so permuting or dropping options never corrupts labels.
2. `mc-subset-resample` strictly applies to `kind == "multi-choice"` only, runs in O(K),
   and enforces `min_options`, `min_positives`, and `min_negatives` bounds.
"""
from __future__ import annotations

from copy import deepcopy
import random
import re
from typing import Any, Callable, Sequence

# Bilingual patterns indicating an option references other options by order/label/set.
_CROSS_OPTION_PATTERNS = (
    re.compile(
        r"\b(?:all|none|both|neither|any|either)\s+of\s+the\s+(?:above|below|options|choices|preceding)\b",
        re.I,
    ),
    re.compile(r"\b(?:all|none)\s+of\s+these\b", re.I),
    re.compile(r"\b(?:option|choice)s?\s+[a-h]\b", re.I),
    re.compile(r"^\s*(?:both\s+|either\s+|neither\s+)?[a-h]\s+(?:and|or|nor)\s+[a-h]\s*\.?\s*$", re.I),
    re.compile(r"(?:以上|上述)(?:全|皆|均|都|选项|说法|各项|答案|内容|几项|两项|三项|四项|全部|所有)"),
    re.compile(r"(?:全选|全对|全错|均正确|均不正确|均不对|都不对|都不是|皆是|皆非|均符合|均不符合|以上皆|以上均|以上都)"),
    re.compile(r"选项\s*[A-Ha-h]"),
    re.compile(r"(?:^|[\s，,；;（(])[A-H]\s*[和与及或、]\s*[A-H](?:项|选项|均|都|皆|$)"),
)


def has_cross_option_reference(options: Sequence[Any]) -> bool:
    """Return True if any option text references other options positionally or collectively."""
    for opt in options:
        text = str(opt or "").strip()
        if not text:
            continue
        for pat in _CROSS_OPTION_PATTERNS:
            if pat.search(text):
                return True
    return False


def transform_mc_subset_resample(
    row: dict[str, Any],
    rng: random.Random,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Drop 1..max_drop options on `multi-choice` rows while preserving exact label validity.

    Returns None when the row is ineligible or cannot satisfy cardinality bounds.
    """
    if row.get("kind") != "multi-choice":
        return None
    options = row.get("options")
    target = row.get("target")
    if not isinstance(options, list) or not isinstance(target, list) or len(options) != len(target):
        return None
    k = len(options)
    min_source_options = int(cfg.get("min_source_options", 4))
    min_options = int(cfg.get("min_options", 3))
    max_drop = int(cfg.get("max_drop", 2))
    min_positives = int(cfg.get("min_positives", 1))
    min_negatives = int(cfg.get("min_negatives", 1))
    if min_options < 2 or max_drop < 1 or min_positives < 0 or min_negatives < 0:
        raise ValueError("Invalid mc-subset-resample bounds")
    if k < max(min_source_options, min_options + 1):
        return None
    if any(v not in (0, 1) for v in target):
        return None
    if has_cross_option_reference(options):
        return None

    pos_indices = [i for i, v in enumerate(target) if v == 1]
    neg_indices = [i for i, v in enumerate(target) if v == 0]
    droppable_pos = len(pos_indices) - min_positives
    droppable_neg = len(neg_indices) - min_negatives
    if droppable_pos < 0 or droppable_neg < 0:
        return None

    max_valid_drop = min(max_drop, k - min_options, droppable_pos + droppable_neg)
    if max_valid_drop < 1:
        return None

    drop_n = rng.randint(1, max_valid_drop)
    lo_pos = max(0, drop_n - droppable_neg)
    hi_pos = min(drop_n, droppable_pos)
    if lo_pos > hi_pos:
        return None
    drop_pos_n = rng.randint(lo_pos, hi_pos)
    drop_neg_n = drop_n - drop_pos_n

    dropped: set[int] = set()
    if drop_pos_n > 0:
        dropped.update(rng.sample(pos_indices, drop_pos_n))
    if drop_neg_n > 0:
        dropped.update(rng.sample(neg_indices, drop_neg_n))
    kept = [i for i in range(k) if i not in dropped]

    out = deepcopy(row)
    out["options"] = [options[i] for i in kept]
    out["target"] = [target[i] for i in kept]
    meta = dict(out.get("metadata") or {})
    hist = list(meta.get("augmentation_chain") or [])
    hist.append(
        {
            "method": "mc-subset-resample",
            "orig_k": k,
            "new_k": len(kept),
            "dropped_count": drop_n,
        }
    )
    meta["augmentation_chain"] = hist
    out["metadata"] = meta
    return out


CHOICE_TRANSFORMS: dict[str, Callable[[dict[str, Any], random.Random, dict[str, Any]], dict[str, Any] | None]] = {
    "mc-subset-resample": transform_mc_subset_resample,
}
