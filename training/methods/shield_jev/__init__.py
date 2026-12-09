"""Shield-Jev / Shield-Jev 1.0 CMDA method package (lazy exports so CLI/config tools do not require torch)."""
from __future__ import annotations

__all__ = [
    "MULTI_SYSTEM",
    "ShieldJevMethod",
    "ShieldJevModel",
    "SLOTS",
    "SYSTEM",
    "attention_masks",
    "encode_row",
    "filter_context",
    "render_prompt",
]


def __getattr__(name: str):
    if name == "ShieldJevMethod":
        from .method import ShieldJevMethod

        return ShieldJevMethod
    if name == "ShieldJevModel":
        from .model import ShieldJevModel

        return ShieldJevModel
    if name in ("MULTI_SYSTEM", "SLOTS", "SYSTEM", "attention_masks", "encode_row", "filter_context", "render_prompt"):
        from . import prompt

        return getattr(prompt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
