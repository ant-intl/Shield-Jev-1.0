"""Shield-Jev / RiskJEV CMDA method package (lazy exports so CLI/config tools do not require torch)."""
from __future__ import annotations

__all__ = [
    "MULTI_SYSTEM",
    "RiskJEVMethod",
    "RiskJEVModel",
    "SLOTS",
    "SYSTEM",
    "attention_masks",
    "encode_row",
    "filter_context",
    "render_prompt",
]


def __getattr__(name: str):
    if name == "RiskJEVMethod":
        from .method import RiskJEVMethod

        return RiskJEVMethod
    if name == "RiskJEVModel":
        from .model import RiskJEVModel

        return RiskJEVModel
    if name in ("MULTI_SYSTEM", "SLOTS", "SYSTEM", "attention_masks", "encode_row", "filter_context", "render_prompt"):
        from . import prompt

        return getattr(prompt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
