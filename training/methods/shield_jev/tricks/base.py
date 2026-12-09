"""Pluggable training trick protocol and central registry for Shield-Jev 1.0."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class BatchContext:
    """Shared per-microbatch state passed across active tricks."""

    method: Any
    model: Any
    rows: list[dict[str, Any]]
    eval_rows: list[dict[str, Any]] = field(default_factory=list)
    logits: list[Any] = field(default_factory=list)
    general_indices: list[int] | None = None
    general_set: set[int] = field(default_factory=set)
    hard_general_indices: set[int] = field(default_factory=set)
    teacher: dict[int, Any] = field(default_factory=dict)
    row_sup_weights: list[float] = field(default_factory=list)
    row_kl_weights: list[float | None] = field(default_factory=list)
    sup_losses: list[Any] = field(default_factory=list)
    kl_losses: Any = None
    kl_weight_default: float = 0.0
    extra_forward_rows: list[dict[str, Any]] = field(default_factory=list)
    extra_forward_logits: list[Any] = field(default_factory=list)
    trick_state: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.eval_rows:
            self.eval_rows = list(self.rows)
        if not self.row_sup_weights:
            self.row_sup_weights = [1.0] * len(self.rows)
        if not self.row_kl_weights:
            self.row_kl_weights = [None] * len(self.rows)

    def ensure_general_indices(self, *, required: bool = False) -> list[int]:
        if self.general_indices is None:
            from ..distillation import is_general_replay

            self.general_indices = [
                index
                for index, row in enumerate(self.rows)
                if is_general_replay(row, required=required)
            ]
            self.general_set = set(self.general_indices)
        return self.general_indices


class ShieldJevTrick:
    """Base class for self-contained, pluggable Shield-Jev 1.0 training tricks.

    Subclasses own their CLI arguments, pipeline-to-flat-recipe translation,
    model extensions, loss contributions, optimizer parameter groups,
    checkpoint serialization, and run-identity fingerprints.
    """

    name: str = ""
    category: str = ""
    description: str = ""
    order: int = 100
    defaults: dict[str, Any] = {}
    repo_reference: str = ""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    # --- Registration & configuration bridge ---

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Register CLI / flat-JSON arguments owned by this trick."""

    @classmethod
    def validate_args(cls, args: argparse.Namespace, error_fn: Callable[[str], Any]) -> None:
        """Validate parsed CLI / recipe arguments."""

    @classmethod
    def from_pipeline_config(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Translate a declarative tricks.<name> config dict to flat shield_jev fields."""
        return {}

    @classmethod
    def is_enabled(cls, args: argparse.Namespace) -> bool:
        """Return True when this trick should be instantiated for the current run."""
        return False

    # --- Model-level extension hooks (class-level for checkpoint save/load) ---

    @classmethod
    def allowed_reference_param_names(cls) -> set[str]:
        """Parameter names allowed to remain trainable under frozen-reference KL."""
        return set()

    @classmethod
    def allowed_reference_param_prefixes(cls) -> tuple[str, ...]:
        """Parameter name prefixes allowed to remain trainable under frozen-reference KL."""
        return ()

    @classmethod
    def save_model(cls, model: Any, out_dir: Path, config: dict[str, Any]) -> None:
        """Persist any model tensors/metadata owned by this trick."""

    @classmethod
    def load_model(cls, model: Any, out_dir: Path, config: dict[str, Any], device: Any, trainable: bool) -> None:
        """Restore any model tensors/metadata owned by this trick."""

    @classmethod
    def on_disabled_model(cls, method: Any, model: Any) -> None:
        """Called during build_model when this trick is NOT active."""

    # --- Training lifecycle hooks (called only on active instances) ---

    def prepare_data(self, method: Any, rows: Any, tokenizer: Any, rank: int, world: int) -> None:
        """Validate or index dataset artifacts before training starts."""

    def attach_model(self, method: Any, model: Any) -> None:
        """Attach trainable extensions or validate model invariants."""

    def configure_model_metadata(self, method: Any, model: Any) -> None:
        """Populate model.abstention_config / model.distillation_config metadata."""

    def before_forward(self, ctx: BatchContext) -> None:
        """Run pre-forward logic (e.g., routing weights or frozen-reference logits)."""

    def transform_row_for_loss(self, logits: Any, row: dict[str, Any]) -> dict[str, Any]:
        """Optionally adapt a row dict before computing its supervised loss."""
        return row

    def compute_row_loss(self, logits: Any, row: dict[str, Any]) -> Any | None:
        """Optionally override the base per-row supervised loss; return None to fall through."""
        return None

    def scale_base_loss(self, logits: Any, row: dict[str, Any]) -> float:
        """Optionally scale the base per-row supervised loss independently of additive penalties."""
        return 1.0

    def add_row_loss(self, logits: Any, row: dict[str, Any]) -> Any | None:
        """Optionally return an additive per-row penalty tensor."""
        return None

    def after_row_losses(self, ctx: BatchContext) -> None:
        """Run batch-level loss hooks (e.g., pair contrast or KL tensor assembly)."""

    def param_groups(self, model: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
        """Return extra optimizer parameter groups owned by this trick."""
        return []

    def backbone_weight_decay(self) -> float | None:
        """Optionally specify weight decay for the backbone LoRA parameter group."""
        return None

    def collect_step_statistics(self, method: Any, model: Any, step: int, stats: dict[str, Any]) -> None:
        """Attach per-step telemetry or enforce post-step invariants."""

    def contribute_identity(self, method: Any, sections: dict[str, Any]) -> None:
        """Contribute trick-specific fields to checkpoint training_identity()."""


class TrickRegistry:
    """Central registry for Shield-Jev 1.0 training tricks."""

    def __init__(self) -> None:
        self._tricks: dict[str, type[ShieldJevTrick]] = {}

    def register(self, trick_cls: type[ShieldJevTrick]) -> type[ShieldJevTrick]:
        if not trick_cls.name:
            raise ValueError(f"Trick class {trick_cls.__name__} must define a non-empty name")
        if trick_cls.name in self._tricks:
            raise ValueError(f"Duplicate Shield-Jev 1.0 trick registration: {trick_cls.name!r}")
        self._tricks[trick_cls.name] = trick_cls
        return trick_cls

    def get(self, name: str) -> type[ShieldJevTrick]:
        if name not in self._tricks:
            raise KeyError(f"Unknown Shield-Jev 1.0 trick: {name!r}; registered: {sorted(self._tricks)}")
        return self._tricks[name]

    def __contains__(self, name: str) -> bool:
        return name in self._tricks

    def names(self) -> list[str]:
        return sorted(self._tricks)

    def all(self) -> list[type[ShieldJevTrick]]:
        return sorted(self._tricks.values(), key=lambda cls: (cls.order, cls.name))

    def instantiate(self, args: argparse.Namespace) -> tuple[list[ShieldJevTrick], list[type[ShieldJevTrick]]]:
        active: list[ShieldJevTrick] = []
        inactive: list[type[ShieldJevTrick]] = []
        for cls in self.all():
            if cls.is_enabled(args):
                active.append(cls(args))
            else:
                inactive.append(cls)
        return active, inactive

    def allowed_reference_params(self) -> tuple[set[str], tuple[str, ...]]:
        names: set[str] = set()
        prefixes: list[str] = []
        for cls in self.all():
            names.update(cls.allowed_reference_param_names())
            prefixes.extend(cls.allowed_reference_param_prefixes())
        return names, tuple(prefixes)

    def expand_pipeline_tricks(self, configured: dict[str, Any] | None) -> dict[str, Any]:
        """Validate a declarative `tricks` dict and expand it to flat shield_jev fields."""
        configured = configured or {}
        if not isinstance(configured, dict):
            raise ValueError("tricks must be a JSON object")
        unknown = set(configured) - set(self._tricks)
        if unknown:
            raise ValueError(
                f"Unknown Shield-Jev 1.0 trick(s): {sorted(unknown)}; valid: {self.names()}"
            )
        flat: dict[str, Any] = {}
        for cls in self.all():
            override = configured.get(cls.name)
            if override is None:
                continue
            if not isinstance(override, dict):
                raise ValueError(f"tricks.{cls.name} must be a dict")
            merged = {**cls.defaults, **override}
            flat.update(cls.from_pipeline_config(merged))
        return flat

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": cls.name,
                "category": cls.category,
                "order": cls.order,
                "description": cls.description,
                "defaults": dict(cls.defaults),
                "repo_reference": cls.repo_reference,
            }
            for cls in self.all()
        ]


TRICK_REGISTRY = TrickRegistry()


def register_trick(trick_cls: type[ShieldJevTrick]) -> type[ShieldJevTrick]:
    return TRICK_REGISTRY.register(trick_cls)
