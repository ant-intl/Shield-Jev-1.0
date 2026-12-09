"""Shield-Jev / Shield-Jev 1.0 single-pass backbone with frozen slot readout and CMDA extensions.

Architecture (Section 4.1 of the Shield-Jev Technical Report):
  - Frozen Qwen3.5 hybrid backbone (elephant-1 9B or mammoth-1 27B) with Gated
    DeltaNet layers and two-block bidirectional attention.
  - Frozen 255-slot candidate label projection rows (`slot_weight`), computed
    in FP32 from the final-token hidden state.
  - Trainable rank-32 LoRA adapters on all attention and feed-forward projections.
  - Five trainable multi-select readout scalars (b_mc, eta_mc, u_1, u_2, u_3)
    installed via `enable_multi_choice_readout(..., stats_only=True)`.
  - Exact Block-0 hybrid prefix cache (`forward_prefix_cached`) for multi-question
    inference over shared long documents.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .prompt import SLOTS, attention_masks, encode_row
from .runtime import install_kernels
from .tricks import TRICK_REGISTRY
from .tricks.mc_readout import MCReadoutStrategy, install_mc_readout


def _hybrid_cache_bytes(cache) -> int:
    tensors = []
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            for attr in ("conv_states", "recurrent_states"):
                value = getattr(layer, attr, None)
                if isinstance(value, dict):
                    tensors.extend(value.values())
                elif isinstance(value, (list, tuple)):
                    tensors.extend(value)
                elif isinstance(value, torch.Tensor):
                    tensors.append(value)
            for attr in ("keys", "values"):
                value = getattr(layer, attr, None)
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
    else:
        for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
            value = getattr(cache, attr, None)
            if isinstance(value, (list, tuple)):
                tensors.extend(value)
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


def _clone_hybrid_cache(cache, batch_size: int, device, *, share_attention: bool = False):
    """Clone mutable Qwen3.5 hybrid cache states so shared Block-0 prefill stays immutable."""
    indices = torch.zeros(batch_size, dtype=torch.long, device=device)
    if hasattr(cache, "layers"):
        state_names = (
            "conv_states",
            "recurrent_states",
            "is_conv_states_initialized",
            "is_recurrent_states_initialized",
            "has_previous_state",
            "conv_kernel_size",
        )
        branch = copy.copy(cache)
        branch.layers = [copy.copy(layer) for layer in cache.layers]
        for layer in branch.layers:
            if hasattr(layer, "conv_states"):
                for name in state_names:
                    if hasattr(layer, name):
                        val = getattr(layer, name)
                        setattr(layer, name, val.copy() if hasattr(val, "copy") else copy.copy(val))
                if hasattr(layer, "reorder_cache"):
                    layer.reorder_cache(indices)
                else:
                    return None
            elif hasattr(layer, "keys") and hasattr(layer, "values"):
                if not share_attention:
                    if hasattr(layer, "reorder_cache"):
                        layer.reorder_cache(indices)
                    else:
                        layer.keys = layer.keys.index_select(0, indices)
                        layer.values = layer.values.index_select(0, indices)
        return branch
    if all(hasattr(cache, name) for name in ("key_cache", "value_cache", "conv_states", "recurrent_states")):
        branch = copy.copy(cache)
        for name in ("conv_states", "recurrent_states"):
            values = getattr(cache, name)
            setattr(
                branch,
                name,
                [
                    None if v is None else (v.clone() if batch_size == 1 else v.repeat_interleave(batch_size, dim=0))
                    for v in values
                ],
            )
        for name in ("key_cache", "value_cache"):
            values = getattr(cache, name)
            if share_attention and batch_size == 1:
                setattr(branch, name, list(values))
            else:
                setattr(
                    branch,
                    name,
                    [None if v is None else v.repeat_interleave(batch_size, dim=0) for v in values],
                )
        if hasattr(cache, "has_previous_state"):
            val = cache.has_previous_state
            branch.has_previous_state = val.copy() if hasattr(val, "copy") else copy.copy(val)
        return branch
    return None


class ShieldJevModel(nn.Module):
    LORA_TARGETS = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    )

    def __init__(
        self,
        model_id: str,
        revision: str = "main",
        device: str = "cuda:0",
        lora_rank: int = 32,
        max_length: int = 16384,
        *,
        activation_checkpoint_tokens: int = 0,
        inference_only: bool = False,
    ):
        super().__init__()
        if not 1 <= max_length <= 16384:
            raise ValueError("Configured context limit must be in [1, 16384]")
        if type(activation_checkpoint_tokens) is not int or activation_checkpoint_tokens < 0:
            raise ValueError("activation_checkpoint_tokens must be a nonnegative integer")

        if str(device).startswith("cuda"):
            torch.cuda.set_device(device)
            install_kernels(inference_only=inference_only)
            if (
                not inference_only
                and os.environ.get("SHIELD_JEV_TRAIN_BLOCK_ATTN", "1") != "0"
                and torch.cuda.get_device_name() not in ("PPU-ZW810", "PPU-ZW810E")
            ):
                from training.runtime.inference_attention import install_training_block_attention

                install_training_block_attention(device=device)

        from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration
        from training.runtime.environment import model_load_lock

        local_only = Path(str(model_id)).exists()
        config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=local_only)
        overrides = getattr(config, "modeling_overrides", {}) or {}
        is_block_slot = (
            overrides.get("readout") == "slot_lm"
            and (overrides.get("attention") or {}).get("full_attention") == "block_bidirectional"
        )
        if not is_block_slot and getattr(config, "model_type", None) != "qwen3_5":
            raise ValueError("Expected an Elephant/Mammoth block_bidirectional slot_lm or Qwen3.5 base model")

        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self.lora_rank = lora_rank
        self.device = device
        self.activation_checkpoint_tokens = activation_checkpoint_tokens
        self._checkpointing = None

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_only)
        slot_ids = []
        for label in SLOTS:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Slot {label!r} is not a single token")
            slot_ids.append(ids[0])

        with model_load_lock("shield_jev-from-pretrained"):
            pretrained = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_id,
                revision=revision,
                dtype=torch.bfloat16,
                local_files_only=local_only,
                attn_implementation="sdpa",
                device_map={"": device},
            )
        self.register_buffer("slot_weight", pretrained.lm_head.weight.detach()[slot_ids].clone())
        self.register_buffer("_initial_slot_weight", self.slot_weight.detach().clone(), persistent=False)
        decoder = pretrained.model.language_model
        del pretrained

        if lora_rank:
            from peft import LoraConfig, get_peft_model

            decoder = get_peft_model(
                decoder,
                LoraConfig(
                    task_type="FEATURE_EXTRACTION",
                    r=lora_rank,
                    lora_alpha=2 * lora_rank,
                    lora_dropout=0.0,
                    target_modules=list(self.LORA_TARGETS),
                ),
            )
        self.backbone = decoder
        if not inference_only:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.backbone.enable_input_require_grads()

        self.method = "shield_jev"
        self.objective = "ce_brier_multihot_fixed_reference_abstention"
        self.abstention_config: dict = {}
        self.distillation_config: dict = {"general_kl_weight": 0.0, "temperature": 1.0}

        # Five-scalar multi-select readout parameters (Eq. 2)
        self.register_parameter("mc_logit_bias", None)
        self.register_parameter("mc_log_temperature", None)
        self.register_parameter("mc_stats_weight", None)
        self.mc_context_proj = None
        self._mc_readout: MCReadoutStrategy = MCReadoutStrategy()

        self.last_skipped: list[bool] = []
        self.last_input_tokens: int = 0
        self.last_padded_tokens: int = 0
        self.last_prefix_cache_saved_tokens: int = 0

    def encode_row(self, row: dict) -> tuple[list[int], int]:
        return encode_row(self.tokenizer, row, use_cache=not self.training)

    def readout(self, end: torch.Tensor, rows: list[dict]) -> list[torch.Tensor]:
        scores = F.linear(end.float(), self.slot_weight.float())
        return [
            scores[i, [1, 0]] if row["kind"] == "noul" else scores[i, : len(row["options"])]
            for i, row in enumerate(rows)
        ]

    def hidden_readout(self, hidden: torch.Tensor, lengths: list[int], rows: list[dict]) -> list[torch.Tensor]:
        batch = torch.arange(len(rows), device=hidden.device)
        end = hidden[batch, torch.tensor(lengths, device=hidden.device) - 1]
        return self.readout(end, rows)

    # --- Multi-select readout (Eq. 2) ---

    def enable_multi_choice_readout(
        self,
        bias: float,
        log_temperature: float = 0.0,
        *,
        trainable: bool = True,
        stats_only: bool = True,
    ) -> MCReadoutStrategy:
        return install_mc_readout(
            self,
            bias,
            log_temperature,
            trainable=trainable,
            stats_only=stats_only,
        )

    def set_multi_choice_readout_trainable(self, trainable: bool) -> None:
        for param in self.multi_choice_scalar_parameters():
            param.requires_grad_(trainable)
        if self.mc_context_proj is not None:
            self.mc_context_proj.requires_grad_(False)

    def multi_choice_scalar_parameters(self) -> list[nn.Parameter]:
        return [
            p
            for p in (self.mc_logit_bias, self.mc_log_temperature, self.mc_stats_weight)
            if p is not None
        ]

    def multi_choice_readout_state(self) -> dict | None:
        return self._mc_readout.state(self)

    # --- Forward & Block-0 hybrid prefix cache ---

    def _set_activation_checkpointing(self, enabled: bool) -> None:
        if getattr(self, "_checkpoint_backbone_id", None) != id(self.backbone):
            modules = tuple(m for m in self.backbone.modules() if hasattr(m, "gradient_checkpointing"))
            if not modules or any(not callable(getattr(m, "_gradient_checkpointing_func", None)) for m in modules):
                raise RuntimeError("Shield-Jev 1.0 checkpoint functions must be initialized before training")
            self._activation_checkpoint_modules = modules
            self._checkpoint_backbone_id = id(self.backbone)
        for module in self._activation_checkpoint_modules:
            module.gradient_checkpointing = enabled

    def _forward_backbone(self, rows: list[dict], *, preencoded=None) -> list[torch.Tensor]:
        if not rows:
            raise ValueError("Empty input batch")
        encoded = [self.encode_row(row) for row in rows] if preencoded is None else list(preencoded)
        if len(encoded) != len(rows):
            raise ValueError("Preencoded count does not match input batch size")
        lengths = [len(tokens) for tokens, _ in encoded]
        if max(lengths) > self.max_length:
            raise ValueError(f"Complete input exceeds max_length ({max(lengths)} > {self.max_length})")

        width = (max(lengths) + 63) // 64 * 64 if self.training else max(lengths)
        checkpointing = len(rows) * width > self.activation_checkpoint_tokens
        if self.training and checkpointing != self._checkpointing:
            self._set_activation_checkpointing(checkpointing)
            self._checkpointing = checkpointing

        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        ids = torch.tensor(
            [tokens + [pad] * (width - len(tokens)) for tokens, _ in encoded],
            dtype=torch.long,
            device=self.device,
        )
        masks = attention_masks(
            [prefix for _, prefix in encoded],
            lengths,
            width,
            self.device,
            inference=not self.training,
        )
        hidden = self.backbone(input_ids=ids, attention_mask=masks, use_cache=False).last_hidden_state
        self.last_skipped = [False] * len(rows)
        self.last_input_tokens = sum(lengths)
        self.last_padded_tokens = len(rows) * width
        self.last_prefix_cache_saved_tokens = 0
        return self.hidden_readout(hidden, lengths, rows)

    def forward_prefix_cached(self, rows: list[dict], preencoded, *, min_prefix_tokens: int = 1024) -> list[torch.Tensor]:
        """Exact Block-0 hybrid prefix cache for multi-question groups sharing identical `<state>`."""
        if self.training or len(rows) < 2 or len(preencoded) != len(rows):
            return self._forward_backbone(rows, preencoded=preencoded)
        prefix_len = preencoded[0][1]
        if prefix_len < min_prefix_tokens:
            return self._forward_backbone(rows, preencoded=preencoded)
        prefix_tokens = preencoded[0][0][:prefix_len]
        if any(
            p != prefix_len or len(tokens) <= prefix_len or tokens[:prefix_len] != prefix_tokens
            for tokens, p in preencoded
        ):
            return self._forward_backbone(rows, preencoded=preencoded)
        if max(len(tokens) for tokens, _ in preencoded) > self.max_length:
            raise ValueError("Complete input exceeds max_length")

        prefix_ids = torch.tensor([prefix_tokens], dtype=torch.long, device=self.device)
        prefix_masks = attention_masks([prefix_len], [prefix_len], prefix_len, self.device, inference=True)
        prefix_out = self.backbone(input_ids=prefix_ids, attention_mask=prefix_masks, use_cache=True)
        cache = getattr(prefix_out, "past_key_values", None)
        del prefix_out, prefix_ids
        if cache is None or _clone_hybrid_cache(cache, 1, self.device, share_attention=True) is None:
            return self._forward_backbone(rows, preencoded=preencoded)

        suffixes = [tokens[prefix_len:] for tokens, _ in preencoded]
        suffix_batch = min(len(rows), 16)
        if torch.device(self.device).type == "cuda":
            state_bytes = _hybrid_cache_bytes(cache)
            if state_bytes > 0:
                free_bytes, _ = torch.cuda.mem_get_info(self.device)
                suffix_batch = min(suffix_batch, max(1, int(free_bytes * 0.30) // state_bytes))

        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id

        all_scores: list[torch.Tensor] = []
        padded_suffix_total = 0
        for start in range(0, len(rows), suffix_batch):
            stop = min(start + suffix_batch, len(rows))
            batch_rows = rows[start:stop]
            batch_suffixes = suffixes[start:stop]
            bsz = len(batch_rows)
            suffix_lengths = [len(s) for s in batch_suffixes]
            suffix_width = max(suffix_lengths)
            padded_suffix_total += bsz * suffix_width
            branch = _clone_hybrid_cache(cache, bsz, self.device, share_attention=(bsz == 1))
            if branch is None:
                del cache
                return self._forward_backbone(rows, preencoded=preencoded)
            suffix_ids = torch.tensor(
                [s + [pad] * (suffix_width - len(s)) for s in batch_suffixes],
                dtype=torch.long,
                device=self.device,
            )
            cache_position = torch.arange(prefix_len, prefix_len + suffix_width, dtype=torch.long, device=self.device)
            suffix_masks = attention_masks(
                [prefix_len] * bsz,
                [prefix_len + sl for sl in suffix_lengths],
                prefix_len + suffix_width,
                self.device,
                inference=True,
                query_offset=prefix_len,
            )
            out = self.backbone(
                input_ids=suffix_ids,
                past_key_values=branch,
                cache_position=cache_position,
                attention_mask=suffix_masks,
                use_cache=True,
            )
            all_scores.extend(self.hidden_readout(out.last_hidden_state, suffix_lengths, batch_rows))
            del branch, out, suffix_ids

        del cache
        self.last_skipped = [False] * len(rows)
        self.last_input_tokens = sum(len(tokens) for tokens, _ in preencoded)
        self.last_padded_tokens = prefix_len + padded_suffix_total
        self.last_prefix_cache_saved_tokens = prefix_len * (len(rows) - 1)
        return all_scores

    def forward(self, rows: list[dict], *, preencoded=None, use_prefix_cache: bool = False) -> list[torch.Tensor]:
        if use_prefix_cache and not self.training and preencoded is not None and len(rows) >= 2:
            scores = self.forward_prefix_cached(rows, preencoded)
        else:
            scores = self._forward_backbone(rows, preencoded=preencoded)
        return self._mc_readout.transform(self, scores, rows)

    # --- Frozen-reference KL (D_replay / D_gold) ---

    def validate_frozen_reference(self) -> None:
        if self.lora_rank <= 0 or not hasattr(self.backbone, "disable_adapter"):
            raise ValueError("Frozen-reference KL requires an unmerged LoRA backbone")
        allowed_names, allowed_prefixes = TRICK_REGISTRY.allowed_reference_params()
        unexpected = [
            name
            for name, value in self.named_parameters()
            if value.requires_grad
            and ".lora_" not in name
            and name not in allowed_names
            and not name.startswith(allowed_prefixes)
        ]
        if unexpected:
            raise ValueError(f"Frozen-reference KL cannot update base parameters: {unexpected}")
        if any(bool(getattr(module, "merged", False)) for module in self.backbone.modules()):
            raise ValueError("Frozen-reference KL cannot use merged LoRA weights")
        if not torch.equal(self.slot_weight, self._initial_slot_weight):
            raise ValueError("Frozen-reference KL requires the original frozen candidate readout")

    def frozen_reference_logits(self, rows: list[dict]) -> list[torch.Tensor]:
        if not rows:
            return []
        training_modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            with self.backbone.disable_adapter(), torch.no_grad():
                return [value.detach() for value in self(rows)]
        finally:
            for module, training in training_modes:
                module.training = training

    # --- Checkpoint save / load (compatible with arm23 and arm26 checkpoints) ---

    def save(self, output: str | Path) -> None:
        out_dir = Path(output)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(out_dir / ("adapter" if self.lora_rank else "backbone"))
        self.tokenizer.save_pretrained(out_dir)
        torch.save(self.slot_weight.cpu(), out_dir / "slot_weight.pt")
        config = {
            "method": "shield_jev",
            "model_id": self.model_id,
            "revision": self.revision,
            "max_length": self.max_length,
            "lora_rank": self.lora_rank,
            "readout": "slot_lm",
            "attention": "block_bidirectional",
            "multi_choice": "sigmoid_bce_brier",
            "objective": self.objective,
            "input_execution": "padded_batch_fp32_readout",
            "activation_checkpoint_tokens": self.activation_checkpoint_tokens,
            "precision": "bf16_backbone_fp32_projection",
            "readout_training": "frozen_pretrained_slot_rows",
            "abstention_training": self.abstention_config,
            "general_distillation": self.distillation_config,
        }
        for trick_cls in TRICK_REGISTRY.all():
            trick_cls.save_model(self, out_dir, config)
        (out_dir / "model.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, output: str | Path, device: str = "cuda:0", model_id: str | None = None, trainable: bool = False):
        from peft import PeftModel
        from transformers import AutoTokenizer, Qwen3_5TextModel

        out_dir = Path(output)
        config = json.loads((out_dir / "model.json").read_text())
        if config.get("method") != "shield_jev":
            raise ValueError(f"Expected a shield_jev checkpoint, got {config.get('method')!r}")
        if config.get("readout") != "slot_lm" or config.get("attention") != "block_bidirectional":
            raise ValueError("Checkpoint does not use the Shield-Jev single-pass slot_lm architecture")

        model = cls(
            model_id or config["model_id"],
            config["revision"],
            device,
            lora_rank=0,
            max_length=config["max_length"],
            activation_checkpoint_tokens=config.get("activation_checkpoint_tokens", 0),
            inference_only=not trainable,
        )
        if config["lora_rank"]:
            model.backbone = PeftModel.from_pretrained(model.backbone, out_dir / "adapter", is_trainable=trainable)
        else:
            model.backbone = Qwen3_5TextModel.from_pretrained(
                out_dir / "backbone", dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to(device)
            model.backbone.requires_grad_(trainable)
        model.lora_rank = config["lora_rank"]

        slots = torch.load(out_dir / "slot_weight.pt", map_location=device, weights_only=True)
        if slots.shape != model.slot_weight.shape or not bool(torch.isfinite(slots).all()):
            raise ValueError("Invalid saved candidate readout")
        model.slot_weight.copy_(slots)
        model._initial_slot_weight.copy_(slots)
        model.tokenizer = AutoTokenizer.from_pretrained(out_dir)
        model.abstention_config = config.get("abstention_training", {})
        model.distillation_config = config.get(
            "general_distillation", {"general_kl_weight": 0.0, "temperature": 1.0}
        )
        for trick_cls in TRICK_REGISTRY.all():
            trick_cls.load_model(model, out_dir, config, device, trainable)
        model.train(trainable)
        if trainable and not config["lora_rank"]:
            model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model._checkpointing = None
        return model
