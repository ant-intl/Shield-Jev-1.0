"""Self-contained NVIDIA (L20/A800) and PPU-ZW810E FLA/Triton kernel setup."""
from __future__ import annotations

import os
import sys
from importlib.metadata import version

_DYNAMIC_AUTOTUNE_KEYS = frozenset({"B", "NB", "S", "T"})


def _install_plain_weight_dispatch() -> None:
    import torch
    from peft.tuners.lora import model as lora_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    dispatch = lora_model.dispatch_torchao
    if getattr(dispatch, "shield_jev_plain_weight_dispatch", False):
        return

    def dispatch_plain_weight(target, adapter_name, *args, **kwargs):
        base = target.get_base_layer() if isinstance(target, BaseTunerLayer) else target
        if type(getattr(base, "weight", None)) in (torch.Tensor, torch.nn.Parameter):
            return None
        return dispatch(target, adapter_name, *args, **kwargs)

    dispatch_plain_weight.shield_jev_plain_weight_dispatch = True
    lora_model.dispatch_torchao = dispatch_plain_weight


def _strip_dynamic_autotune_keys(autotuner) -> None:
    keys = getattr(autotuner, "keys", None)
    if isinstance(keys, (list, tuple)):
        autotuner.keys = [k for k in keys if k not in _DYNAMIC_AUTOTUNE_KEYS]


def _select_deterministic_config(prune):
    def select(configs, named_args, **kwargs):
        candidates = prune(configs, named_args, **kwargs) if prune else configs
        if not candidates:
            raise RuntimeError("No valid FLA kernel configuration available")
        selected = min(
            candidates,
            key=lambda cfg: (cfg.num_stages, tuple(sorted(cfg.kwargs.items())), cfg.num_warps),
        )
        return [selected]

    return select


def _install_ppu_fla_ops() -> None:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from training.methods.common.ppu_fla_l2norm import install_ppu_fla_l2norm

    install_ppu_fla_l2norm()
    qwen.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    qwen.torch_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule


def install_kernels(*, inference_only: bool = False) -> int:
    import torch

    name = torch.cuda.get_device_name()
    if name not in ("PPU-ZW810", "PPU-ZW810E"):
        use_fast = inference_only or (os.environ.get("SHIELD_JEV_TRAIN_DETERMINISTIC", "0") != "1")
        torch.use_deterministic_algorithms(not use_fast)
        torch.backends.cudnn.deterministic = not use_fast
        torch.backends.cudnn.benchmark = use_fast

        from training.runtime.kernels import ensure_fast_kernels

        ensure_fast_kernels(torch.cuda.current_device())
        try:
            from triton.runtime.autotuner import Autotuner, Heuristics
        except ImportError:
            return 0

        policy = "shield_jev-nvidia-fla-once-autotune-v1" if use_fast else "shield_jev-nvidia-fla-deterministic-v1"
        seen: set[int] = set()
        for module_name, module in list(sys.modules.items()):
            if module is None or not module_name.startswith("fla."):
                continue
            for value in list(vars(module).values()):
                while isinstance(value, (Autotuner, Heuristics)):
                    if isinstance(value, Autotuner) and id(value) not in seen:
                        seen.add(id(value))
                        if getattr(value, "shield_jev_kernel_policy", None) != policy:
                            if use_fast:
                                _strip_dynamic_autotune_keys(value)
                            else:
                                value.early_config_prune = _select_deterministic_config(value.early_config_prune)
                            value.cache.clear()
                            value.shield_jev_kernel_policy = policy
                    value = value.fn
        return len(seen)

    if version("fla-core") != "0.4.0" or version("transformers") != "5.17.0":
        raise RuntimeError("Shield-Jev 1.0 PPU requires fla-core 0.4.0 and Transformers 5.17.0")
    from triton.runtime.autotuner import Autotuner, Heuristics

    _install_ppu_fla_ops()
    _install_plain_weight_dispatch()

    ppu_det = (not inference_only) and (os.environ.get("SHIELD_JEV_PPU_DETERMINISTIC", "0") == "1")
    torch.use_deterministic_algorithms(ppu_det)
    torch.backends.cudnn.deterministic = ppu_det
    torch.backends.cudnn.benchmark = False

    if not inference_only:
        from fla.ops.common.chunk_o import chunk_bwd_kernel_dqkwg

        backward_kernel = chunk_bwd_kernel_dqkwg
        while isinstance(backward_kernel, Heuristics):
            backward_kernel = backward_kernel.fn
        if not isinstance(backward_kernel, Autotuner):
            raise RuntimeError("PPU DeltaNet backward autotuner was not found")
        backward_kernel.configs = [cfg for cfg in backward_kernel.configs if cfg.num_warps == 8]
        if not backward_kernel.configs:
            raise RuntimeError("PPU DeltaNet backward requires an eight-warp configuration")

    policy = "shield_jev-ppu-fla-eight-warp-infer-v1" if inference_only else "shield_jev-ppu-fla-eight-warp-bwd-stable-v1"
    seen = set()
    for module_name, module in list(sys.modules.items()):
        if module is None or not (
            module_name.startswith("fla.") or module_name == "training.methods.common.ppu_fla_l2norm"
        ):
            continue
        for value in list(vars(module).values()):
            while isinstance(value, (Autotuner, Heuristics)):
                if isinstance(value, Autotuner) and id(value) not in seen:
                    seen.add(id(value))
                    if getattr(value, "shield_jev_kernel_policy", None) != policy:
                        configs = [cfg for cfg in value.configs if cfg.num_warps <= 8]
                        if not configs:
                            raise RuntimeError("PPU kernel has no configuration with at most eight warps")
                        value.configs = configs
                        if inference_only:
                            _strip_dynamic_autotune_keys(value)
                        else:
                            value.early_config_prune = _select_deterministic_config(value.early_config_prune)
                        value.cache.clear()
                        value.shield_jev_kernel_policy = policy
                value = value.fn
    if not seen:
        raise RuntimeError("No PPU FLA autotuners were found")
    return len(seen)
