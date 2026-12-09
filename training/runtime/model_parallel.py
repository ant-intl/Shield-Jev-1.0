import json

import torch

from .optimization import InferencePolicy, configuration_value, text_configuration


def install_chunked_pointwise(chunk_tokens):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from .inference_attention import _DENSE_BLOCK_REFERENCE
    if type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError('逐位置计算的分段token预算必须为正整数')

    def install(layer):
        original = layer.forward
        previous = getattr(original, 'jev_chunk_tokens', None)
        if previous is not None:
            if previous != chunk_tokens:
                raise ValueError('逐位置计算的分段token预算已经改变')
            return original
        statistics = {'chunked_calls': 0, 'chunks': 0}

        def chunked(module, hidden):
            if hidden.ndim < 2:
                raise ValueError('逐位置分段要求序列和隐藏维度')
            batch, length = (1, hidden.shape[0]) if hidden.ndim == 2 else hidden.shape[:2]
            if (batch * length <= chunk_tokens or _DENSE_BLOCK_REFERENCE.get()
                    or module.training or torch.is_grad_enabled()):
                return original(module, hidden)
            width = max(1, chunk_tokens // batch)
            output = torch.empty_like(hidden)
            # MLP和RMSNorm的各位置独立计算，保留全部位置及原始权重。
            for start in range(0, length, width):
                stop = min(start + width, length)
                selection = slice(start, stop) if hidden.ndim == 2 else (slice(None), slice(start, stop))
                output[selection] = original(module, hidden[selection])
                statistics['chunks'] += 1
            statistics['chunked_calls'] += 1
            return output

        chunked.jev_chunk_tokens = chunk_tokens
        chunked.statistics = statistics
        layer.forward = chunked
        return chunked

    return {layer.__name__: install(layer) for layer in (qwen.Qwen3_5MLP, qwen.Qwen3_5RMSNorm)}


def configure_inference_chunking(config, *, chunk_attention_output=True, settings=None, device=None):
    from dataclasses import asdict
    from .inference_attention import (
        install_chunked_attention_output, install_chunked_linear_attention,
        install_query_chunked_sdpa, install_state_chunked_gated_delta_rule,
    )
    text = text_configuration(config)
    architecture = configuration_value(text, 'model_type')
    if architecture != 'qwen3_5_text':
        if settings:
            raise ValueError(f'当前架构没有公共推理分段实现：{architecture}')
        return {'architecture': architecture, 'status': 'native'}
    from importlib.metadata import version
    transformers_version = version('transformers')
    if transformers_version not in ('5.8.0', '5.17.0'):
        raise RuntimeError(f'公共推理分段要求 Transformers 5.8.0 或 5.17.0，实际为 {transformers_version}')
    from .kernels import ensure_fast_kernels
    kernels = ensure_fast_kernels(device)
    policy = InferencePolicy.resolve(settings, device=device)
    query = install_query_chunked_sdpa(policy.query_chunk_tokens)
    pointwise = install_chunked_pointwise(policy.pointwise_chunk_tokens)
    attention = install_chunked_attention_output(policy.pointwise_chunk_tokens) if chunk_attention_output else None
    state = install_state_chunked_gated_delta_rule(policy.linear_chunk_tokens)
    linear = install_chunked_linear_attention(policy.linear_chunk_tokens, text, policy.linear_batch_tokens)
    report = {'architecture': architecture, 'status': 'configured', 'policy': asdict(policy),
              'kernels': kernels,
              'attention_output': 'native-sdpa-only' if attention else 'publisher',
              'cuda_sdpa': 'flash-or-efficient',
              'attention_projection': attention.statistics if attention else None,
              'query': query.statistics, 'linear': linear.statistics, 'state': state.statistics,
              'pointwise': {name: function.statistics for name, function in pointwise.items()}}
    print(json.dumps({'event': 'inference_optimization', **report}), flush=True)
    return report


def distribute_inference_model(model, devices, *, settings=None):
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.hooks import remove_hook_from_module
    from accelerate.utils import get_balanced_memory
    configure_inference_chunking(model.config, settings=settings, device=devices[0])
    indices = [torch.device(device).index for device in devices]
    if (len(indices) < 2 or len(set(indices)) != len(indices)
            or any(index is None or not 0 <= index < torch.cuda.device_count() for index in indices)):
        raise ValueError('模型分布需要至少两个互不重复的可用 CUDA 设备')
    if any(parameter.device.type != 'cpu' for parameter in model.parameters()):
        raise ValueError('模型分布要求先在 CPU 加载完整原始权重')
    remove_hook_from_module(model, recurse=True)
    if hasattr(model, 'hf_device_map'):
        delattr(model, 'hf_device_map')
    limits = {index: int(torch.cuda.mem_get_info(index)[0] * 0.75) for index in indices}
    no_split = model._no_split_modules
    memory = get_balanced_memory(model, max_memory=limits, no_split_module_classes=no_split)
    placement = infer_auto_device_map(model, max_memory=memory, no_split_module_classes=no_split)
    if any(device not in indices for device in placement.values()):
        raise MemoryError('完整模型无法放入指定设备，需要增加设备数量')
    skipped = model._skip_keys_device_placement
    if isinstance(skipped, str):
        skipped = [skipped]
    model = dispatch_model(model, device_map=placement, main_device=devices[0],
                           skip_keys=[*(skipped or []), 'logits_to_keep'], force_hooks=True)
    print(json.dumps({'event': 'model_distributed', 'devices': devices, 'device_map': placement,
                      'memory_limits': memory}, ensure_ascii=False), flush=True)
    return model
