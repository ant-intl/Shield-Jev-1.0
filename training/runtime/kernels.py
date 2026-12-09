from inspect import unwrap


def install_fast_kernels():
    import torch
    if torch.cuda.get_device_name().startswith('PPU-'):
        from training.methods.shield_jev.runtime import install_kernels
        install_kernels()
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    if hasattr(qwen, 'torch_recurrent_gated_delta_rule'):
        qwen.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
        qwen.torch_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule

        def conv_forward(x, weight, bias=None, activation=None, **kwargs):
            return causal_conv1d_fn(x, weight, bias=bias, activation=activation)

        qwen.causal_conv1d_fn = conv_forward
        qwen.causal_conv1d_update = causal_conv1d_update
    elif not qwen.is_fast_path_available:
        raise RuntimeError('需要原生 FLA 与 causal-conv1d 内核')


def ensure_fast_kernels(device):
    import torch
    if device is None or torch.device(device).type != 'cuda':
        return None
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    active = unwrap(qwen.torch_chunk_gated_delta_rule)
    if active is not unwrap(chunk_gated_delta_rule):
        if not active.__module__.startswith('transformers.models.qwen3_5'):
            raise ValueError('线性注意力使用了未知内核，无法应用公共配置')
        with torch.cuda.device(device):
            install_fast_kernels()
    convolution = qwen.causal_conv1d_fn
    return {'linear': 'fla', 'convolution': convolution.__module__ if convolution is not None else None}
