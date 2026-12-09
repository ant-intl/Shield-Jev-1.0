from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import logging

import torch


_DENSE_BLOCK_REFERENCE = ContextVar('dense_block_attention_reference', default=False)
_MATH_SDPA_REFERENCE = ContextVar('math_sdpa_reference', default=False)
_LINEAR_CONV_LAYOUT = ContextVar('linear_convolution_layout', default=None)
logger = logging.getLogger(__name__)


@contextmanager
def math_sdpa_reference():
    token = _MATH_SDPA_REFERENCE.set(True)
    try:
        yield
    finally:
        _MATH_SDPA_REFERENCE.reset(token)


@contextmanager
def _convolution_layout(channel_last):
    token = _LINEAR_CONV_LAYOUT.set(channel_last)
    try:
        yield
    finally:
        _LINEAR_CONV_LAYOUT.reset(token)


def install_state_chunked_gated_delta_rule(chunk_tokens):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    if type(chunk_tokens) is not int or chunk_tokens < 64 or chunk_tokens % 64:
        raise ValueError('线性注意力分段长度必须为64的正整数倍')
    original = qwen.torch_chunk_gated_delta_rule
    previous = getattr(original, 'jev_state_chunk_tokens', None)
    if previous is not None:
        if previous != chunk_tokens:
            raise ValueError('线性注意力分段长度已经改变')
        return original
    statistics = {'chunked_calls': 0, 'chunks': 0, 'maximum_sequence_length': 0}

    def state_chunked(q, k, v, g, beta, scale=None, initial_state=None,
                      output_final_state=False, use_qk_l2norm_in_kernel=False,
                      cu_seqlens=None, **kwargs):
        length = q.shape[1]
        if (length <= chunk_tokens or _DENSE_BLOCK_REFERENCE.get() or torch.is_grad_enabled()
                or not torch.is_inference_mode_enabled()):
            return original(q, k, v, g, beta, scale=scale, initial_state=initial_state,
                            output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            cu_seqlens=cu_seqlens, **kwargs)
        if cu_seqlens is not None:
            raise ValueError('线性注意力分段仅支持无梯度的等长批量推理')
        if q.ndim != 4 or any(value.shape[:2] != q.shape[:2] for value in (k, v, g, beta)):
            raise ValueError('线性注意力要求一致的批量维度和序列维度')
        output = torch.empty(v.shape, dtype=v.dtype, device=v.device)
        state = initial_state
        # 原生FP32循环状态连接相邻分段，完整序列中的每个位置均参与计算。
        for start in range(0, length, chunk_tokens):
            stop = min(start + chunk_tokens, length)
            current, state = original(
                q[:, start:stop], k[:, start:stop], v[:, start:stop],
                g[:, start:stop], beta[:, start:stop], scale=scale,
                initial_state=state, output_final_state=True,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
            output[:, start:stop] = current
            del current
            statistics['chunks'] += 1
        statistics['chunked_calls'] += 1
        statistics['maximum_sequence_length'] = max(statistics['maximum_sequence_length'], length)
        return output, state if output_final_state else None

    state_chunked.jev_state_chunk_tokens = chunk_tokens
    state_chunked.__wrapped__ = original
    state_chunked.statistics = statistics
    qwen.torch_chunk_gated_delta_rule = state_chunked
    return state_chunked


def install_chunked_attention_output(chunk_tokens):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    if type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError('注意力输出分段token预算必须为正整数')
    original = qwen.Qwen3_5Attention.forward
    previous = getattr(original, 'jev_chunk_tokens', None)
    if previous is not None:
        if previous != chunk_tokens:
            raise ValueError('注意力输出分段token预算已经改变')
        return original
    statistics = {'chunked_calls': 0, 'chunks': 0}

    def chunked(module, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        batch, length, _ = hidden_states.shape
        # 自定义注意力继续调用发布方完整 forward，包括 StartLux 双向读出。
        if (batch * length <= chunk_tokens or _DENSE_BLOCK_REFERENCE.get()
                or module.training or torch.is_grad_enabled()
                or module.config._attn_implementation != 'sdpa'):
            return original(module, hidden_states, position_embeddings, attention_mask,
                            past_key_values=past_key_values, **kwargs)
        input_shape = hidden_states.shape[:-1]
        heads = module.config.num_attention_heads
        kv_heads = module.config.num_key_value_heads
        query = hidden_states.new_empty(batch, length, heads, module.head_dim).transpose(1, 2)
        key = hidden_states.new_empty(batch, length, kv_heads, module.head_dim).transpose(1, 2)
        value = torch.empty_like(key)
        gate = hidden_states.new_empty(batch, length, heads * module.head_dim)
        cos, sin = position_embeddings
        if cos.ndim != 3 or cos.shape[:2] != input_shape or sin.shape != cos.shape:
            raise ValueError('注意力投影分段要求逐位置旋转编码')
        width = max(1, chunk_tokens // batch)
        for start in range(0, length, width):
            stop = min(start + width, length)
            current = hidden_states[:, start:stop]
            shape = (batch, stop - start, -1, module.head_dim)
            q, g = torch.chunk(module.q_proj(current).view(batch, stop - start, -1, module.head_dim * 2), 2, dim=-1)
            q = module.q_norm(q.reshape(shape)).transpose(1, 2)
            k = module.k_norm(module.k_proj(current).view(shape)).transpose(1, 2)
            v = module.v_proj(current).view(shape).transpose(1, 2)
            q, k = qwen.apply_rotary_pos_emb(q, k, cos[:, start:stop], sin[:, start:stop])
            query[:, :, start:stop] = q
            key[:, :, start:stop] = k
            value[:, :, start:stop] = v
            gate[:, start:stop] = g.reshape(batch, stop - start, -1)
            del current, q, k, v, g
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, module.layer_idx)
        if isinstance(attention_mask, BlockAttentionLayout):
            kwargs['jev_reuse_query_output'] = True
        attention, weights = qwen.ALL_ATTENTION_FUNCTIONS['sdpa'](
            module, query, key, value, attention_mask, dropout=0.0, scaling=module.scaling, **kwargs)
        del query, key, value
        attention = attention.reshape(*input_shape, -1).contiguous()
        if gate.shape[-1] < hidden_states.shape[-1]:
            raise ValueError('注意力门控存储不足以容纳输出隐藏维度')
        output = gate[..., :hidden_states.shape[-1]]
        # 完整注意力计算完成后，门控和输出投影按位置独立执行。
        for start in range(0, length, width):
            stop = min(start + width, length)
            current = attention[:, start:stop] * torch.sigmoid(gate[:, start:stop])
            output[:, start:stop] = module.o_proj(current)
            del current
            statistics['chunks'] += 1
        statistics['chunked_calls'] += 1
        return output, weights

    chunked.jev_chunk_tokens = chunk_tokens
    chunked.statistics = statistics
    qwen.Qwen3_5Attention.forward = chunked
    return chunked


def install_chunked_linear_attention(chunk_tokens, config, batch_tokens=32768):
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    if type(chunk_tokens) is not int or chunk_tokens < 64 or chunk_tokens % 64:
        raise ValueError('线性注意力分段长度必须为64的正整数倍')
    if type(batch_tokens) is not int or batch_tokens < 64 or batch_tokens % 64:
        raise ValueError('线性注意力分段批量预算必须为64的正整数倍')
    convolution = qwen.causal_conv1d_fn
    if convolution is not None and not getattr(convolution, 'jev_layout_control', False):
        def native_layout(x, *args, **kwargs):
            layout = _LINEAR_CONV_LAYOUT.get()
            if layout is True and x.stride(1) != 1:
                x = x.transpose(1, 2).contiguous().transpose(1, 2)
            elif layout is False and x.stride(-1) != 1:
                x = x.contiguous()
            return convolution(x, *args, **kwargs)
        native_layout.jev_layout_control = True
        qwen.causal_conv1d_fn = native_layout
    original = qwen.Qwen3_5GatedDeltaNet.forward
    previous = getattr(original, 'jev_chunk_tokens', None)
    if previous is not None:
        if previous != chunk_tokens or original.jev_batch_tokens != batch_tokens:
            raise ValueError('线性注意力分段长度已经改变')
        if original.jev_cache_configuration != _cache_configuration(config):
            raise ValueError('同一推理进程不能混用不同的循环缓存结构')
        return original
    statistics = {'chunked_calls': 0, 'chunks': 0, 'maximum_sequence_length': 0}

    def chunked(module, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if hidden_states.ndim != 3:
            raise ValueError('线性注意力分段要求批量、序列和隐藏维度')
        batch, length = hidden_states.shape[:2]
        batch_width = batch_tokens // 64
        if ((length <= chunk_tokens and batch * length <= batch_tokens and batch <= batch_width)
                or _DENSE_BLOCK_REFERENCE.get() or module.training or torch.is_grad_enabled()):
            return original(module, hidden_states, cache_params=cache_params,
                            attention_mask=attention_mask, **kwargs)
        if kwargs.get('cu_seq_lens_q') is not None:
            raise ValueError('线性注意力分段仅支持无梯度的等长批量推理')
        if attention_mask is not None and attention_mask.shape != hidden_states.shape[:2]:
            raise ValueError('线性注意力分段要求二维填充掩码')
        if cache_params is not None and batch > batch_width:
            raise ValueError('已有循环缓存的批量超过分段预算')
        channel_last = cache_params is None or not cache_params.has_previous_state(module.layer_idx)
        output = torch.empty_like(hidden_states)
        for first in range(0, batch, batch_width):
            last = min(first + batch_width, batch)
            cache = DynamicCache(config=config) if cache_params is None else cache_params
            width = min(chunk_tokens, max(64, batch_tokens // (last - first) // 64 * 64))
            start = 0
            while start < length:
                stop = min(start + width, length)
                if length - stop == 1:
                    stop -= 1
                mask = attention_mask[first:last, start:stop] if attention_mask is not None else None
                # 原生缓存同时保留卷积左侧上下文和FP32循环状态。
                with _convolution_layout(channel_last):
                    current = original(module, hidden_states[first:last, start:stop], cache_params=cache,
                                       attention_mask=mask, **kwargs)
                output[first:last, start:stop] = current
                del current
                statistics['chunks'] += 1
                start = stop
        statistics['chunked_calls'] += 1
        statistics['maximum_sequence_length'] = max(statistics['maximum_sequence_length'], length)
        return output

    chunked.jev_chunk_tokens = chunk_tokens
    chunked.jev_batch_tokens = batch_tokens
    chunked.jev_cache_configuration = _cache_configuration(config)
    chunked.statistics = statistics
    qwen.Qwen3_5GatedDeltaNet.forward = chunked
    return chunked


def _cache_configuration(config):
    from .optimization import configuration_value, text_configuration
    text = text_configuration(config)
    return {name: configuration_value(text, name) for name in (
        'num_hidden_layers', 'layer_types', 'hidden_size', 'num_attention_heads', 'num_key_value_heads',
        'head_dim', 'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
        'linear_value_head_dim', 'linear_conv_kernel_dim')}


@contextmanager
def dense_block_attention_reference():
    token = _DENSE_BLOCK_REFERENCE.set(True)
    try:
        yield
    finally:
        _DENSE_BLOCK_REFERENCE.reset(token)


_BATCHED_MASK_ELEMENT_LIMIT = 16 * 1024 * 1024


def inference_block_masks(blocks, valid, width):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    installed = getattr(qwen.ALL_ATTENTION_FUNCTIONS['sdpa'], 'jev_query_chunk_size', None)
    if torch.is_grad_enabled() or _DENSE_BLOCK_REFERENCE.get() or installed is None:
        return None
    layout = BlockAttentionLayout(blocks.masked_fill(~valid, -1), valid, width, 0)
    return {'full_attention': layout, 'linear_attention': valid.long()}


def inference_block_masks_from_spans(prefixes, lengths, width, device, *, query_offset=0):
    """Build BlockAttentionLayout directly from Python spans with zero GPU->CPU sync."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    installed = getattr(qwen.ALL_ATTENTION_FUNCTIONS['sdpa'], 'jev_query_chunk_size', None)
    if torch.is_grad_enabled() or _DENSE_BLOCK_REFERENCE.get() or installed is None:
        return None
    query_length = width - query_offset
    layout = BlockAttentionLayout.from_spans(prefixes, lengths, width, query_offset=query_offset)
    if all(length == width for length in lengths):
        linear_mask = None
    else:
        pos = torch.arange(query_offset, width, device=device)[None, :]
        linear_mask = (pos < torch.tensor(lengths, device=device)[:, None]).long()
    return {'full_attention': layout, 'linear_attention': linear_mask}


def training_block_masks_from_spans(prefixes, lengths, width, device, *, query_offset=0):
    """Build differentiable BlockAttentionLayout from spans for FlashAttention-2 training."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    installed = getattr(qwen.ALL_ATTENTION_FUNCTIONS['sdpa'], 'jev_query_chunk_size', None)
    if _DENSE_BLOCK_REFERENCE.get() or installed is None:
        return None
    layout = BlockAttentionLayout.from_spans(
        prefixes, lengths, width, query_offset=query_offset, differentiable=True
    )
    if all(length == width for length in lengths):
        linear_mask = None
    else:
        pos = torch.arange(query_offset, width, device=device)[None, :]
        linear_mask = (pos < torch.tensor(lengths, device=device)[:, None]).long()
    return {'full_attention': layout, 'linear_attention': linear_mask}


_FLASH_VARLEN_FN = False


def _get_flash_attn_varlen():
    global _FLASH_VARLEN_FN
    if _FLASH_VARLEN_FN is False:
        import os
        if os.environ.get('SHIELD_JEV_FLASH_VARLEN', '1') == '0':
            _FLASH_VARLEN_FN = None
        else:
            try:
                from flash_attn import flash_attn_varlen_func
                _FLASH_VARLEN_FN = flash_attn_varlen_func
            except Exception:
                _FLASH_VARLEN_FN = None
    return _FLASH_VARLEN_FN


def install_training_block_attention(device=None):
    """Install differentiable BlockAttentionLayout SDPA dispatch for training."""
    from .optimization import InferencePolicy
    chunk_size = InferencePolicy.resolve(device=device).query_chunk_tokens
    return install_query_chunked_sdpa(chunk_size)


class BlockAttentionLayout:
    def __init__(self, block_ids, padding_mask, query_length, query_offset, *, differentiable=False):
        if block_ids.ndim != 2 or query_offset < 0:
            raise ValueError('分区注意力要求二维分区标识和有效查询偏移')
        batch, width = block_ids.shape
        if query_offset + query_length != width:
            raise ValueError('分区标识必须包含缓存前缀及当前完整查询')
        if padding_mask is not None:
            if padding_mask.shape != block_ids.shape or not torch.equal(padding_mask.bool(), block_ids >= 0):
                raise ValueError('注意力填充范围与原生分区标识不同')
        self.shape = (batch, 1, query_length, width)
        self.query_offset = query_offset
        self.differentiable = differentiable
        self.rows = []
        self.pad_ranges = []
        for row in block_ids:
            labels, counts = torch.unique_consecutive(row, return_counts=True)
            labels, counts = labels.tolist(), counts.tolist()
            valid = labels[:-1] if labels[-1] == -1 else labels
            if not valid or any(label < 0 for label in valid) or any(a >= b for a, b in zip(valid, valid[1:])):
                raise ValueError('原生注意力分区必须递增排列，填充只能位于末尾')
            segments, pads, start = [], [], 0
            for label, count in zip(labels, counts, strict=True):
                stop = start + count
                begin_query = max(start, query_offset) - query_offset
                end_query = stop - query_offset
                if end_query > begin_query:
                    if label == -1:
                        # Padding positions are never read by valid tokens or readout; skip SDPA.
                        pads.append((begin_query, end_query))
                    else:
                        segments.append((begin_query, end_query, stop))
                start = stop
            self.rows.append(segments)
            self.pad_ranges.append(pads)

    @classmethod
    def from_spans(cls, prefixes, lengths, width, *, query_offset=0, differentiable=False):
        """Construct directly from per-row (prefix, length) spans with no GPU->CPU synchronization."""
        if query_offset < 0 or query_offset >= width:
            raise ValueError('分区注意力查询偏移超出总宽度')
        if len(prefixes) != len(lengths) or not lengths:
            raise ValueError('分区注意力前缀和长度列表不一致或为空')
        batch = len(lengths)
        query_length = width - query_offset
        self = cls.__new__(cls)
        self.shape = (batch, 1, query_length, width)
        self.query_offset = query_offset
        self.differentiable = differentiable
        self.rows = []
        self.pad_ranges = []
        for prefix, length in zip(prefixes, lengths, strict=True):
            if not (0 <= prefix <= length <= width) or length == 0:
                raise ValueError(f'无效分区边界：prefix={prefix}, length={length}, width={width}')
            segments = []
            pads = []
            # Block 0: [0, prefix)
            if prefix > 0:
                b0 = max(0, query_offset) - query_offset
                e0 = prefix - query_offset
                if e0 > b0:
                    segments.append((b0, e0, prefix))
            # Block 1: [prefix, length)
            if length > prefix:
                b1 = max(prefix, query_offset) - query_offset
                e1 = length - query_offset
                if e1 > b1:
                    segments.append((b1, e1, length))
            # Padding: [length, width)
            if width > length:
                bp = max(length, query_offset) - query_offset
                ep = width - query_offset
                if ep > bp:
                    pads.append((bp, ep))
            self.rows.append(segments)
            self.pad_ranges.append(pads)
        return self

    def _batched_additive_mask(self, device, dtype):
        batch, _, qlen, klen = self.shape
        allow = torch.zeros((batch, 1, qlen, klen), dtype=torch.bool, device=device)
        for row, (segments, pads) in enumerate(zip(self.rows, self.pad_ranges, strict=True)):
            for begin, end, key_end in segments:
                allow[row, 0, begin:end, :key_end] = True
            for begin, end in pads:
                # Give padding queries a single valid key (index 0) so softmax is finite; outputs are zeroed.
                allow[row, 0, begin:end, 0] = True
        mask = torch.zeros((batch, 1, qlen, klen), dtype=dtype, device=device)
        mask.masked_fill_(~allow, torch.finfo(dtype).min)
        return mask

    def _build_varlen_plan(self, device):
        cache = getattr(self, '_varlen_plans', None)
        if cache is None:
            cache = {}
            self._varlen_plans = cache
        if device in cache:
            return cache[device]
        batch, _, qlen, klen = self.shape
        if self.query_offset != 0 or qlen != klen:
            cache[device] = None
            return None
        # Validate 1- or 2-block contiguous span structure starting at 0.
        for segs in self.rows:
            if not (1 <= len(segs) <= 2):
                cache[device] = None
                return None
            if segs[0][0] != 0 or segs[0][2] != segs[0][1]:
                cache[device] = None
                return None
            if len(segs) == 2 and (segs[1][0] != segs[0][1] or segs[1][2] != segs[1][1]):
                cache[device] = None
                return None

        # Zero-copy fast path: single unpadded full-bidirectional sequence.
        if batch == 1 and len(self.rows[0]) == 1 and self.rows[0][0][1] == qlen:
            cu = torch.tensor([0, qlen], dtype=torch.int32, device=device)
            plan = {'direct_single': True, 'cu': cu, 'max_s': qlen}
            cache[device] = plan
            return plan

        q0_chunks = []
        cu0 = [0]
        max_s0 = 0
        q1_chunks = []
        kv_chunks = []
        cu_q1 = [0]
        cu_kv = [0]
        max_q1 = 0
        max_kv = 0
        for row_idx, segs in enumerate(self.rows):
            base = row_idx * qlen
            if len(segs) == 2:
                b0, e0, _ = segs[0]
                b1, e1, ke1 = segs[1]
                q0_chunks.append(torch.arange(base + b0, base + e0, dtype=torch.long, device=device))
                s0 = e0 - b0
                cu0.append(cu0[-1] + s0)
                if s0 > max_s0:
                    max_s0 = s0
                q1_chunks.append(torch.arange(base + b1, base + e1, dtype=torch.long, device=device))
                kv_chunks.append(torch.arange(base, base + ke1, dtype=torch.long, device=device))
                sq1 = e1 - b1
                cu_q1.append(cu_q1[-1] + sq1)
                cu_kv.append(cu_kv[-1] + ke1)
                if sq1 > max_q1:
                    max_q1 = sq1
                if ke1 > max_kv:
                    max_kv = ke1
            else:
                b0, e0, ke0 = segs[0]
                q1_chunks.append(torch.arange(base + b0, base + e0, dtype=torch.long, device=device))
                kv_chunks.append(torch.arange(base, base + ke0, dtype=torch.long, device=device))
                sq1 = e0 - b0
                cu_q1.append(cu_q1[-1] + sq1)
                cu_kv.append(cu_kv[-1] + ke0)
                if sq1 > max_q1:
                    max_q1 = sq1
                if ke0 > max_kv:
                    max_kv = ke0

        plan = {
            'direct_single': False,
            'has_b0': bool(q0_chunks),
            'q0_idx': torch.cat(q0_chunks) if q0_chunks else None,
            'cu0': torch.tensor(cu0, dtype=torch.int32, device=device) if q0_chunks else None,
            'max_s0': max_s0,
            'q1_idx': torch.cat(q1_chunks),
            'kv_idx': torch.cat(kv_chunks),
            'cu_q1': torch.tensor(cu_q1, dtype=torch.int32, device=device),
            'cu_kv': torch.tensor(cu_kv, dtype=torch.int32, device=device),
            'max_q1': max_q1,
            'max_kv': max_kv,
        }
        cache[device] = plan
        return plan

    def _forward_flash_varlen(self, query, key, value, scaling):
        flash_varlen = _get_flash_attn_varlen()
        if (flash_varlen is None or query.device.type != 'cuda'
                or query.dtype not in (torch.bfloat16, torch.float16)
                or _MATH_SDPA_REFERENCE.get()):
            return None
        if query.shape[1] % key.shape[1] != 0 or query.shape[-1] != value.shape[-1] or query.shape[-1] > 256:
            return None
        plan = self._build_varlen_plan(query.device)
        if plan is None:
            return None
        batch, h_q, qlen, head_dim = query.shape
        h_kv = key.shape[1]
        det = torch.are_deterministic_algorithms_enabled()
        if plan['direct_single']:
            q_in = query[0].transpose(0, 1).contiguous()
            k_in = key[0].transpose(0, 1).contiguous()
            v_in = value[0].transpose(0, 1).contiguous()
            out = flash_varlen(
                q_in, k_in, v_in,
                plan['cu'], plan['cu'], plan['max_s'], plan['max_s'],
                dropout_p=0.0, softmax_scale=scaling, causal=False, deterministic=det,
            )
            return out.unsqueeze(0)

        q_flat = query.transpose(1, 2).reshape(batch * qlen, h_q, head_dim)
        k_flat = key.transpose(1, 2).reshape(batch * qlen, h_kv, head_dim)
        v_flat = value.transpose(1, 2).reshape(batch * qlen, h_kv, head_dim)

        out_flat = query.new_zeros(batch * qlen, h_q, head_dim)
        if plan['has_b0']:
            q0_idx = plan['q0_idx']
            out0 = flash_varlen(
                q_flat.index_select(0, q0_idx),
                k_flat.index_select(0, q0_idx),
                v_flat.index_select(0, q0_idx),
                plan['cu0'], plan['cu0'], plan['max_s0'], plan['max_s0'],
                dropout_p=0.0, softmax_scale=scaling, causal=False, deterministic=det,
            )
            out_flat = out_flat.index_copy(0, q0_idx, out0)

        q1_idx = plan['q1_idx']
        kv_idx = plan['kv_idx']
        out1 = flash_varlen(
            q_flat.index_select(0, q1_idx),
            k_flat.index_select(0, kv_idx),
            v_flat.index_select(0, kv_idx),
            plan['cu_q1'], plan['cu_kv'], plan['max_q1'], plan['max_kv'],
            dropout_p=0.0, softmax_scale=scaling, causal=False, deterministic=det,
        )
        out_flat = out_flat.index_copy(0, q1_idx, out1)
        return out_flat.view(batch, qlen, h_q, head_dim)

    def forward(self, original, module, query, key, value, chunk_size, scaling, kwargs, reuse_query_output=False):
        if query.shape[0] != self.shape[0] or query.shape[-2] != self.shape[-2] or key.shape[-2] != self.shape[-1]:
            raise ValueError('注意力张量与完整分区范围不同')
        if reuse_query_output and query.shape[-1] != value.shape[-1]:
            raise ValueError('复用注意力输出要求一致的查询和值维度')
        if self.differentiable and not reuse_query_output:
            try:
                varlen_out = self._forward_flash_varlen(query, key, value, scaling)
                if varlen_out is not None:
                    return varlen_out, None
            except RuntimeError:
                pass
        batch, _, qlen, klen = self.shape
        if query.device.type == 'cuda':
            from torch.nn.attention import SDPBackend, sdpa_kernel
            backends = ([SDPBackend.MATH] if _MATH_SDPA_REFERENCE.get()
                        else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
            kernels = sdpa_kernel(backends)
        else:
            kernels = nullcontext()

        # Fast path for multi-sequence batches whose 4D mask fits comfortably in memory:
        # execute ONE batched SDPA kernel instead of 2*B sequential batch=1 kernel launches.
        if (batch > 1 and not self.differentiable
                and batch * qlen * klen <= _BATCHED_MASK_ELEMENT_LIMIT):
            try:
                attn_mask = self._batched_additive_mask(query.device, query.dtype)
                with kernels:
                    values, weights = original(
                        module, query, key, value, attn_mask,
                        dropout=0., scaling=scaling, is_causal=False, **kwargs)
                if weights is not None:
                    raise ValueError('SDPA返回了未请求的注意力权重')
                for row, pads in enumerate(self.pad_ranges):
                    for begin, end in pads:
                        values[row:row + 1, begin:end].zero_()
                return values, None
            except RuntimeError:
                # Fall back to exact segment loop if a device backend rejects 4D bias alignment.
                pass

        output = query.transpose(1, 2) if reuse_query_output else query.new_empty(
            query.shape[0], query.shape[-2], query.shape[1], value.shape[-1])
        # 每个查询分区读取全部先前分区及自身分区，保留原生双向分区规则。
        with kernels:
            for row, (segments, pads) in enumerate(zip(self.rows, self.pad_ranges, strict=True)):
                for begin, end, key_end in segments:
                    key_block = key[row:row + 1, :, :key_end]
                    value_block = value[row:row + 1, :, :key_end]
                    if key_block.stride(-1) != 1:
                        key_block = key_block.contiguous()
                    if value_block.stride(-1) != 1:
                        value_block = value_block.contiguous()
                    for start in range(begin, end, chunk_size):
                        stop = min(start + chunk_size, end)
                        query_block = query[row:row + 1, :, start:stop]
                        if query_block.stride(-1) != 1:
                            query_block = query_block.contiguous()
                        current_key, current_value = key_block, value_block
                        if stop - start == 1 and query_block.shape[1] != key_block.shape[1]:
                            if query_block.shape[1] % key_block.shape[1]:
                                raise ValueError('查询头数量必须是KV头数量的整数倍')
                            groups = query_block.shape[1] // key_block.shape[1]
                            current_key = key_block.repeat_interleave(groups, dim=1).contiguous()
                            current_value = value_block.repeat_interleave(groups, dim=1).contiguous()
                        logger.debug('SDPA query=%s key=%s value=%s strides=%s/%s/%s',
                                     tuple(query_block.shape), tuple(current_key.shape), tuple(current_value.shape),
                                     query_block.stride(), current_key.stride(), current_value.stride())
                        try:
                            values, weights = original(module, query_block, current_key, current_value, None,
                                dropout=0., scaling=scaling, is_causal=False, **kwargs)
                        except RuntimeError:
                            values, weights = original(
                                module, query_block.contiguous(), current_key.contiguous(),
                                current_value.contiguous(), None,
                                dropout=0., scaling=scaling, is_causal=False, **kwargs)
                        if weights is not None:
                            raise ValueError('SDPA返回了未请求的注意力权重')
                        output[row:row + 1, start:stop] = values
                if not reuse_query_output:
                    for begin, end in pads:
                        output[row:row + 1, begin:end].zero_()
        return output, None


def install_query_chunked_sdpa(chunk_size):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    if chunk_size < 1:
        raise ValueError('注意力查询分块大小必须为正数')
    original = qwen.ALL_ATTENTION_FUNCTIONS['sdpa']
    previous = getattr(original, 'jev_query_chunk_size', None)
    if previous is not None:
        if previous != chunk_size:
            raise ValueError('注意力查询分块设置已经改变')
        return original
    statistics = {'chunked_calls': 0, 'query_chunks': 0, 'maximum_query_length': 0,
                  'block_calls': 0, 'maximum_key_length': 0}
    original_mask = qwen.create_causal_mask

    def fused_sdpa(module, query, key, value, attention_mask, **kwargs):
        if query.device.type == 'cuda':
            from torch.nn.attention import SDPBackend, sdpa_kernel
            backends = ([SDPBackend.MATH] if _MATH_SDPA_REFERENCE.get()
                        else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
            context = sdpa_kernel(backends)
        else:
            context = nullcontext()
        with context:
            return original(module, query, key, value, attention_mask, **kwargs)

    def create_causal_mask(*args, **kwargs):
        blocks = kwargs.get('block_sequence_ids')
        if blocks is None or _DENSE_BLOCK_REFERENCE.get() or not torch.is_inference_mode_enabled():
            return original_mask(*args, **kwargs)
        if args or kwargs.get('or_mask_function') is not None or kwargs.get('and_mask_function') is not None:
            raise ValueError('分区注意力不接受额外的掩码规则')
        config = kwargs['config']
        if config._attn_implementation != 'sdpa':
            raise ValueError('分区注意力要求SDPA实现')
        cache = kwargs.get('past_key_values')
        offset = cache.get_seq_length() if cache is not None else 0
        return BlockAttentionLayout(blocks, kwargs.get('attention_mask'), kwargs['inputs_embeds'].shape[1], offset)

    def chunked_sdpa(module, query, key, value, attention_mask, dropout=0., scaling=None,
                     is_causal=None, **kwargs):
        length = query.shape[-2]
        reuse_query_output = kwargs.pop('jev_reuse_query_output', False)
        if isinstance(attention_mask, BlockAttentionLayout) and attention_mask.differentiable:
            if dropout != 0. or kwargs.get('position_bias') is not None or reuse_query_output:
                raise ValueError('可微分区注意力要求无 dropout、无额外位置偏置及独立输出存储')
            return attention_mask.forward(
                fused_sdpa, module, query, key, value, max(chunk_size, length), scaling, kwargs
            )
        if _DENSE_BLOCK_REFERENCE.get() or module.training or torch.is_grad_enabled():
            return original(module, query, key, value, attention_mask, dropout=dropout,
                            scaling=scaling, is_causal=is_causal, **kwargs)
        if isinstance(attention_mask, BlockAttentionLayout):
            if module.training or torch.is_grad_enabled() or dropout != 0. or kwargs.get('position_bias') is not None:
                raise ValueError('分区注意力仅支持无梯度、无额外位置偏置的推理')
            result = attention_mask.forward(fused_sdpa, module, query, key, value, chunk_size, scaling, kwargs,
                                            reuse_query_output=reuse_query_output)
            statistics['block_calls'] += 1
            statistics['maximum_query_length'] = max(statistics['maximum_query_length'], length)
            statistics['maximum_key_length'] = max(statistics['maximum_key_length'], key.shape[-2])
            return result
        if reuse_query_output:
            raise ValueError('复用查询存储要求完整分区注意力布局')
        # 原生 SDPA 通过 is_causal 处理隐式掩码，可直接使用融合内核。
        # 保留整个查询的位置关系，尤其是缓存解码和无掩码的双向注意力。
        if length <= chunk_size or attention_mask is None or is_causal is True:
            return fused_sdpa(module, query, key, value, attention_mask, dropout=dropout,
                            scaling=scaling, is_causal=is_causal, **kwargs)
        if module.training or torch.is_grad_enabled() or dropout != 0.:
            raise ValueError('注意力查询分块仅用于无梯度推理')
        if kwargs.get('position_bias') is not None:
            raise ValueError('当前评测不接受额外的位置偏置')
        if attention_mask.shape[-2] not in (1, length):
            raise ValueError('注意力mask查询维度不同')
        outputs = []
        for start in range(0, length, chunk_size):
            stop = min(start + chunk_size, length)
            mask = attention_mask if attention_mask.shape[-2] == 1 else attention_mask[..., start:stop, :]
            output, weights = fused_sdpa(module, query[..., start:stop, :], key, value, mask,
                                       dropout=0., scaling=scaling, is_causal=False, **kwargs)
            if weights is not None:
                raise ValueError('SDPA返回了未请求的注意力权重')
            outputs.append(output)
        statistics['chunked_calls'] += 1
        statistics['query_chunks'] += len(outputs)
        statistics['maximum_query_length'] = max(statistics['maximum_query_length'], length)
        return torch.cat(outputs, dim=1), None

    chunked_sdpa.jev_query_chunk_size = chunk_size
    chunked_sdpa.statistics = statistics
    qwen.create_causal_mask = create_causal_mask
    qwen.ALL_ATTENTION_FUNCTIONS.register('sdpa', chunked_sdpa)
    return chunked_sdpa
