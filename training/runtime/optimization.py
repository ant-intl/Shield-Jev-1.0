from dataclasses import asdict, dataclass, fields
import os


INFERENCE_ENV = {
    'query_chunk_tokens': 'JEV_EVAL_SDPA_QUERY_CHUNK',
    'linear_chunk_tokens': 'JEV_EVAL_LINEAR_CHUNK_TOKENS',
    'linear_batch_tokens': 'JEV_EVAL_LINEAR_BATCH_TOKENS',
    'pointwise_chunk_tokens': 'JEV_EVAL_POINTWISE_CHUNK_TOKENS',
}


_LARGE_VRAM_BYTES = 40 * (1024 ** 3)
_LARGE_VRAM_DEFAULTS = {
    'query_chunk_tokens': 8192,
    'linear_chunk_tokens': 16384,
    'linear_batch_tokens': 32768,
    'pointwise_chunk_tokens': 32768,
}


def _device_vram_defaults(device):
    if device is None:
        return {}
    try:
        import torch
        target = torch.device(device)
        if target.type != 'cuda' or not torch.cuda.is_available():
            return {}
        total = torch.cuda.get_device_properties(target).total_memory
        if total >= _LARGE_VRAM_BYTES:
            return dict(_LARGE_VRAM_DEFAULTS)
    except Exception:
        return {}
    return {}


@dataclass(frozen=True)
class InferencePolicy:
    query_chunk_tokens: int = 1024
    linear_chunk_tokens: int = 4096
    linear_batch_tokens: int = 8192
    pointwise_chunk_tokens: int = 4096

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f'推理分段预算必须为正整数：{name}')
        for name in ('linear_chunk_tokens', 'linear_batch_tokens'):
            if getattr(self, name) % 64:
                raise ValueError(f'线性注意力预算必须为 64 的整数倍：{name}')

    @classmethod
    def resolve(cls, settings=None, *, device=None):
        settings = {} if settings is None else dict(settings)
        unknown = set(settings) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f'未知推理优化参数：{sorted(unknown)}')
        for name, variable in INFERENCE_ENV.items():
            if variable in os.environ:
                value = int(os.environ[variable])
                if name in settings and settings[name] != value:
                    raise ValueError(f'模型优化配置与环境变量冲突：{name} / {variable}')
                settings[name] = value
        # On 40+ GiB GPUs (L20 48G, A100/A800 80G, PPU 96G), avoid unnecessary over-chunking
        # on regular batches while preserving full 250K-token headroom.
        for name, value in _device_vram_defaults(device).items():
            settings.setdefault(name, value)
        return cls(**settings)


@dataclass(frozen=True)
class TrainingMemoryPolicy:
    batch_token_budget: int = 16384
    outer_checkpoint_tokens: int = 32768
    layer_checkpoint_tokens: int = 4096

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in asdict(self).values()):
            raise ValueError('训练 token 预算和重算阈值必须为正整数')

    def outer_checkpoint(self, packs, training):
        retained = sum(len(pack) * max(len(entry[2]) for entry in pack) for pack in packs)
        return training and len(packs) > 1 and retained > self.outer_checkpoint_tokens

    def layer_checkpoint(self, padded_tokens):
        return padded_tokens > self.layer_checkpoint_tokens


def text_configuration(config):
    if isinstance(config, dict):
        return config.get('text_config', config)
    return config.get_text_config() if hasattr(config, 'get_text_config') else config


def configuration_value(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description='使用正式模型与配置中的真实原题验证公共推理优化')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--rows-per-kind', type=int, default=2)
    parser.add_argument('--dense-reference', action='store_true')
    parser.add_argument('--no-warmup', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from evaluators.unified_config import load_config, write_json
    from evaluators.unified_runtime import runtime_environment, validate_batch
    from training.runtime.experiment_paths import experiment_output
    output = experiment_output(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    if len(config['models']) != 1:
        raise ValueError('优化验证要求配置中恰好包含一个模型')
    if not args.worker:
        import subprocess
        import sys
        executable, environment = runtime_environment(config, config['models'][0], output.parent)
        subprocess.run([executable, '-u', '-m', 'training.runtime.optimization',
                        *sys.argv[1:], '--worker'], env=environment, check=True)
        return
    report = validate_batch(config, args.rows_per_kind, args.dense_reference, warmup=not args.no_warmup)
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
