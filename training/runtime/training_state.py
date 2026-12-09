import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from training.data.prepare_v5_abstention import sha256


def random_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'device': torch.cuda.get_rng_state(device).cpu() if torch.device(device).type != 'cpu' else None}


def restore_random_state(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.device(device).type != 'cpu':
        torch.cuda.set_rng_state(state['device'], device)


def capture_training_state(optimizer, scheduler, model, method, completed_step, device):
    world = dist.get_world_size()
    states = [None] * world
    dist.all_gather_object(states, random_state(device))
    if dist.get_rank() != 0:
        return None
    return {'protocol': 'v5-training-state-v1', 'step': completed_step,
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'random_states': states, 'world_size': world,
            'parameter_names': [name for name, value in model.named_parameters() if value.requires_grad],
            'method_state': method.training_identity(),
            'method_runtime': method.state_dict() if hasattr(method, 'state_dict') else None}


def restore_training_state(path, optimizer, scheduler, model, method, device):
    path = Path(path)
    metadata = json.loads((path / 'checkpoint.json').read_text())
    state_path = path / 'training_state.pt'
    if metadata.get('training_identity', {}).get('protocol') == 'file-stat-v1':
        from training.data.storage import file_identity
        actual = file_identity(state_path)
        if any(actual[key] != expected for key, expected in metadata['training_state_identity'].items()):
            raise ValueError('训练状态文件身份不一致')
    elif sha256(state_path) != metadata['training_state_sha256']:
        raise ValueError('训练状态文件哈希不一致')
    state = torch.load(state_path, map_location='cpu', weights_only=False)
    names = [name for name, value in model.named_parameters() if value.requires_grad]
    if (state['protocol'] != 'v5-training-state-v1' or state['step'] != method.args.start_step
            or state['world_size'] != dist.get_world_size() or state['parameter_names'] != names
            or state['method_state'] != method.training_identity()):
        raise ValueError('训练状态与当前模型、采样计划或训练范围不一致')
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    if state.get('method_runtime') is not None:
        method.load_state_dict(state['method_runtime'])
    restore_random_state(state['random_states'][dist.get_rank()], device)
    return state
