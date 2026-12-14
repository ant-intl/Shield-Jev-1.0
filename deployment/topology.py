"""Resolve cluster node-level rendezvous (MASTER_ADDR/PORT or TF_CONFIG) into torchrun arguments."""
import argparse
import json
import os
from urllib.parse import urlsplit


def resolve(env, nodes, devices):
    if nodes == 1:
        return 0, '127.0.0.1', int(env.get('MASTER_PORT', '29500'))
    rank = None
    address = env.get('MASTER_ADDR')
    port = env.get('MASTER_PORT')
    if env.get('TF_CONFIG'):
        config = json.loads(env['TF_CONFIG'])
        cluster, task = config['cluster'], config['task']
        leaders = cluster.get('chief', []) or cluster.get('master', [])
        workers = cluster.get('worker', [])
        if len(leaders) > 1 or len(leaders) + len(workers) != nodes:
            raise ValueError('TF_CONFIG does not match the requested node count')
        role, index = task['type'], int(task['index'])
        if role in ('master', 'chief') and leaders and index == 0:
            rank = 0
        elif role == 'worker' and 0 <= index < len(workers):
            rank = len(leaders) + index
        else:
            raise ValueError('Unknown training role in TF_CONFIG')
        first = urlsplit('//' + (leaders or workers)[0])
        address, port = address or first.hostname, port or first.port
    injected = env.get('NODE_RANK') or env.get('GROUP_RANK')
    if injected is None and env.get('RANK') is not None:
        raw = int(env['RANK'])
        population = int(env.get('WORLD_SIZE', nodes))
        if population == nodes:
            injected = raw
        elif population == nodes * devices and raw % devices == 0:
            injected = raw // devices
        elif rank is None:
            raise ValueError('Ambiguous node rank supplied by the PyTorch runtime')
    if injected is not None:
        if rank is not None and rank != int(injected):
            raise ValueError('Platform node ranks disagree')
        rank = int(injected)
    if rank is None or not 0 <= rank < nodes or not address or not port:
        raise ValueError('No complete multi-node rendezvous (MASTER_ADDR/PORT and node rank, or TF_CONFIG)')
    if not 0 < int(port) < 65536 or address in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Invalid internal master endpoint for multi-node training')
    return rank, address, int(port)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('nodes', type=int)
    parser.add_argument('devices', type=int)
    args = parser.parse_args()
    print(*resolve(os.environ, args.nodes, args.devices))
