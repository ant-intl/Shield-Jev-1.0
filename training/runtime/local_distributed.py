import sys
from uuid import uuid4


def torchrun_local(processes):
    return [
        sys.executable, '-m', 'torch.distributed.run', '--nnodes=1',
        f'--nproc-per-node={processes}', '--rdzv-backend=c10d',
        '--rdzv-endpoint=127.0.0.1:0', '--rdzv-conf=is_host=true',
        f'--rdzv-id={uuid4().hex}', '--local-addr=127.0.0.1',
    ]
