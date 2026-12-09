import argparse
import json
from pathlib import Path

from .storage import load_config, scoring_outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'verify', 'run', 'resume', 'worker', 'status', 'summarize', 'annotate'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.action != 'status':
        config = scoring_outputs(config)
    if args.action in ('annotate', 'run', 'resume'):
        from .streaming import run, worker
        if args.rank is None:
            run(config, args.config.resolve())
        else:
            if not 0 <= args.rank < len(config['devices']):
                parser.error('设备序号超出配置范围')
            raise SystemExit(worker(config, args.rank))
    elif args.action == 'status' and (Path(config['output_dir']) / 'annotation/identity.json').exists():
        from .streaming import status
        print(json.dumps(status(config), ensure_ascii=False), flush=True)
    elif args.action == 'summarize' and (Path(config['output_dir']) / 'annotation/identity.json').exists():
        from .streaming import summarize
        summarize(config)
    elif args.action == 'prepare':
        from .inputs import prepare
        result = prepare(config)
        print(json.dumps(result['scope'], ensure_ascii=False), flush=True)
    else:
        from .runner import run, status, summarize, verify, worker
        if args.action == 'worker':
            if args.rank is None or not 0 <= args.rank < len(config['devices']):
                parser.error('worker 必须指定配置中的设备序号')
            raise SystemExit(worker(config, args.rank))
        elif args.action in ('run', 'resume'):
            run(config, args.config.resolve())
        elif args.action == 'verify':
            verify(config)
        elif args.action == 'summarize':
            summarize(config)
        else:
            print(json.dumps(status(config), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
