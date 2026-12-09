"""CLI entry point: python -m jev_pipeline <list-plugins|describe|validate|run>."""


from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from .registry import STAGES, list_plugins
from .runner import execute_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m jev_pipeline',
        description='Shield-Jev 1.0 pluggable end-to-end data, mixture, augmentation, training, and evaluation pipeline',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_list = sub.add_parser('list-plugins', help='List registered plugins across stages')
    p_list.add_argument('--stage', choices=STAGES, default=None)

    for action in ('describe', 'validate', 'run'):
        p = sub.add_parser(action, help=f'{action.capitalize()} pipeline execution plan')
        p.add_argument('--config', type=Path, required=True, help='Path to jev-pipeline-v1 JSON config')
        p.add_argument('--from-stage', choices=STAGES, default=None)
        p.add_argument('--to-stage', choices=STAGES, default=None)
        p.add_argument('--only-stage', choices=STAGES, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == 'list-plugins':
        output = list_plugins(args.stage)
    else:
        output = execute_pipeline(
            args.config,
            action=args.command,
            from_stage=args.from_stage,
            to_stage=args.to_stage,
            only_stage=args.only_stage,
        )

    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
