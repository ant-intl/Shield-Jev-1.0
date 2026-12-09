import argparse
import json

from .prepare import prepare, schedules
from .recipe import data_recipe, read_config
from .verify import verify


def main():
    parser = argparse.ArgumentParser(description='展开消融配方，准备或验收冻结的数据配比日程')
    parser.add_argument('action', choices=('show', 'preview', 'prepare', 'verify', 'question-templates', 'prepare-questions'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--rows', type=int, default=16, help='验收时抽查的源记录数')
    parser.add_argument('--workers', type=int, default=1, help='准备数据时的分词进程数')
    parser.add_argument('--reference', help='验收时逐次比较的历史冻结日程目录')
    args = parser.parse_args()
    if args.action in ('question-templates', 'prepare-questions'):
        from .question_variants import load_config, template_inventory
        from .question_variants import prepare as prepare_questions

        config = load_config(args.config)
        result = (template_inventory(config) if args.action == 'question-templates'
                  else prepare_questions(config, args.workers))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return
    config = read_config(args.config)
    recipe = data_recipe(config)
    if args.action == 'show':
        result = recipe
    elif args.action == 'preview':
        _, _, _, audits, quotas = schedules(recipe, preview=True)
        result = {'budget': recipe['budget'], 'groups': audits, 'source_quotas': quotas}
    elif args.action == 'prepare':
        if 'data_recipe' in config:
            parser.error('此配置引用已有冻结日程，请使用独立的数据准备配方')
        result = prepare(recipe, args.workers)
    else:
        result = verify(args.config, args.rows, args.reference)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
