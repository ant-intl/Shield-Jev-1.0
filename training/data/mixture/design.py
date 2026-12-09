import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from pathlib import Path

from training.data.catalog import source_records
from training.data.storage import read_json, write_json
from .quota import allocate
from .recipe import data_recipe, read_config
from .task_types import task_classifier


def population(recipe):
    classify = task_classifier(recipe)
    counts = defaultdict(Counter)
    sources = Counter()
    for entry, row in source_records(recipe['manifest']):
        task = classify(entry, row)
        if not task or row['split'] not in ('train', 'training') or row.get('domain', entry['domain']) != entry['domain']:
            raise ValueError(f"训练题缺少明确任务或领域、划分不一致：{entry['source']} {entry['id']}")
        counts[entry['domain']][task] += 1
        sources[entry['source']] += 1
    return counts, sources


def conditional_quotas(counts, domain_quota, groups, weights):
    group_counts = {name: sum(counts.get(task, 0) for task in tasks) for name, tasks in groups.items()}
    if sum(group_counts.values()) != sum(counts.values()):
        raise ValueError(f'任务归并与实际可用数量不同：{counts}')
    # 容量饱和的任务先取满，剩余配额继续按相对权重分配。
    pending = {key: count * weights[key] for key, count in group_counts.items() if count}
    remaining = domain_quota
    quotas = {}
    while pending:
        shares = allocate(pending, remaining)
        full = [key for key in pending if shares[key] > group_counts[key]]
        if not full:
            quotas.update(shares)
            break
        for key in full:
            quotas[key] = group_counts[key]
            remaining -= quotas[key]
            del pending[key]
    native = {}
    for name, quota in quotas.items():
        cells = {key: counts[key] for key in groups[name] if counts.get(key)}
        native.update(allocate(cells, quota, upper=cells))
    if sum(native.values()) != domain_quota:
        raise ValueError('领域内可用题数不足')
    return native


def compile_design(path, directory):
    path = Path(path).resolve()
    design = read_json(path)
    recipe = data_recipe(read_config(path.parent / design['domain_recipe']))
    recipe.update(data_dir=design['data_dir'], task_family=design['task_family'],
                  task_type_map=str((path.parent / design['task_type_map']).resolve()))
    counts, sources = population(recipe)
    groups = design['groups']
    native = [task for tasks in groups.values() for task in tasks]
    if len(set(native)) != len(native) or set(native) != set().union(*counts.values()):
        raise ValueError('任务分类存在重复或与训练池不符：' + str(set(native) ^ set().union(*counts.values())))
    plans = {}
    for domain_arm, tasks in design['crosses'].items():
        parent = recipe['arms'][domain_arm]
        totals = allocate(parent['group']['shares'], recipe['budget'])
        for task in tasks:
            weights = dict(zip(design['weight_order'], design['weights'][task], strict=True))
            arm = deepcopy(parent)
            name = f'{domain_arm}_{task}'
            plans[name] = {d: conditional_quotas(counts[d], n, groups, weights) for d, n in totals.items()}
            arm['group']['children'] = {d: {'by': 'task_type', 'shares': {key: n / totals[d] for key, n in cells.items()}}
                                        for d, cells in plans[name].items()}
            recipe['arms'][name] = arm
            recipe['parents'][name] = domain_arm
    if len({str(sorted((d, tuple(sorted(c.items()))) for d, c in plan.items())) for plan in plans.values()}) != len(plans):
        raise ValueError('任务配额重复')
    data_recipe(recipe)
    write_json(directory / 'population.json', {'sources': sources, 'domain_task_counts': counts})
    write_json(directory / 'task-quotas.json', plans)
    write_json(directory / 'recipe.json', recipe)
    print(f"{len(sources)} 个来源，{sum(sources.values())} 题，{len(recipe['arms'])} 组配方", flush=True)


def export_observed(design, verification, output):
    groups = read_json(design)['groups']
    report = read_json(verification)
    if report['status'] != 'passed':
        raise ValueError('实际比例需要通过验收的抽样结果')
    rows = []
    for name, arm in report['arms'].items():
        tasks = {key: sum(arm['task_counts'].get(task, 0) for task in members) for key, members in groups.items()}
        domains = arm['domain_counts']
        if sum(tasks.values()) != arm['rows'] or sum(domains.values()) != arm['rows']:
            raise ValueError('任务或领域计数与样本数不一致：' + name)
        row = {'arm': name, 'rows': arm['rows'], 'input_tokens': arm['input_tokens']}
        for key, count in [*sorted(domains.items()), *tasks.items()]:
            row[key + '_pct'] = f"{100 * count / arm['rows']:.4f}"
        rows.append(row)
    with Path(output).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--design', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--observed', type=Path, help='从数据验收记录导出各组的实际配比')
    args = parser.parse_args()
    if args.observed:
        export_observed(args.design, args.observed, args.output)
    else:
        compile_design(args.design, args.output)
