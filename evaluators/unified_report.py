def write_report(output, summary):
    if not any(model['metrics']['all']['multi_choice']['rows'] for model in summary['models'].values()):
        return
    lines = ['# 配置化多选评测结果', '',
             '整题准确率要求预测集合与正确集合完全一致。F1 为全部候选正标签的 micro-F1，ECE 使用 15 个等宽概率区间。平均耗时包含预热后的编码、前向和概率读出。批量评测按同一来源的批次总耗时除以题数，单位为秒/题。', '',
             '| 模型 | 统计范围 | 题数 | 整题准确率 | micro-F1 | 候选 ECE | 平均秒/题 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, model in summary['models'].items():
        for scope, metric in model['metrics'].items():
            multi = metric['multi_choice']
            if not multi['rows'] or (scope != 'all' and not scope.startswith('source/')):
                continue
            seconds = metric['timing']['mean_inference_seconds']
            cells = [name, scope, str(multi['rows']), f"{multi['exact_set_accuracy']:.2%}",
                     f"{multi['micro_f1']:.2%}" if multi['micro_f1'] is not None else '无定义',
                     f"{multi['candidate_ece_15']:.4f}",
                     f'{seconds:.4f}' if seconds is not None else '未启用计时']
            lines.append('| ' + ' | '.join(cells) + ' |')
    if summary.get('excluded_overlength_rows'):
        lines += ['', f"公共超长题目清单排除 {summary['excluded_overlength_rows']} 条记录；题目编号、排除原因及参考输入长度保存在 summary.json 的 excluded_overlength。"]
    lines += ['', '详细候选数量、正负选项概率、调用次数、分桶及输入身份见 summary.json；原始预测和 logits 审计信息保存在各模型的 predictions.jsonl。', '']
    (output / 'report.md').write_text('\n'.join(lines))


NOUL_RATES = ('accuracy', 'yes_recall', 'no_recall', 'yes_precision',
              'gold_yes_rate', 'predicted_yes_rate', 'mean_yes_probability',
              'gold_yes_mean_probability', 'gold_no_mean_probability')
NOUL_COUNTS = ('rows', 'soft_rows', 'correct', 'tp', 'fp', 'fn', 'tn',
               'gold_yes', 'gold_no', 'predicted_yes', 'ties')


def average_defined(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def aggregate_noul(items):
    items = list(items)
    result = {key: sum(item[key] for item in items) for key in NOUL_COUNTS}
    result.update({key: average_defined(item[key] for item in items) for key in NOUL_RATES})
    result['balanced_accuracy'] = (
        (result['yes_recall'] + result['no_recall']) / 2
        if result['yes_recall'] is not None and result['no_recall'] is not None else None)
    return result


def inspect_noul_model(name, model, common_units, groups):
    from collections import defaultdict
    import json
    import orjson
    from pathlib import Path
    from .prediction_storage import iter_predictions, read
    from .unified_metrics import Metrics

    if 'prediction_sources' in model:
        from .noul_diagnostics import inspect_history_model
        return inspect_history_model(name, model, common_units, groups)

    units, signatures, group_counts = {}, {}, {}
    overall_sources = {unit.split('/')[1] for unit in common_units if unit.endswith('/__overall__')}
    for group in groups:
        path = Path(model['paths'][group])
        saved = read(path)['models'][name]
        if saved['status'] != 'complete':
            raise ValueError('Noul 统计要求完整结果：' + str(path))
        expected = saved['metrics'].get('kind/noul')
        if expected is None:
            continue
        folder = path.parent / name
        raw, seen = Metrics(), 0
        for row in iter_predictions(folder, saved, decoder=orjson.loads):
            if row['kind'] != 'noul':
                continue
            raw.add(row)
            seen += 1
            source, task = row['source_id'], row['task_id']
            unit = 'task/' + source + '/' + ('__overall__' if source in overall_sources else task)
            if group != 'ALL_GRC' or unit in common_units:
                task = '__overall__' if group != 'ALL_GRC' or source in overall_sources else task
                identity = (group, source, row['task_id'], str(row['id']))
                if identity in signatures:
                    raise ValueError('重复的 Noul 题目：' + str(identity))
                signatures[identity] = (tuple(row['target']), tuple(row['answer_keys']))
                units.setdefault((group, source, task), Metrics()).add(row)
            if seen == expected['rows']:
                break
        actual = raw.result()
        if seen != expected['rows'] or any(
                actual['hard_categorical'][key] != expected['hard_categorical'][key]
                for key in ('rows', 'correct')):
            raise ValueError('Noul 逐题统计与原始汇总不符：' + str(path))
        group_counts[group] = actual['noul']
    by_task = {'/'.join(key): metric.result()['noul'] for key, metric in units.items()}
    sources = defaultdict(list)
    for key, value in by_task.items():
        sources['/'.join(key.split('/')[:2])].append(value)
    by_bench = {key: aggregate_noul(values) for key, values in sources.items()}
    overall = aggregate_noul(by_bench.values())
    overall['benches'] = sum(value['rows'] > 0 for value in by_bench.values())
    overall['tasks'] = sum(value['rows'] > 0 for value in by_task.values())
    if not overall['rows']:
        raise ValueError('所选范围没有硬标签 Noul 题目：' + name)
    counts = {key: overall[key] for key in NOUL_COUNTS}
    counts.update({
        'row_accuracy': counts['correct'] / counts['rows'],
        'row_yes_recall': counts['tp'] / counts['gold_yes'],
        'row_no_recall': counts['tn'] / counts['gold_no'],
        'row_predicted_yes_rate': counts['predicted_yes'] / counts['rows'],
    })
    multi = model.get('multi')
    if multi is not None:
        multi = dict(multi)
        positives = multi['true_positive'] + multi['false_negative']
        negatives = multi['candidate_count'] - positives
        multi.update({'gold_yes': positives, 'gold_no': negatives,
                      'yes_recall': multi['true_positive'] / positives,
                      'miss_rate': multi['false_negative'] / positives,
                      'false_positive_rate': multi['false_positive'] / negatives,
                      'predicted_yes_rate': (multi['true_positive'] + multi['false_positive']) / multi['candidate_count']})
    print(json.dumps({'event': 'noul_model_complete', 'model': name,
                      'rows': counts['rows'], 'benches': overall['benches']}), flush=True)
    return {'bench_equal': overall, 'counts': counts, 'by_bench': by_bench, 'by_task': by_task,
            'raw_by_group': group_counts, 'multi_choice': multi, 'signatures': signatures,
            'source_paths': {group: model['paths'][group] for group in groups}}


def write_noul_report(output, result):
    def percent(value):
        return f'{100 * value:.2f}' if value is not None else '—'

    rows = result['models']
    scope = result['scope']
    lines = ['# 原生 Noul 与多选候选判定统计', '',
             f"{scope['models']} 个模型的共同范围：{scope['benches']} 个 bench、{scope['hard_rows']:,} 道硬标签题。"
             f"另有 {scope['soft_rows']:,} 道软标签题，保留其原始监督，不计入硬标签准确率和召回率。", '',
             '原生 Noul 先在每个 bench 内对任务等权平均，再对 bench 等权平均。Yes／No 召回率仅平均对应类别存在的任务；空值保留缺失。下表均为百分比。', '',
             '| 模型 | Acc | Yes 召回率 | No 召回率 | 平衡准确率 | 预测 Yes 比例 |',
             '|---|---:|---:|---:|---:|---:|']
    for name, value in rows.items():
        m = value['bench_equal']
        lines.append('| ' + ' | '.join([name] + [percent(m[key]) for key in
                     ('accuracy', 'yes_recall', 'no_recall', 'balanced_accuracy', 'predicted_yes_rate')]) + ' |')
    first = next(iter(rows.values()))['bench_equal']
    lines += ['', f"相同统计口径下，真实 Yes 比例为 {percent(first['gold_yes_rate'])}%。", '',
              '## 原生 Noul 的逐题数量', '',
              '下表为实际题目数量。TP 为正确回答 Yes，FN 为把 Yes 错答成 No，FP 为把 No 错答成 Yes，TN 为正确回答 No。', '',
              '| 模型 | TP | FN | FP | TN |', '|---|---:|---:|---:|---:|']
    for name, value in rows.items():
        lines.append('| ' + ' | '.join([name] + [f"{value['counts'][key]:,}" for key in ('tp', 'fn', 'fp', 'tn')]) + ' |')
    lines += ['', '## 多选候选的逐题统计', '',
              '复用完整多选评测的 TP、FP、FN；漏选率为 FN / 全部正确候选数量，错误选中率为 FP / 全部错误候选数量。下表为候选总体比例，单位为百分比。', '',
              '| 模型 | 漏选率 | 错误选中率 | 正确候选平均概率 |', '|---|---:|---:|---:|']
    for name, value in rows.items():
        m = value['multi_choice']
        if m is not None:
            lines.append('| ' + ' | '.join([name] + [percent(m[key]) for key in
                         ('miss_rate', 'false_positive_rate', 'positive_mean_probability')]) + ' |')
    lines += ['', '原生 Noul 使用保存预测的 argmax 判定；恰好平局时沿用候选顺序，选择 No。多选沿用每条预测的阈值判定。', '',
              '[逐 bench 明细](by-bench.md)与[完整统计](summary.json)包含逐任务计数、判定平局数量和原始结果路径。', '']
    (output / 'report.md').write_text('\n'.join(lines))
    details = ['# 原生 Noul 逐 bench 指标', '', '比例指标单位为百分比；每个 bench 内对任务等权平均。', '']
    for bench in next(iter(rows.values()))['by_bench']:
        details += ['## ' + bench, '', '| 模型 | 硬标签题数 | Acc | Yes 召回率 | No 召回率 | 预测 Yes 比例 |',
                    '|---|---:|---:|---:|---:|---:|']
        for name, value in rows.items():
            m = value['by_bench'][bench]
            details.append('| ' + ' | '.join([name, str(m['rows'])] + [percent(m[key]) for key in
                           ('accuracy', 'yes_recall', 'no_recall', 'predicted_yes_rate')]) + ' |')
        details.append('')
    (output / 'by-bench.md').write_text('\n'.join(details))


def summarize_noul(scope_path, output, *, workers, groups, models=None, reuse_model_results=False):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import json
    from pathlib import Path
    from .prediction_storage import read
    from .unified_config import write_json

    if workers < 1:
        raise ValueError('读取并发数量必须大于零')
    scope = read(scope_path)
    selected = {name: model for name, model in scope['models'].items() if models is None or name in models}
    if not selected or models is not None and set(selected) != set(models):
        raise ValueError('所选模型未完整包含在统计清单中')
    common_units = set(scope['common_units'])
    from training.runtime.experiment_paths import experiment_output
    output = experiment_output(output)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / 'models'
    cache.mkdir(exist_ok=True)
    def inspect(name, model):
        path = cache / (name + '.json')
        identity = {'model': model, 'groups': groups, 'common_units': sorted(common_units)}
        if reuse_model_results and path.is_file():
            saved = read(path)
            if saved['identity'] != identity:
                raise ValueError('已保存的模型统计与当前清单不同：' + name)
            value = saved['result']
            for key in ('signatures', 'multi_signatures'):
                if key in value:
                    value[key] = {tuple(k): tuple(tuple(part) for part in v) for k, v in value[key]}
            return value
        value = inspect_noul_model(name, model, common_units, groups)
        saved = dict(value)
        for key in ('signatures', 'multi_signatures'):
            if key in saved:
                saved[key] = list(saved[key].items())
        write_json(path, {'identity': identity, 'result': saved})
        return value
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(inspect, name, model): name
                   for name, model in selected.items()}
        for future in as_completed(futures):
            error = future.exception()
            if error is not None:
                print(json.dumps({'event': 'noul_model_failed', 'model': futures[future],
                                  'error': str(error)}, ensure_ascii=False), flush=True)
            results[futures[future]] = future.result()
    results = {name: results[name] for name in selected}
    reference_name = next(iter(results))
    reference = results[reference_name].pop('signatures')
    multi_reference = results[reference_name].pop('multi_signatures', None)
    for name, value in results.items():
        if name != reference_name and value.pop('signatures') != reference:
            raise ValueError('模型的 Noul 题目、原始标签或候选顺序不同：' + name)
        if name != reference_name and value.pop('multi_signatures', None) != multi_reference:
            raise ValueError('模型的多选题目、原始标签或候选顺序不同：' + name)
        value['cohort_matches_reference'] = True
    multi_scopes = {(value['multi_choice']['rows'], value['multi_choice']['candidate_count'],
                     value['multi_choice']['gold_yes']) for value in results.values()
                    if value['multi_choice'] is not None}
    if len(multi_scopes) > 1:
        raise ValueError('模型的多选题目或候选数量不同')
    first = results[reference_name]['bench_equal']
    result = {'scope': {'groups': groups, 'models': len(results), 'benches': first['benches'],
                        'tasks': first['tasks'], 'hard_rows': first['rows'], 'soft_rows': first['soft_rows'],
                        'reference_model': reference_name, 'comparison_status': 'passed'},
              'source_summary': str(scope_path), 'models': results}
    write_json(output / 'summary.json', result)
    write_noul_report(output, result)
    return result


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description='从完整预测统计原生 Noul 的类别判定及多选漏选情况')
    parser.add_argument('--scope', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--groups', nargs='+', choices=['ALL_GRC', 'GENERAL', 'ALL_ANTGROUP'],
                        default=['ALL_GRC', 'GENERAL', 'ALL_ANTGROUP'])
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--reuse-model-results', action='store_true')
    args = parser.parse_args()
    summarize_noul(args.scope, args.output, workers=args.workers, groups=args.groups, models=args.models,
                   reuse_model_results=args.reuse_model_results)


if __name__ == '__main__':
    main()
