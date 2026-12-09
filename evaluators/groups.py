from pathlib import Path

from .registry import BENCHMARKS, DOMAIN_GROUP_SOURCES, benchmark_for_path, existing_case_path, normalize_name


GROUPS = ("ALL_ANTGROUP", "ALL_GRC", "GENERAL", "ALL_FINANCE", "ALL_LAW", "MULTI_CHOICE", "ABSTENTION")


def normalize_group(value):
    group = value.upper()
    if group not in GROUPS:
        raise ValueError("未知评测分组：" + value)
    return group


def source_domain(source):
    name = normalize_name(source.split('::')[-1].split('__')[-1].split('.')[-1])
    return next((group for group, sources in DOMAIN_GROUP_SOURCES.items() if name in sources), None)


def evaluation_group(group):
    group = normalize_group(group)
    return 'ALL_GRC' if group in DOMAIN_GROUP_SOURCES else group


def matches_group(selected, actual, source=None):
    selected, actual = normalize_group(selected), normalize_group(actual)
    if selected in DOMAIN_GROUP_SOURCES:
        return actual == selected or (actual == 'ALL_GRC' and source_domain(source or '') == selected)
    return selected == evaluation_group(actual)


def catalog_members(catalog, groups, collection):
    available = [item for item in catalog['datasets'] if item['collection'] == collection]
    if not available:
        raise ValueError('正式评测目录没有所选集合：' + collection)
    selected = []
    for group in groups or tuple(dict.fromkeys(evaluation_group(item['group']) for item in available)):
        group = normalize_group(group)
        members = []
        for item in available:
            sources = item.get('sources', {})
            if matches_group(group, item['group'], item['id']):
                members.append(item)
            elif sources:
                subset = [source for source in sources if matches_group(group, item['group'], source)]
                if subset:
                    members.append({**item, 'selection': {**item.get('selection', {}), 'source_ids': subset}})
        if not members:
            raise ValueError('正式评测目录没有所选分组：' + group)
        selected.extend(members)
    result = {}
    for item in selected:
        previous = result.get(item['id'])
        if previous is None:
            result[item['id']] = item
        else:
            base = {key: value for key, value in item.get('selection', {}).items() if key != 'source_ids'}
            previous_base = {key: value for key, value in previous.get('selection', {}).items()
                             if key != 'source_ids'}
            if base != previous_base:
                raise ValueError('同一目录条目的筛选条件不一致：' + item['id'])
            if 'source_ids' not in previous.get('selection', {}) or 'source_ids' not in item.get('selection', {}):
                result[item['id']] = {**item, 'selection': base}
            else:
                sources = list(dict.fromkeys(previous['selection']['source_ids'] + item['selection']['source_ids']))
                result[item['id']] = {**item, 'selection': {**base, 'source_ids': sources}}
    return list(result.values())


def group_datasets(names, root, general_root=None):
    from .grc_sources import source_paths

    root = Path(root)
    public = root / 'jev_bench' if (root / 'jev_bench').is_dir() else root
    result = {}
    for group in dict.fromkeys(normalize_group(name) for name in names):
        if group == 'GENERAL':
            paths = [bench.data_path(root, general_root) for bench in BENCHMARKS if bench.group == group]
        elif evaluation_group(group) == 'ALL_GRC':
            paths = source_paths(public / 'ALL_GRC', group)
        elif group == 'ALL_ANTGROUP':
            folder = existing_case_path(public / group)
            if folder is None:
                raise ValueError('缺少评测目录：' + str(public / group))
            paths = [path for path in sorted(folder.glob('*/*.json'))
                     if path.name not in {'manifest.json', 'conversion.json', 'catalog.json', 'taxonomy.json'}
                     and (path.parent.name.casefold() != 'finriskatlas' or path.name == 'iid-holdout-209.json')]
            if not any(path.name == 'iid-holdout-209.json' for path in paths):
                raise ValueError('ALL_ANTGROUP 缺少 iid-holdout-209.json')
        else:
            raise ValueError('该分组需要正式评测目录：' + group)
        for path in paths:
            name = benchmark_for_path(path).name
            if name in result and result[name].resolve() != path.resolve():
                raise ValueError('同一来源存在多个评测文件：' + name)
            result[name] = path
    return list(result.values())
