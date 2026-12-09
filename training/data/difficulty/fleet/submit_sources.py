def plan_jobs(config_path, spec, devices, gpu_type, threads, prefix_sources, prefix_recheck, *, group_prefix=False):
    config = spec['config']
    if type(config['shards']) is not int or config['shards'] < 1 or config['shards'] % devices:
        raise ValueError('每个作业的 L20 数量必须能够整除评分进程总数')
    if gpu_type.lower() != 'l20':
        raise ValueError('来源难度评分使用 L20')
    if (not isinstance(prefix_sources, list) or len(set(prefix_sources)) != len(prefix_sources)
            or any(name not in spec['files'] for name in prefix_sources)):
        raise ValueError('前缀复用来源重复或缺少冻结分片')
    if type(prefix_recheck) is not bool:
        raise ValueError('prefix_recheck 必须为布尔值')
    if type(group_prefix) is not bool or (group_prefix and not prefix_sources):
        raise ValueError('group_prefix 必须为布尔值，启用时需要配置 prefix_sources')
    flags = [flag for name in prefix_sources for flag in ('--prefix-source', name)]
    if not prefix_recheck:
        flags.append('--no-prefix-recheck')
    if group_prefix:
        flags.append('--group-prefix')
    return [{'id': f'score-{rank:03d}', 'module': 'training.data.difficulty.fleet.source_worker',
             'launcher': 'torchrun' if devices > 1 else 'python',
             'environment': {'TOKENIZERS_PARALLELISM': 'true', 'RAYON_NUM_THREADS': str(threads),
                             'OMP_NUM_THREADS': str(threads)},
             'args': ['--config', str(config_path), '--rank', str(rank), '--job-gpus', str(devices), *flags]}
            for rank in range(0, config['shards'], devices)]
