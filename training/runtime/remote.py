import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import time
from uuid import uuid4

from training.data.storage import file_identity, read_json, write_json
from training.layout import PROJECT_ROOT, nas_relative, resolve_local_nas_path, same_nas_path
from training.runtime import sdk_package
from training.runtime.experiment_paths import experiment_output
from training.runtime.remote_workflows import WORKFLOWS, collect, progress
from training.runtime.snapshot import RELEASES, STAMP, resolve_snapshot


RETRYABLE = ('failed', 'killed')
SUCCEEDED = ('success', 'succeeded')


DEFAULT_DISK_M = 131072


def _optional_bool(configuration, key, default=False):
    value = configuration.get(key, default)
    if type(value) is not bool:
        raise ValueError(f'{key} 必须为布尔值')
    return value


def resources(configuration, gpus, nodes):
    if type(gpus) is not int or type(nodes) is not int or min(gpus, nodes) < 1 or gpus % nodes:
        raise ValueError('总设备数量必须为节点数量的正整数倍')
    for key in ('cpu_per_gpu', 'memory_per_gpu'):
        if type(configuration[key]) is not int or configuration[key] < 1:
            raise ValueError(f'{key} 必须为正整数')
    if not configuration.get('resource_project'):
        raise ValueError('需要指定可用的 AIStudio 资源项目')
    base = dict(configuration['resources'])
    disk_m = base.get('disk_m', DEFAULT_DISK_M)
    if type(disk_m) is not int or disk_m < 1:
        raise ValueError('resources.disk_m 必须为正整数')
    base['disk_m'] = disk_m
    per_node = gpus // nodes
    master = dict(base, num=1, gpu_num=per_node, gpu_percent=100,
                  cpu=configuration['cpu_per_gpu'] * per_node, memory=configuration['memory_per_gpu'] * per_node)
    return master, dict(master, num=nodes - 1) if nodes > 1 else None


def default_remote_environment(nodes, launcher):
    defaults = {
        'NCCL_CUMEM_HOST_ENABLE': '0',
        'HF_DEACTIVATE_ASYNC_LOAD': '1',
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
    }
    if nodes == 1:
        defaults.update(NCCL_SOCKET_IFNAME='lo', GLOO_SOCKET_IFNAME='lo')
    return defaults


def _target_nas_mount(data_stores):
    store_name = os.environ.get('SHIELD_JEV_NAS_STORE_NAME', 'shared-nas')
    for store in data_stores or ():
        if isinstance(store, dict) and store.get('store_name') == store_name and store.get('mount_point'):
            return Path(str(store['mount_point']).rstrip('/'))
    return None


def _map_remote_path(path, data_stores=None):
    """Map local host NAS prefix to the remote container mount_point."""
    text = str(path)
    target_mount = _target_nas_mount(data_stores)
    if target_mount is None:
        return text
    src_prefix, rel = nas_relative(text)
    if src_prefix is not None and src_prefix != target_mount:
        return str(target_mount / rel)
    return text


def _materialize_runtime_plan(original, runtime, data_stores):
    original = resolve_local_nas_path(original)
    plan = runtime / original.name
    target_mount = _target_nas_mount(data_stores)
    if target_mount is None or original.suffix != '.json':
        shutil.copy2(original, plan)
        return plan
    frozen_root = original.parent.resolve()
    original_resolved = original.resolve()
    remapped_files = {}

    def remap_file(source_path, destination_path):
        raw = read_json(source_path)
        updated, changed = remap_value(raw)
        if destination_path == plan or changed:
            write_json(destination_path, updated)
            return destination_path, True
        return source_path, False

    def remap_value(value):
        if isinstance(value, dict):
            out = {}
            changed = False
            for key, item in value.items():
                new_item, item_changed = remap_value(item)
                out[key] = new_item
                changed = changed or item_changed
            return out, changed
        if isinstance(value, list):
            out = []
            changed = False
            for item in value:
                new_item, item_changed = remap_value(item)
                out.append(new_item)
                changed = changed or item_changed
            return out, changed
        if isinstance(value, str):
            local = resolve_local_nas_path(value)
            if local.suffix == '.json' and local.is_file():
                resolved_local = local.resolve()
                if resolved_local.is_relative_to(frozen_root) and resolved_local != original_resolved:
                    rel = resolved_local.relative_to(frozen_root)
                    if rel not in remapped_files:
                        dest = runtime / 'frozen' / rel
                        remapped_files[rel] = remap_file(resolved_local, dest)
                    actual_path, _ = remapped_files[rel]
                    mapped = _map_remote_path(actual_path, data_stores)
                    return mapped, mapped != value
            mapped = _map_remote_path(value, data_stores)
            return mapped, mapped != value
        return value, False

    raw_plan = read_json(original)
    updated_plan, changed = remap_value(raw_plan)
    if changed:
        write_json(plan, updated_plan)
    else:
        shutil.copy2(original, plan)
    return plan


def launch_command(source, job, name, master, nodes, attempt, experiment=None, user_envs=None, data_stores=None,
                   activate_environment=True):
    arguments = [_map_remote_path(arg, data_stores) for arg in job.get('args', [])]
    runtime = attempt / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    if 'plan' in job:
        plan = _materialize_runtime_plan(job['plan'], runtime, data_stores)
        arguments.append(_map_remote_path(plan, data_stores))
    environment = default_remote_environment(nodes, job.get('launcher'))
    if user_envs:
        environment.update({str(key): _map_remote_path(str(value), data_stores) for key, value in user_envs.items()})
    environment.update({str(key): _map_remote_path(str(value), data_stores) for key, value in job.get('environment', {}).items()})
    if nodes > 1 and job.get('launcher') == 'torchrun':
        for key in ('NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME'):
            if environment.get(key) == 'lo':
                raise ValueError(f'多节点 torchrun 作业不能设置 {key}=lo')
    if experiment is not None:
        environment['SHIELD_JEV_EXPERIMENT_DIR'] = _map_remote_path(experiment, data_stores)
    remote_source = _map_remote_path(source, data_stores)
    lines = [
        '#!/usr/bin/env bash',
        'set -e',
        f'cd {shlex.quote(remote_source)}',
    ]
    if activate_environment:
        for key in ('SHIELD_JEV_ENVIRONMENT', 'SHIELD_JEV_CACHE_ROOT'):
            if key in environment:
                lines.append(f'export {key}={shlex.quote(environment[key])}')
        lines.append('source environment/activate.sh')
    else:
        lines.extend([
            f'export SHIELD_JEV_SOURCE_ROOT={shlex.quote(remote_source)}',
            f'export PYTHONPATH={shlex.quote(remote_source)}' + '"${PYTHONPATH:+:$PYTHONPATH}"',
            'export PYTHONUNBUFFERED=1',
        ])
    for key, value in environment.items():
        lines.append(f'export {key}={shlex.quote(value)}')
    lines.extend([
        'printf "[remote-preflight] host=%s rank=%s world_size=%s master=%s:%s pet_rdzv=%s cuda_visible=%s cache=%s\\n" \\',
        '  "$(hostname)" "${RANK:-<unset>}" "${WORLD_SIZE:-<unset>}" "${MASTER_ADDR:-<unset>}" "${MASTER_PORT:-<unset>}" \\',
        '  "${PET_RDZV_ID:-<unset>}" "${CUDA_VISIBLE_DEVICES:-<unset>}" "${SHIELD_JEV_CACHE_ROOT:-<unset>}"',
        'if command -v nvidia-smi >/dev/null 2>&1; then',
        '  nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader || true',
        'elif command -v ppu-smi >/dev/null 2>&1; then',
        '  ppu-smi || true',
        'fi',
        'df -h /dev/shm "${SHIELD_JEV_CACHE_ROOT:-/var/cache/shield-jev}" 2>/dev/null || true',
    ])
    launcher = 'python'
    if job.get('launcher') == 'torchrun':
        launcher = f'python -m torch.distributed.run --nproc-per-node={master["gpu_num"]}'
        if nodes == 1:
            launcher += (f' --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0'
                         f' --rdzv-conf=is_host=true --rdzv-id={shlex.quote(name)} --local-addr=127.0.0.1')
        else:
            # AIStudio 弹性作业提供 PET 参数，静态作业使用平台提供的节点编号和 Master 地址。
            lines.extend([
                'rendezvous=()',
                'if [ -z "${PET_RDZV_ID:-}" ]; then',
                f'  rendezvous=(--nnodes={nodes} --rdzv-id={shlex.quote(name)}'
                ' --node-rank="${RANK:?}" --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:?}")',
                'fi',
            ])
            launcher += ' "${rendezvous[@]}"'
    lines.append(f'exec {launcher} ' + shlex.join(['-m', job['module'], *arguments]))
    script = runtime / 'launch.sh'
    script.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    script.chmod(0o755)
    return shlex.join(['bash', _map_remote_path(script, data_stores)])


def experiment_path(project, name):
    experiments = project / 'experiments'
    path = (experiments / name).resolve()
    if path == experiments or not path.is_relative_to(experiments):
        raise ValueError(f'实验目录必须位于 {experiments} 下：{path}')
    return path


def enter_snapshot(project, source, arguments):
    if PROJECT_ROOT == source:
        return
    if PROJECT_ROOT != project or not (source / 'training/runtime/remote_workflows.py').is_file():
        raise ValueError(f'快照缺少统一提交入口，请发布包含当前代码的快照：{source}')
    paths = [Path(path).resolve() for path in os.environ.get('PYTHONPATH', '').split(os.pathsep) if path]
    environment = {**os.environ, 'SHIELD_JEV_SOURCE_ROOT': str(source),
                   'PYTHONPATH': os.pathsep.join(str(path) for path in paths if path != project)}
    os.chdir(source)
    os.execve(sys.executable, [sys.executable, '-B', '-m', 'training.runtime.remote', *arguments], environment)


def prepare_run(configuration, experiment, root):
    existing = root / 'run.json'
    if existing.is_file():
        run = read_json(existing)
        if run['configuration'] != configuration or not same_nas_path(run['source_root'], PROJECT_ROOT):
            raise ValueError('该实验已经绑定另一份配置或源码快照')
        return run
    gpus, nodes = configuration['gpus'], configuration.get('nodes', 1)
    master, worker = resources(configuration, gpus, nodes)
    workflow = configuration['workflow']
    if workflow not in WORKFLOWS:
        raise ValueError(f'未知的工作流：{workflow}')
    frozen = root / 'frozen'
    frozen.mkdir(exist_ok=True)
    jobs = WORKFLOWS[workflow](configuration['parameters'], frozen, experiment, gpus, nodes,
                               master['gpu_type'], configuration['cpu_per_gpu'])
    inputs = [path for path in sorted(frozen.rglob('*')) if path.is_file()]
    if workflow == 'score':
        inputs.append(experiment / 'scoring' / 'ranges.json')
    run = {'version': 1, 'id': uuid4().hex[:12], 'configuration': configuration, 'source_root': str(PROJECT_ROOT),
           'master': master, 'worker': worker, 'gpus': gpus, 'nodes': nodes, 'jobs': jobs,
           'experiment_dir': str(experiment),
           'inputs': [file_identity(path) for path in inputs]}
    write_json(existing, run)
    return run


def attempt_paths(root, job):
    path = root / 'jobs' / job['id']
    return sorted((folder for folder in path.glob('attempt-*') if folder.is_dir()),
                  key=lambda folder: int(folder.name.removeprefix('attempt-')))


def prepare_attempt(run, job, directory, identity):
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / 'submission.json'
    if output.is_file():
        return read_json(output)
    temporary = directory / 'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ['TMPDIR'] = str(temporary)
    tempfile.tempdir = str(temporary)
    configuration = run['configuration']
    cluster = configuration.get('cluster', 'auto')
    name = f'{job["id"]}-{run["id"]}-{directory.name}'
    source = resolve_local_nas_path(run['source_root'])
    module_file = Path(*job['module'].split('.')).with_suffix('.py')
    if not (source / module_file).is_file():
        raise ValueError(f'快照缺少作业模块：{module_file}')
    data_stores = list(configuration.get('data_stores') or [])
    activate_environment = _optional_bool(configuration, 'activate_environment', True)
    command = launch_command(source, job, name, run['master'], run['nodes'], directory,
                             run.get('experiment_dir'), user_envs=configuration.get('envs', {}),
                             data_stores=data_stores, activate_environment=activate_environment)
    request = {
        'name': name, 'main_file': str(source / module_file), 'source_root': str(source),
        'command': command, 'master': run['master'], 'worker': run['worker'],
        'km_conf': {'image': configuration['image'], 'cluster': cluster}, 'cluster': cluster,
        'runtime': 'pytorch', 'k8s_priority': configuration.get('priority', 'high'),
        'k8s_app_name': configuration['resource_project'],
        'rdma': _optional_bool(configuration, 'rdma', False),
        'host_network': _optional_bool(configuration, 'host_network', False),
        'data_stores': data_stores, 'target_dir_name': str(directory / 'sdk-build'),
        'after_source_copy_hook_remove_folder_list': [], 'envs': configuration.get('envs', {}),
        'tag': configuration.get('tag', f'project=shield_jev,type={configuration["workflow"].upper()}'),
    }
    source_spec = {'source_root': str(source), 'source_files': [str(module_file)]}
    write_json(directory / 'request.json', request)
    builder = sdk_package.build_job(request)
    package = sdk_package.prepare_package(builder, source_spec)
    receipt = {**identity, 'state': 'prepared', 'job': job['id'], 'name': name,
               'attempt': directory.name, 'source_snapshot': configuration['snapshot'], 'source_root': str(source),
               'gpus': run['gpus'], 'nodes': run['nodes'], 'rdma': request['rdma'],
               'host_network': request['host_network'], 'command': command,
               'launch_script': str(directory / 'runtime' / 'launch.sh'),
               'resource_project': configuration['resource_project'],
               'package': file_identity(package), 'package_configuration': builder.args['conf'], 'source': source_spec}
    if 'plan' in job:
        receipt['plan'] = str(directory / 'runtime' / Path(job['plan']).name)
    write_json(output, receipt)
    return receipt


def send_attempt(receipt, directory, dima):
    if receipt['state'] != 'prepared':
        if receipt['state'] == 'submitting':
            raise RuntimeError(f'平台接收状态待核实，请检查作业 {receipt["name"]} 和回执 {directory}')
        return receipt
    output = directory / 'submission.json'
    request = read_json(directory / 'request.json')
    package = receipt['package']
    local_package = resolve_local_nas_path(package['path'])
    current_package = file_identity(local_package)
    if current_package['bytes'] != package['bytes'] or current_package['mtime_ns'] != package['mtime_ns']:
        raise ValueError(f'作业包已发生变化：{package["path"]}')
    temporary = directory / 'temporary'
    os.environ['TMPDIR'] = str(temporary)
    tempfile.tempdir = str(temporary)
    builder = sdk_package.build_job(request)
    write_json(output, {**receipt, 'state': 'submitting', 'requested_at': datetime.now(timezone.utc).isoformat()})
    record, _ = sdk_package.submit_prepared(builder, receipt['source'], str(local_package),
                                            receipt['package_configuration'], dima=dima)
    if not record:
        raise RuntimeError(f'平台未返回作业编号，请核实 {receipt["name"]}')
    url_tpl = os.environ.get('SHIELD_JEV_JOB_URL_TEMPLATE', '')
    receipt.update(state='submitted', record_id=str(record))
    if url_tpl:
        receipt['url'] = url_tpl.format(record=record)
    write_json(output, receipt)
    return receipt


def receipts(run, root, *, platform=False):
    results = []
    for job in run['jobs']:
        paths = attempt_paths(root, job)
        path = paths[-1] / 'submission.json' if paths else None
        receipt = read_json(path) if path and path.is_file() else {'job': job['id'], 'state': 'unprepared'}
        if platform and receipt.get('record_id'):
            receipt['platform_status'] = sdk_package.job_status(receipt['record_id'])
        results.append(receipt)
    return results


def start_jobs(run, root, action, identity):
    results = []
    current = receipts(run, root)
    if any(item['state'] == 'submitting' for item in current):
        raise RuntimeError('存在平台接收状态待核实的作业，请按回执中的作业名称核实')
    if action == 'submit' and not all(item['state'] in ('prepared', 'submitted') for item in current):
        raise ValueError('作业需要已经预构建，并且没有状态待核实的提交')
    for identity_of_file in run['inputs']:
        local_input = resolve_local_nas_path(identity_of_file['path'])
        current_identity = file_identity(local_input)
        if current_identity['bytes'] != identity_of_file['bytes'] or current_identity['mtime_ns'] != identity_of_file['mtime_ns']:
            raise ValueError(f'冻结文件已发生变化：{identity_of_file["path"]}')
    for job in run['jobs']:
        paths = attempt_paths(root, job)
        parent = root / 'jobs' / job['id']
        directory = paths[-1] if paths else parent / 'attempt-1'
        receipt = prepare_attempt(run, job, directory, identity)
        if action == 'resume':
            record = receipt.get('record_id')
            if record and sdk_package.job_status(record) in RETRYABLE:
                directory = parent / f'attempt-{len(paths) + 1}'
                receipt = prepare_attempt(run, job, directory, identity)
        if action in ('submit', 'resume'):
            if receipt['state'] == 'prepared' and job['module'] == 'evaluators.parallel':
                from evaluators.parallel import verify_plan_packages

                verify_plan_packages(resolve_local_nas_path(receipt['plan']))
            receipt = send_attempt(receipt, directory, run['configuration'].get('dima', ''))
        results.append(receipt)
    return results


def main():
    parser = argparse.ArgumentParser(description='训练、评测和难度评分的统一远程入口')
    subcommands = parser.add_subparsers(dest='action', required=True)
    prepare = subcommands.add_parser('prepare', help='冻结配置并生成作业包')
    prepare.add_argument('--config', type=Path, required=True)
    for action in ('submit', 'status', 'resume', 'wait'):
        command = subcommands.add_parser(action)
        command.add_argument('--experiment', required=action not in ('status', 'resume'))
        if action in ('status', 'resume'):
            command.add_argument('--record-id', help='现有平台作业编号')
        if action == 'resume':
            command.add_argument('--legacy-config', type=Path)
            command.add_argument('--legacy-snapshot', type=Path)
            command.add_argument('--dima', default='')
    arguments = parser.parse_args()
    action = arguments.action
    if action == 'status' and arguments.record_id:
        if arguments.experiment:
            parser.error('请选择实验目录或平台作业编号')
        sdk_package.authenticate()
        print(json.dumps({'record_id': arguments.record_id, 'platform_status': sdk_package.job_status(arguments.record_id)}))
        return
    if action == 'resume' and arguments.legacy_config:
        if arguments.experiment or not arguments.legacy_snapshot or not arguments.record_id:
            parser.error('历史难度评分恢复需要原 SDK 配置、快照清单和平台作业编号')
        from training.data.difficulty.fleet.prepare import resubmit_package
        sdk_package.authenticate()
        resubmit_package(arguments.legacy_config, arguments.legacy_snapshot, arguments.record_id, arguments.dima)
        return
    if action != 'prepare' and not arguments.experiment:
        parser.error('需要指定实验目录')
    project = PROJECT_ROOT.parent.parent if PROJECT_ROOT.parent.name == RELEASES and (PROJECT_ROOT / STAMP).is_file() else PROJECT_ROOT
    if action == 'prepare':
        config_path = arguments.config.resolve(strict=True)
        configuration = read_json(config_path)
        experiment = experiment_output(experiment_path(project, configuration['experiment']))
        source = resolve_snapshot(project, configuration['snapshot'])
        if not (source / 'training/runtime/experiment_paths.py').is_file():
            raise ValueError(f'新实验需要包含实验路径校验的源码快照：{source}')
        enter_snapshot(project, source, ['prepare', '--config', str(config_path)])
    else:
        experiment = experiment_path(project, arguments.experiment)
        run = read_json(experiment / 'remote' / 'run.json')
        configuration = run['configuration']
        source = resolve_snapshot(project, configuration['snapshot'])
        if not same_nas_path(source, run['source_root']):
            raise ValueError('实验快照路径与提交记录不同')
        enter_snapshot(project, source, [action, '--experiment', str(experiment)])
    root = experiment_output(experiment / 'remote') if action == 'prepare' else experiment / 'remote'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if action == 'prepare':
            run = prepare_run(configuration, experiment, root)
        else:
            run = read_json(root / 'run.json')
        current = receipts(run, root)
        if action in ('prepare', 'submit', 'resume'):
            identity = sdk_package.connect(configuration)
            result = {'jobs': start_jobs(run, root, action, identity)}
        else:
            if any(item.get('record_id') for item in current):
                sdk_package.connect(configuration)
            result = {'jobs': receipts(run, root, platform=True), 'progress': progress(configuration['workflow'], experiment)}
    if action == 'wait':
        while True:
            states = [item.get('platform_status') for item in result['jobs']]
            if None in states or any(state in (*RETRYABLE, 'stopped') for state in states):
                raise RuntimeError(f'部分作业尚未提交或已经终止：{states}')
            if all(state in SUCCEEDED for state in states):
                with (root / '.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if not (root / 'complete.json').is_file():
                        collect(configuration['workflow'], experiment)
                        write_json(root / 'complete.json', {'state': 'complete'})
                result['progress'] = progress(configuration['workflow'], experiment)
                break
            time.sleep(30)
            result['jobs'] = receipts(run, root, platform=True)
    print(json.dumps({'experiment': str(experiment), 'workflow': configuration['workflow'], **result},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
