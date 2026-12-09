import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import yaml

from .groups import GROUPS, catalog_members, evaluation_group, normalize_group


PROTOCOL = "unified-decision-evaluation-v2"
MODEL_KINDS = {"kev", "startlux", "clef", "elephant", "d3", "onejev", "knowline", "checkpoint"}
EXCLUDED_OVERLENGTH_INPUTS = {
    "AMLworld-Compact/HI-Small/amlc_00643/detection": 277295,
    "AMLworld-Compact/HI-Small/amlc_00950/detection": 282111,
    "AMLworld-Compact/HI-Small/amlc_01040/detection": 275229,
    "AMLworld-Compact/HI-Small/amlc_02380/detection": 269396,
    "AMLworld-Compact/HI-Small/amlc_02648/detection": 313858,
}


def digest(value):
    return hashlib.blake2b(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode(), digest_size=16).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value, *, compact=False, fsync=True):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.{uuid4().hex}.pending')
    with temporary.open("w") as stream:
        if compact:
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        if fsync:
            os.fsync(stream.fileno())
    temporary.replace(path)


def require_fields(value, allowed, required, label):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError(f"Invalid {label} fields; allowed={sorted(allowed)}, required={sorted(required)}")


def load_config(path, *, exclude_easy_benchmarks=None, download_models=False, model_id=None, groups=None, all_datasets=False):
    path = Path(path).resolve(strict=True)
    raw = yaml.safe_load(path.read_text())
    if model_id is not None:
        selected = [item for item in raw["models"] if item["id"] == model_id]
        if len(selected) != 1:
            raise ValueError(f"配置中未找到唯一的模型：{model_id}")
        raw["models"] = selected
        raw["runtimes"] = {key: value for key, value in raw.get("runtimes", {}).items()
                           if key == selected[0].get("runtime")}
        output = Path(raw["output_dir"])
        raw["output_dir"] = str(output.with_name(f"{output.name}--{model_id}"))
    config = prepare_config(raw, path.parent, download_models=download_models, groups=groups, all_datasets=all_datasets)
    if exclude_easy_benchmarks is not None:
        config["exclude_easy_benchmarks"] = exclude_easy_benchmarks
    return config


def prepare_config(config, directory, *, download_models=False, groups=None, all_datasets=False):
    directory = Path(directory)
    if groups and all_datasets:
        raise ValueError('分组选择与全部评测不能同时指定')
    groups = [normalize_group(group) for group in groups] if groups else None
    require_fields(config, {"version", "models", "datasets", "devices", "output_dir", "runtimes", "commit_rows", "fingerprint_cache", "timing", "partition", "exclude_easy_benchmarks", "reuse_from", "batch_reference_rows"},
                   {"version", "models", "datasets", "devices", "output_dir"}, "configuration")
    if config["version"] != 1:
        raise ValueError("Configuration version must be 1")
    if type(config.setdefault("exclude_easy_benchmarks", True)) is not bool:
        raise ValueError("exclude_easy_benchmarks must be a boolean")
    def absolute(value, *, resolve=True):
        result = Path(value).expanduser()
        result = directory / result if not result.is_absolute() else result
        return str(result.resolve() if resolve else result.absolute())
    config["output_dir"] = absolute(config["output_dir"])
    if "reuse_from" in config:
        sources = config["reuse_from"]
        if not isinstance(sources, list) or not sources or any(not isinstance(item, str) for item in sources):
            raise ValueError("reuse_from 必须包含已有评测目录")
        config["reuse_from"] = [absolute(item) for item in sources]
        if len(set(config["reuse_from"])) != len(sources) or config["output_dir"] in config["reuse_from"]:
            raise ValueError("复用目录重复或指向当前输出目录")
    config["fingerprint_cache"] = absolute(config.get("fingerprint_cache", str(Path(config["output_dir"]).parent / ".evaluation-fingerprints")))
    timing = config.setdefault("timing", {"enabled": False, "warmup_per_source": 0})
    require_fields(timing, {"enabled", "warmup_per_source"}, {"enabled", "warmup_per_source"}, "timing")
    if type(timing["enabled"]) is not bool or type(timing["warmup_per_source"]) is not int or timing["warmup_per_source"] < 0:
        raise ValueError("Invalid timing configuration")
    if timing["enabled"] and timing["warmup_per_source"] < 1:
        raise ValueError("Timed evaluation requires real warmup questions")
    config.setdefault("partition", "round_robin")
    if config["partition"] not in ("round_robin", "balanced", "dynamic"):
        raise ValueError("Unknown partition policy")
    devices = config["devices"]
    if not isinstance(devices, list) or not devices or len(devices) != len(set(devices)):
        raise ValueError("devices must contain distinct device names")
    if any(not isinstance(device, str) or not device.startswith("cuda:") or not device[5:].isdigit() for device in devices):
        raise ValueError("Select explicit cuda:N devices")
    config.setdefault("commit_rows", 256)
    if type(config["commit_rows"]) is not int or config["commit_rows"] < 1:
        raise ValueError("commit_rows must be a positive integer")
    config.setdefault("batch_reference_rows", 1)
    if type(config["batch_reference_rows"]) is not int or config["batch_reference_rows"] < 0:
        raise ValueError("batch_reference_rows 必须为非负整数")
    runtimes = config.setdefault("runtimes", {})
    for name, runtime in runtimes.items():
        require_fields(runtime, {"python", "pythonpath", "env", "cache_dir"}, {"python"}, "runtime " + name)
        # 保留虚拟环境入口，Python 根据该路径确定自己的 site-packages。
        runtime["python"] = absolute(runtime["python"], resolve=False)
        runtime["pythonpath"] = [absolute(item) for item in runtime.get("pythonpath", [])]
        if "cache_dir" in runtime:
            runtime["cache_dir"] = absolute(runtime["cache_dir"])
        runtime.setdefault("env", {})
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in runtime["env"].items()):
            raise ValueError("Runtime environment values must be strings")
        if set(runtime["env"]) & {"PYTHONPATH", "CUDA_VISIBLE_DEVICES", "HOME", "TMPDIR"}:
            raise ValueError("Runtime environment cannot override managed process paths or device visibility")
    for collection in ("models", "datasets"):
        if collection == 'datasets':
            expanded = []
            catalogs = {}
            if (groups or all_datasets) and not any(item.get('format') == 'catalog' for item in config['datasets']):
                raise ValueError('--group 和 --all 要求配置使用 catalog，以完整目录选择来源')
            for dataset in config['datasets']:
                if dataset.get('format') != 'catalog':
                    if groups or all_datasets:
                        raise ValueError('分组选择要求全部输入共用 catalog')
                    expanded.append(dataset)
                    continue
                catalog_path = Path(absolute(dataset['path']))
                catalog = json.loads(catalog_path.read_text())
                if catalog['protocol'] != 'decision-record-v1':
                    raise ValueError('正式评测目录的记录协议不符')
                identifiers = [item['id'] for item in catalog['datasets']]
                if len(identifiers) != len(set(identifiers)):
                    raise ValueError('正式评测目录存在重复记录标识')
                key = (str(catalog_path), dataset.get('benchmark', 'standard'))
                if groups or all_datasets:
                    if key in catalogs:
                        if catalogs[key] != dataset.get('selection', {}):
                            raise ValueError('同一目录的来源筛选条件不一致')
                        continue
                    catalogs[key] = dataset.get('selection', {})
                members = catalog_members(catalog, groups if groups else None if all_datasets else [dataset['group']], key[1])
                requested_sources = set(dataset.get('selection', {}).get('source_ids', []))
                selected_sources = set()
                for item in members:
                    value = {key: item[key] for key in ('id', 'format', 'path', 'group')}
                    value['path'] = str((catalog_path.parent / item['path']).resolve())
                    value['group'] = evaluation_group(value['group'])
                    value['selection'] = {**dataset.get('selection', {}), **item.get('selection', {})}
                    sources = set(item.get('sources', {}))
                    if 'source_ids' in value['selection']:
                        sources &= set(value['selection']['source_ids'])
                    if requested_sources:
                        sources &= requested_sources
                        if not sources:
                            continue
                        value['selection']['source_ids'] = sorted(sources)
                    selected_sources.update(sources)
                    if any(previous['id'] == value['id'] and previous != value for previous in expanded):
                        raise ValueError('同一目录记录的定义或筛选条件冲突：' + value['id'])
                    if value in expanded:
                        continue
                    if any(previous['path'] == value['path'] for previous in expanded):
                        raise ValueError('同一评测文件重复登记：' + value['path'])
                    expanded.append(value)
                if requested_sources - selected_sources:
                    raise ValueError('所选来源缺失：' + str(sorted(requested_sources - selected_sources)))
            config['datasets'] = expanded
        items = config[collection]
        if not isinstance(items, list) or not items:
            raise ValueError(collection + " must be a nonempty array")
        identifiers = [item["id"] for item in items]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Repeated " + collection + " id")
        if any(not isinstance(item, str) or not item or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in item) or item in (".", "..") for item in identifiers):
            raise ValueError("IDs must be safe directory names")
    for model in config["models"]:
        require_fields(model, {"id", "kind", "path", "modelhub_download", "base", "base_modelhub_download", "sources", "runtime", "max_input_tokens", "temperature", "batch_size", "batch_tokens", "batch_kinds", "multi_choice_mode", "candidate_token_budget", "model_devices", "model_device_groups", "optimization"},
                       {"id", "kind", "path"}, "model")
        if 'optimization' in model:
            from training.runtime.optimization import InferencePolicy
            if not isinstance(model['optimization'], dict):
                raise ValueError('模型 optimization 必须为参数对象')
            InferencePolicy(**model['optimization'])
        if model["kind"] not in MODEL_KINDS:
            raise ValueError("Unknown model kind: " + model["kind"])
        if model['kind'] != 'checkpoint':
            from .native_transport import CANDIDATE_TRANSPORT
            model['candidate_transport'] = CANDIDATE_TRANSPORT
        multi_device_kinds = {"elephant", "d3", "clef", "kev", "onejev", "startlux"}
        if "model_device_groups" in model:
            groups = model["model_device_groups"]
            if ("model_devices" in model or model["kind"] not in multi_device_kinds
                    or not isinstance(groups, list) or not groups
                    or any(not isinstance(group, list) or len(group) < 2 for group in groups)):
                raise ValueError('模型设备分组要求支持跨设备的发布模型和非空的 CUDA 设备组，且不能同时设置 model_devices')
            placement = [value for group in groups for value in group]
            if (any(not isinstance(value, str) or not value.startswith('cuda:')
                    or not value[5:].isdigit() for value in placement)
                    or len(set(placement)) != len(placement)
                    or devices != [group[0] for group in groups]):
                raise ValueError('模型设备分组必须互不重叠，devices 必须依次指定各组首个 CUDA 设备')
        if "model_devices" in model:
            placement = model["model_devices"]
            if (model["kind"] not in multi_device_kinds or not isinstance(placement, list) or len(placement) < 2
                    or len(set(placement)) != len(placement) or devices != [placement[0]]
                    or any(not isinstance(value, str) or not value.startswith('cuda:')
                           or not value[5:].isdigit() for value in placement)):
                raise ValueError('跨设备模型要求支持跨设备的发布模型、互不重复的 CUDA 设备和一个主工作进程')
        for key, download_key in (("path", "modelhub_download"), ("base", "base_modelhub_download")):
            if download_key not in model:
                if key in model:
                    model[key] = absolute(model[key])
                continue
            if key not in model:
                raise ValueError(f"{download_key} requires {key}")
            download = model[download_key]
            require_fields(download, {"mid", "vid", "root", "disable_d7y_proxy"}, {"mid", "vid"}, download_key)
            if any(type(download[key]) is not int or download[key] <= 0 for key in ("mid", "vid")):
                raise ValueError("ModelHub mid and vid must be positive integers")
            if type(download.get("disable_d7y_proxy", False)) is not bool:
                raise ValueError("disable_d7y_proxy must be a boolean")
            model[key] = os.path.abspath(absolute(model[key], resolve=False))
            download["root"] = os.path.abspath(absolute(download.get("root", model[key]), resolve=False))
            Path(model[key]).relative_to(download["root"])
            if download_models:
                from .modelhub_download import ensure_download
                ensure_download(download["root"], download["mid"], download["vid"],
                                disable_d7y_proxy=download.get("disable_d7y_proxy", False))
        if "sources" in model:
            model["sources"] = absolute(model["sources"])
        model["name"] = model["id"]
        checkpoint_config = Path(model["path"]) / "model.json"
        checkpoint_method = (
            json.loads(checkpoint_config.read_text()).get("method", "openjev")
            if (model["kind"] == "checkpoint" and checkpoint_config.is_file()
                and not (checkpoint_config.parent / "kev.json").is_file())
            else None
        )
        openjev = checkpoint_method in ("openjev", "independent_candidate_lora_nll_brier")
        slot_checkpoint = checkpoint_method in ("v3", "v4", "shield_jev")
        published_batch = model["kind"] in {"elephant", "d3", "clef", "kev", "onejev", "startlux"}
        if openjev or published_batch:
            model.setdefault("batch_size", 32)
            model.setdefault("batch_tokens", 32768)
        elif slot_checkpoint and not timing["enabled"] and model.get("multi_choice_mode", "native") != "option_noul":
            model.setdefault("batch_size", 32)
            model.setdefault("batch_tokens", 32768)
        if model.get("runtime") is not None and model["runtime"] not in runtimes:
            raise ValueError("Unknown model runtime")
        if model["kind"] != "checkpoint" and "sources" not in model:
            raise ValueError("Published models require their original source directory")
        if "max_input_tokens" in model and (type(model["max_input_tokens"]) is not int or model["max_input_tokens"] < 1):
            raise ValueError("max_input_tokens must be a positive integer")
        if model["kind"] != "checkpoint" and "temperature" in model:
            raise ValueError("Published models use their native temperatures")
        for key in ("batch_size", "batch_tokens", "candidate_token_budget"):
            if key in model and (type(model[key]) is not int or model[key] < 1):
                raise ValueError(key + " must be a positive integer")
        if "candidate_token_budget" in model and model["kind"] != "checkpoint":
            raise ValueError("Candidate token budgeting requires a checkpoint model")
        if model.get("batch_size", 1) > 1 and ((model["kind"] != "checkpoint" and not published_batch) or "batch_tokens" not in model):
            raise ValueError("批量评测要求受支持的模型和填充 token 预算")
        if "batch_kinds" in model:
            from core.records import KINDS
            kinds = model["batch_kinds"]
            if (model.get("batch_size", 1) < 2 or not isinstance(kinds, list) or not kinds
                    or any(not isinstance(kind, str) or kind not in KINDS for kind in kinds)
                    or len(set(kinds)) != len(kinds)):
                raise ValueError("batch_kinds 要求批量评测及互不重复的正式题型")
        mode = model.get("multi_choice_mode")
        if mode is not None and mode not in ("native", "option_noul"):
            raise ValueError("Unknown multi-choice execution mode")
        if model["kind"] != "checkpoint" and mode == "native":
            raise ValueError("Published model requires option_noul mode")
        if not (openjev or published_batch) and (timing["enabled"] or mode == "option_noul") and model.get("batch_size", 1) != 1:
            raise ValueError("Timed or option_noul evaluation requires batch size one")
    for dataset in config["datasets"]:
        require_fields(dataset, {"id", "format", "path", "group", "benchmark", "selection"},
                       {"id", "format", "path", "group"}, "dataset")
        dataset["path"] = absolute(dataset["path"])
        if dataset["format"] not in ("grc_directory", "grc_manifest", "multi_choice_manifest", "benchmark", "typed_jsonl", "native_flat_jsonl", "jsonl"):
            raise ValueError("Unknown dataset format")
        if dataset["group"] not in GROUPS:
            raise ValueError("Unknown reporting group")
        if dataset["format"] == "grc_directory" and dataset["group"] not in ("ALL_GRC", "ALL_FINANCE", "ALL_LAW"):
            raise ValueError("GRC directory requires a registered GRC, finance or law reporting group")
        if dataset["format"] == "multi_choice_manifest" and dataset["group"] != "MULTI_CHOICE":
            raise ValueError("Multi-choice manifest requires its independent reporting group")
        selection = dataset.setdefault("selection", {})
        require_fields(selection, {"ids", "exclude_ids", "source_ids", "kinds", "limit", "limit_per_tag"}, set(), "selection")
        for key in ("ids", "exclude_ids", "source_ids", "kinds"):
            if key in selection and (not isinstance(selection[key], list) or not selection[key] or len(set(selection[key])) != len(selection[key])):
                raise ValueError("Selection lists must be nonempty and distinct")
        selection["exclude_ids"] = list(dict.fromkeys([
            *selection.get("exclude_ids", []), *EXCLUDED_OVERLENGTH_INPUTS,
        ]))
        if "limit" in selection and (type(selection["limit"]) is not int or selection["limit"] < 1):
            raise ValueError("Selection limit must be positive")
        if "limit_per_tag" in selection and (type(selection["limit_per_tag"]) is not int or selection["limit_per_tag"] < 1):
            raise ValueError("Selection limit_per_tag must be positive")
        if dataset["format"] == "benchmark" and "benchmark" not in dataset:
            raise ValueError("benchmark datasets require a registered benchmark name")
    return config


def source_identity(root):
    root = Path(root)
    result = {str(path.relative_to(root)): file_sha(path)
            for folder in ("evaluators", "clients", "core", "metrics", "rewards", "training/methods")
            for path in sorted((root / folder).rglob("*.py"))}
    name = 'training/runtime/inference_attention.py'
    result[name] = file_sha(root / name)
    name = 'training/batching/packed.py'
    result[name] = file_sha(root / name)
    for name in ('training/runtime/optimization.py', 'training/runtime/model_parallel.py', 'training/runtime/kernels.py'):
        stat = (root / name).stat()
        result[name] = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return result


def cached_file_sha(path, cache):
    path = path.resolve(strict=True)
    stat = path.stat()
    signature = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}
    receipt = Path(cache) / (digest(signature) + ".json")
    if receipt.is_file():
        value = json.loads(receipt.read_text())
        if value["file"] != signature or value["receipt_sha256"] != digest({"file": signature, "sha256": value["sha256"]}):
            raise ValueError("Cached file fingerprint is invalid")
        return value["sha256"]
    actual = file_sha(path)
    after = path.stat()
    if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
        raise ValueError("Model file changed while hashing: " + str(path))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    value = {"file": signature, "sha256": actual}
    value["receipt_sha256"] = digest(value)
    # 不同校验进程使用独立的中间文件，最终记录包含相同的文件身份。
    temporary = receipt.with_name(receipt.name + "." + str(os.getpid()))
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
    temporary.replace(receipt)
    return actual


def model_identity(model, cache=None):
    roots = {key: Path(model[key]) for key in ("path", "base", "sources") if key in model}
    if model["kind"] == "checkpoint" and "base" not in roots:
        kev = roots["path"] / "kev.json"
        config = json.loads((kev if kev.is_file() else roots["path"] / "model.json").read_text())
        roots["base"] = Path(config["base"]["model_path"] if kev.is_file() else config["model_id"])
    result = {}
    for label, root in roots.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        download_key = {"path": "modelhub_download", "base": "base_modelhub_download"}.get(label)
        receipt = None
        if download_key in model:
            receipt = Path(model[download_key].get("root", root)) / ".shield-jev-modelhub.json"
        files = [path for path in sorted(root.rglob("*")) if path.is_file()
                 and "__pycache__" not in path.parts and ".git" not in path.parts
                 and path != receipt
                 ]
        if not files:
            raise ValueError("Empty model or source directory: " + str(root))
        result[label] = {str(path.relative_to(root)): cached_file_sha(path, cache) if cache else file_sha(path) for path in files}
    return result
