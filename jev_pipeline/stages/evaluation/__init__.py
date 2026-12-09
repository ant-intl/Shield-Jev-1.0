"""Stage 6: Unified benchmark evaluation plugin for Shield-Jev."""
from __future__ import annotations

import subprocess
import sys
from typing import Any

from ...registry import PluginSpec, register_plugin


def _describe_benchmark_eval(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "plugin": "benchmark_eval",
        "eval_config": params.get("eval_config"),
        "execute": bool(params.get("execute", False)),
    }


def _validate_benchmark_eval(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    if not params.get("eval_config"):
        raise ValueError("benchmark_eval requires params.eval_config (path to YAML/JSON benchmark spec)")
    return {"ok": True, "eval_config": str(params["eval_config"])}


def _run_benchmark_eval(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    _validate_benchmark_eval(params, ctx)
    cmd = [sys.executable, "-m", "evaluators.benchmark", "--config", str(params["eval_config"])]
    if params.get("extra_args"):
        cmd.extend(str(a) for a in params["extra_args"])
    if not params.get("execute", False):
        return {"plugin": "benchmark_eval", "executed": False, "command": cmd}
    proc = subprocess.run(cmd, check=True)
    return {"plugin": "benchmark_eval", "executed": True, "returncode": proc.returncode, "command": cmd}


register_plugin(
    PluginSpec(
        stage="evaluation",
        name="benchmark_eval",
        description="Run unified GRC / General / Multi-Select / Abstention evaluation via evaluators.benchmark.",
        describe=_describe_benchmark_eval,
        validate=_validate_benchmark_eval,
        run=_run_benchmark_eval,
    )
)
