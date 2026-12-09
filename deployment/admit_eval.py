"""Idempotently admit an evaluation output dir (identity.json + worker dirs) on Node 0."""
import argparse
import fcntl
import json
from pathlib import Path

from evaluators.unified_config import load_config
from evaluators.unified_runtime import (
    identity,
    read_json,
    resolved_config_paths,
    worker_folder,
    write_json,
    write_status,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    config = load_config(args.config, model_id=args.model, download_models=False)
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        id_path = output / "identity.json"
        if id_path.is_file():
            current = read_json(id_path)
            if resolved_config_paths(current["config"]) != resolved_config_paths(config):
                raise ValueError("Existing admitted identity.json disagrees with config")
            state = "reused_admitted"
        else:
            current = identity(config)
            write_json(output / "config.json", config)
            write_json(id_path, current)
            write_status(output, {"state": "admitted", "expected_rows": current["scope"]["rows"]})
            state = "admitted"
        for rank in range(len(config["devices"])):
            worker_folder(output, config["models"][0]["id"], rank).mkdir(parents=True, exist_ok=True)
        marker = output / ".admitted.done"
        tmp = output / ".admitted.done.tmp"
        tmp.write_text(json.dumps({"state": state, "run_id": current["run_id"], "rows": current["scope"]["rows"]}) + "\n")
        tmp.replace(marker)
    print(json.dumps({"event": "admit_complete", "state": state, "output_dir": str(output), "rows": current["scope"]["rows"]}), flush=True)


if __name__ == "__main__":
    main()
