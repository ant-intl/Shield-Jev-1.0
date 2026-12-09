from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid

from training.runtime.experiment_paths import experiment_output


def _slug(value):
    value = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    if not value:
        raise ValueError("Run identity fields must contain ASCII letters or digits")
    return value[:40].rstrip("-")


def validate_training_outputs(args):
    if not getattr(args, 'output', None) and not getattr(args, 'outputs', None):
        raise ValueError('训练必须通过 --outputs 或 --output 指定实验目录')
    for key in ('output', 'outputs', 'checkpoint_dir', 'evaluation_log', 'checkpoint_archive', 'baseline_cache'):
        value = getattr(args, key, None)
        if value:
            setattr(args, key, str(experiment_output(value)))


def prepare_training_run(args, training_method="ce_brier"):
    """Allocate new managed paths, or preserve explicitly supplied legacy paths.

    No model/data access occurs here. A dry run only prints a prospective identity.
    The configuration hash describes launch arguments, not data/model file contents;
    the trainer's existing run_identity_sha256 records their verified identity later.
    """
    validate_training_outputs(args)
    managed = not getattr(args, "output", None)
    if managed and getattr(args, "checkpoint_dir", None):
        raise ValueError("--checkpoint-dir requires --output; omit both for automatic run paths")
    excluded = {"output", "checkpoint_dir", "project_root", "dry_run", "resume_training",
                "evaluation_log", "checkpoint_archive", "run_id", "launch_identity"}
    configuration = {key: value for key, value in vars(args).items() if key not in excluded}
    configuration["training_method"] = training_method
    payload = json.dumps(configuration, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), default=str).encode()
    lightweight = getattr(args, 'identity_protocol', 'legacy') == 'file-stat-v1'
    digest = (hashlib.blake2b(payload, digest_size=16).hexdigest() if lightweight
              else hashlib.sha256(payload).hexdigest())
    fields = {"method": _slug(training_method), "model": _slug(Path(args.model).name),
              "profile": _slug(getattr(args, "run_profile", "custom"))}
    dry_run = getattr(args, "dry_run", False)
    for _ in range(10):
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        nonce = uuid.uuid4().hex[:12]
        run_id = "--".join(("train", fields["method"], fields["model"], fields["profile"],
                            timestamp, "c" + digest[:12], nonce)) if managed else Path(args.output).name
        outputs_root = Path(args.outputs).resolve() if getattr(args, "outputs", None) else None
        output = outputs_root / run_id if managed else Path(args.output)
        checkpoint = output / "checkpoints" if managed else (
            Path(args.checkpoint_dir) if getattr(args, "checkpoint_dir", None) else None)
        identity = {"schema_version": 1, "run_id": run_id, "managed_paths": managed,
                    **fields, "created_at_utc": now.isoformat(),
                    ("configuration_id" if lightweight else "config_sha256"): digest,
                    "configuration": configuration,
                    "resumed_from": str(Path(args.resume_training).resolve())
                    if getattr(args, "resume_training", None) else None,
                    "artifacts": {"results": str(output),
                                  "final_checkpoint": str(checkpoint / "final" if checkpoint else output / "checkpoint"),
                                  "resume_checkpoints": str(checkpoint / "resume" if checkpoint else output / "training-checkpoints")}}
        if managed and not dry_run:
            if checkpoint.exists() or checkpoint.is_symlink():
                continue
            try:
                output.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            # Never reuse/overwrite an existing checkpoint root, even in a race.
            checkpoint.mkdir(parents=True, exist_ok=False)
            with (output / "run-identity.json").open("x", encoding="utf-8") as handle:
                json.dump(identity, handle, ensure_ascii=False, indent=2, default=str)
                handle.write("\n")
        args.output = str(output)
        args.checkpoint_dir = str(checkpoint) if checkpoint else None
        args.run_id = run_id
        args.launch_identity = identity
        print(json.dumps({"event": "training_plan" if dry_run else "training_launch", **identity},
                         ensure_ascii=False, default=str), flush=True)
        return identity
    raise FileExistsError("Could not reserve fresh result/checkpoint directories after 10 attempts")
