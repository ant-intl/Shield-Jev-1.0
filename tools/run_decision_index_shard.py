#!/usr/bin/env python3
"""
Sharded multi-GPU Decision Index (0.3 / 0.4 Public Suite) evaluator for Shield-Jev 1.0 / Elephant-1.

Guarantees 100% prompt, attention-mask, and slot_lm readout parity with Elephant-1's
official OneJev qev @81ce62f + serve.patch runtime, while running natively on our
Shield-Jev 1.0 LoRA checkpoints (or raw Elephant-1 via --base-only) with zero-OOM LazyBlockMask.
"""
import argparse
import bisect
import collections
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JEV_EVAL_SDPA_QUERY_CHUNK", "4096")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SHIELD_JEV_ROOT = Path(".")
DI_KIT_ROOT = SHIELD_JEV_ROOT / "tools" / "decision_index_kit"
for _p in (str(SHIELD_JEV_ROOT), str(DI_KIT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Verbatim OneJev @81ce62f qev/prompt.py constants & helpers
SYSTEM_PROMPT = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NOT_ONE_TOKEN = {
    "BQ", "BZ", "CJ", "CQ", "CZ", "DQ", "DZ", "EJ", "EY", "FJ", "FQ", "FV", "FZ",
    "GJ", "GK", "GQ", "GZ", "HJ", "IY", "JF", "JG", "JH", "JL", "JN", "JQ",
}
SLOT_LABELS = tuple(
    list(LETTERS)
    + [a + b for a in LETTERS for b in LETTERS if a + b not in _NOT_ONE_TOKEN][: 256 - len(LETTERS)]
)
MAX_SLOTS = len(SLOT_LABELS)

NOUL_DEFAULT_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
NOUL_DEFAULT_TRUE = "the statement is true / the answer is yes"
NOUL_DEFAULT_FALSE = "the statement is false / the answer is no"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def render_entry(entry) -> str:
    if entry is None:
        return ""
    if isinstance(entry, str):
        return entry.strip()
    return json.dumps(entry, ensure_ascii=False, indent=2)


def render_state(state) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=2)


def render_question_qev(q: dict):
    """Render one Decision Index question into (kind, labels, suffix) verbatim from qev/prompt.py."""
    kind = q.get("type")
    if kind == "noul":
        instructions = render_entry(q.get("instructions")) or NOUL_DEFAULT_INSTRUCTIONS
        crit = q.get("criteria") or {}
        t = render_entry(crit.get("true")) if (isinstance(crit, dict) and crit.get("true") is not None) else NOUL_DEFAULT_TRUE
        f = render_entry(crit.get("false")) if (isinstance(crit, dict) and crit.get("false") is not None) else NOUL_DEFAULT_FALSE
        labels, names, descs = ["yes", "no"], ["yes", "no"], [t, f]
    elif kind == "choice":
        instructions = render_entry(q.get("instructions")) or "Which option applies to the state?"
        crit = q["criteria"]
        labels = list(crit.keys())
        names = list(labels)
        descs = [crit[k] for k in labels]
    elif kind == "score":
        instructions = render_entry(q.get("instructions")) or "Which level describes the state?"
        crit = q["criteria"]
        labels = [str(i) for i in range(len(crit))]
        names = [f"level {i}" for i in range(len(crit))]
        descs = list(crit)
    else:
        raise ValueError(f"Unsupported question type: {kind}")

    if len(labels) > MAX_SLOTS:
        raise ValueError(f"{len(labels)} options exceed MAX_SLOTS={MAX_SLOTS}")

    letters = list(SLOT_LABELS[: len(labels)])
    lines = []
    for letter, name, desc in zip(letters, names, descs):
        text = render_entry(desc)
        if text:
            lines.append(f"{letter}. {name}: {text}")
        else:
            lines.append(f"{letter}. {name}")
    header = "Rate the state:" if kind == "score" else "Question:"
    answer_line = (
        "Answer with one letter: {letters}."
        if len(letters) <= len(LETTERS)
        else "Answer with one label: {letters}."
    )
    suffix = (
        f"{header} {instructions}\n\n"
        f"Options:\n" + "\n".join(lines) + "\n\n"
        + answer_line.format(letters=", ".join(letters))
    )
    return kind, labels, suffix


def encode_qev_branch(tokenizer, state, suffix: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"<state>\n{render_state(state)}\n</state>\n\n{suffix}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    prefix = bisect.bisect_right([b for _, b in enc["offset_mapping"]], prompt.rindex(suffix))
    return enc["input_ids"], prefix


def stage_base_model(src_dir: Path, dst_dir: Path):
    """Fast-stage Elephant-1 once to node-local NVMe /tmp to avoid slow NAS reads across ranks."""
    marker = dst_dir / ".staged_ok"
    if marker.exists() and (dst_dir / "model.safetensors").exists():
        print(f"[stage] reusing local base model at {dst_dir}", flush=True)
        return dst_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total_bytes = 0
    for item in sorted(src_dir.iterdir()):
        if item.is_file():
            target = dst_dir / item.name
            if not target.exists() or target.stat().st_size != item.stat().st_size:
                shutil.copyfile(item, target)
            total_bytes += target.stat().st_size
    marker.write_text(f"staged_from={src_dir}\n")
    dt = max(time.time() - t0, 1e-3)
    print(f"[stage] staged {total_bytes/1e9:.2f} GB to {dst_dir} in {dt:.1f}s ({total_bytes/1e6/dt:.1f} MB/s)", flush=True)
    return dst_dir


def gpu_worker(local_rank: int, args_dict: dict, all_rows: list):
    import torch
    from torch.nn import functional as F
    from decision_index.engines import Unsupported, validate
    from decision_index.suite.io import dumps, read_jsonl
    from training.methods.shield_jev.model import ShieldJevModel
    from training.methods.shield_jev.method import attention_masks
    from training.runtime.inference_attention import install_query_chunked_sdpa

    num_local = args_dict["gpus_per_node"]
    global_rank = args_dict["shard_idx"] * num_local + local_rank
    world_size = args_dict["num_shards"] * num_local

    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    torch.manual_seed(20260919)

    chunk_size = int(os.environ.get("JEV_EVAL_SDPA_QUERY_CHUNK", "4096"))
    install_query_chunked_sdpa(chunk_size)

    my_rows = [r for i, r in enumerate(all_rows) if i % world_size == global_rank]
    out_dir = Path(args_dict["out_dir"]) / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"results_shard_{args_dict['shard_idx']:02d}_gpu_{local_rank}.jsonl"

    previous = {}
    if out_path.exists():
        for rec in read_jsonl(out_path, complete_lines_only=True):
            previous[rec["run_id"]] = rec["status"]
        if previous:
            txt = out_path.read_text(encoding="utf-8")
            if not txt.endswith("\n"):
                out_path.write_text(txt[: txt.rfind("\n") + 1], encoding="utf-8")

    pending_rows = [r for r in my_rows if previous.get(r["_evaluation"]["run_id"]) not in ("ok", "unsupported", "abstained")]
    print(
        f"[gpu {global_rank}/{world_size}] assigned={len(my_rows)} done={len(my_rows)-len(pending_rows)} pending={len(pending_rows)} out={out_path.name}",
        flush=True,
    )
    if not pending_rows:
        return

    t_load = time.perf_counter()
    model = ShieldJevModel.load(
        Path(args_dict["checkpoint"]),
        device=device,
        model_id=args_dict["local_base_model"],
    )
    model.max_length = max(model.max_length, args_dict["max_branch_tokens"])
    if args_dict["base_only"]:
        model.backbone.disable_adapter()
    model.eval()
    tokenizer = model.tokenizer
    slot_weight_fp32 = model.slot_weight.detach().float()
    temperature = float(args_dict["temperature"])
    max_branch_tokens = int(args_dict["max_branch_tokens"])
    max_request_tokens = int(args_dict["max_request_tokens"])
    model_tag = args_dict["model_tag"]

    print(
        f"[gpu {global_rank}/{world_size}] loaded model in {time.perf_counter()-t_load:.1f}s "
        f"(base_only={args_dict['base_only']}, T={temperature}, chunk={chunk_size})",
        flush=True,
    )

    counts = collections.Counter()
    t0 = time.perf_counter()
    done_now = 0

    with out_path.open("a", encoding="utf-8") as logf:
        for row in pending_rows:
            e = row["_evaluation"]
            state = row["state"]
            questions = row["questions"]
            ts_req = time.perf_counter()
            record = {**e, "started_utc": stamp(), "engine": model_tag}
            try:
                answers = {}
                total_input_tokens = 0
                branches = []
                for qid, q in questions.items():
                    qtype = q.get("type")
                    if qtype not in ("choice", "noul", "score"):
                        raise Unsupported(f"Unsupported question type {qtype}")
                    try:
                        kind, labels, suffix = render_question_qev(q)
                    except ValueError as ve:
                        raise Unsupported(str(ve)) from ve
                    ids, prefix = encode_qev_branch(tokenizer, state, suffix)
                    if len(ids) > max_branch_tokens:
                        raise Unsupported(f"branch length {len(ids)} > max_branch_tokens {max_branch_tokens}")
                    total_input_tokens += len(ids)
                    branches.append((qid, kind, labels, ids, prefix))

                if branches:
                    unique_request_tokens = branches[0][4] + sum(len(b[3]) - b[4] for b in branches)
                    if unique_request_tokens > max_request_tokens:
                        raise Unsupported(
                            f"request unique tokens {unique_request_tokens} > max_request_tokens {max_request_tokens}"
                        )
                    total_input_tokens = unique_request_tokens

                with torch.inference_mode():
                    for qid, kind, labels, ids, prefix in branches:
                        L = len(ids)
                        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                        masks = attention_masks([prefix], [L], L, device)
                        hidden = model.backbone(
                            input_ids=input_ids, attention_mask=masks, use_cache=False
                        ).last_hidden_state
                        end = hidden[0, L - 1].float()
                        n_slots = len(labels)
                        logits = F.linear(end, slot_weight_fp32[:n_slots])
                        probs = torch.softmax(logits / temperature, dim=-1).tolist()
                        if any(not math.isfinite(p) for p in probs):
                            raise RuntimeError(f"Non-finite probabilities for {e['run_id']}:{qid}")
                        if kind == "noul":
                            # slot 0 = 'A' (yes), slot 1 = 'B' (no)
                            answers[qid] = {"type": "noul", "noul": float(probs[0])}
                        elif kind == "choice":
                            best_i = max(range(n_slots), key=probs.__getitem__)
                            answers[qid] = {
                                "type": "choice",
                                "choice": labels[best_i],
                                "probabilities": {k: float(v) for k, v in zip(labels, probs)},
                            }
                        else:
                            best_i = max(range(n_slots), key=probs.__getitem__)
                            answers[qid] = {
                                "type": "score",
                                "score": int(labels[best_i]),
                                "probabilities": {k: float(v) for k, v in zip(labels, probs)},
                            }
                        if L > 8192:
                            del hidden, input_ids, masks
                            torch.cuda.empty_cache()

                response = {
                    "model": model_tag,
                    "answers": answers,
                    "usage": {"input_tokens": total_input_tokens},
                }
                validate(questions, response)
                record.update(status="ok", response=response)
            except Unsupported as exc:
                record.update(status="unsupported", error=str(exc))
            except torch.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                record.update(status="error", error=str(exc), exception="OutOfMemoryError")
                logf.write(dumps(record) + "\n")
                logf.flush()
                raise
            except Exception as exc:
                record.update(
                    status="error",
                    error=str(exc),
                    exception=type(exc).__name__,
                    traceback=traceback.format_exc(),
                )

            elapsed_ms = (time.perf_counter() - ts_req) * 1000.0
            record.update(
                completed_utc=stamp(),
                total_wall_ms=elapsed_ms,
                model_request_wall_ms=elapsed_ms,
            )
            logf.write(dumps(record) + "\n")
            counts[record["status"]] += 1
            done_now += 1

            if done_now % 20 == 0:
                logf.flush()
            if done_now % 200 == 0 or done_now == len(pending_rows):
                logf.flush()
                el = time.perf_counter() - t0
                rate = done_now / max(el, 1e-3)
                eta_min = (len(pending_rows) - done_now) / max(rate, 1e-6) / 60.0
                print(
                    f"[gpu {global_rank}/{world_size}] {done_now}/{len(pending_rows)} "
                    f"counts={dict(counts)} rate={rate:.2f} req/s elapsed={el/60:.1f}m eta={eta_min:.1f}m",
                    flush=True,
                )
            if counts["error"] >= 10 and counts["ok"] == 0:
                logf.flush()
                raise RuntimeError("10 consecutive errors with 0 successes; aborting.")

    print(f"[gpu {global_rank}/{world_size}] FINISHED counts={dict(counts)} total_min={(time.perf_counter()-t0)/60:.1f}m", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-dir", type=Path, required=True)
    p.add_argument("--edition", default="0.3")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--base-model", type=Path, default=Path("./models/base_model"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-tag", required=True)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--gpus-per-node", type=int, default=4)
    p.add_argument("--local-rank", type=int, default=-1, help="If >=0, run single GPU worker directly without mp.spawn")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-branch-tokens", type=int, default=32768)
    p.add_argument("--max-request-tokens", type=int, default=65536)
    p.add_argument("--only-benchmarks", default="", help="Optional comma-separated catalog_ids, e.g. '4,5,59'")
    p.add_argument("--limit-per-bench", type=int, default=0, help="Optional cap per benchmark for fast parity tests")
    p.add_argument("--base-only", action="store_true", help="Disable LoRA adapter to evaluate raw Elephant-1")
    args = p.parse_args()

    from decision_index.suite.io import Suite

    suite = Suite(args.suite_dir, args.edition)
    only_set = {int(x.strip()) for x in args.only_benchmarks.split(",") if x.strip()} if args.only_benchmarks else None
    per_bench = collections.Counter()
    all_rows = []
    for row in suite.rows(apply_exclusions=True):
        cid = row["_evaluation"]["catalog_id"]
        if only_set is not None and cid not in only_set:
            continue
        if args.limit_per_bench > 0 and per_bench[cid] >= args.limit_per_bench:
            continue
        per_bench[cid] += 1
        all_rows.append(row)

    # Sort deterministically by (catalog_id, run_id) so strided sharding balances every benchmark evenly across GPUs
    all_rows.sort(key=lambda r: (r["_evaluation"]["catalog_id"], r["_evaluation"]["run_id"]))
    print(
        f"[main shard {args.shard_idx}/{args.num_shards}] loaded {len(all_rows)} rows across {len(per_bench)} benchmarks",
        flush=True,
    )

    local_base = stage_base_model(args.base_model, Path("/tmp/di_base_elephant1"))
    args_dict = {
        "checkpoint": str(args.checkpoint),
        "local_base_model": str(local_base),
        "out_dir": str(args.out_dir),
        "model_tag": args.model_tag,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "gpus_per_node": args.gpus_per_node,
        "temperature": args.temperature,
        "max_branch_tokens": args.max_branch_tokens,
        "max_request_tokens": args.max_request_tokens,
        "base_only": args.base_only,
    }

    if args.local_rank >= 0:
        gpu_worker(args.local_rank, args_dict, all_rows)
        return

    if args.gpus_per_node == 1:
        gpu_worker(0, args_dict, all_rows)
    else:
        mp.set_start_method("spawn", force=True)
        procs = []
        for rank in range(args.gpus_per_node):
            proc = mp.Process(target=gpu_worker, args=(rank, args_dict, all_rows))
            proc.start()
            procs.append(proc)
        failed = []
        for rank, proc in enumerate(procs):
            proc.join()
            if proc.exitcode != 0:
                failed.append((rank, proc.exitcode))
        if failed:
            raise RuntimeError(f"GPU workers failed: {failed}")
    print(f"[main shard {args.shard_idx}/{args.num_shards}] ALL GPUs COMPLETED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
