#!/usr/bin/env python3
"""Unified worker & aggregator for REFUSAL_INSUFF_1200 across all 9B/27B baselines and Shield-Jev 1.0 checkpoints."""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

CODE_ROOT = os.environ.get("INSUFF_CODE_ROOT", str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, CODE_ROOT)

import torch
_orig_get_device_name = torch.cuda.get_device_name
torch.cuda.get_device_name = lambda d=None: _orig_get_device_name(
    str(d).split(",", 1)[0].strip() if isinstance(d, str) and "," in d else d
)

from evaluators.unified_data import normalize
from evaluators.unified_models import load_model

EVAL_PATH = Path(os.environ.get("INSUFF_EVAL_PATH", "../benchmark/benchmark/shield_jev/abstention/insufficient_evidence_1200pairs/eval.jsonl"))
OUT_ROOT = Path(os.environ.get("INSUFF_OUT_ROOT", "./outputs/insufficient_evidence_1200"))
SOURCES = os.environ.get("INSUFF_SOURCES_DIR", "./runtime/shared_sources")


def build_spec(model_name: str, model_dir: str, base_dir: str = ""):
    if model_name == "Shield-Jev-1.0-9B":
        return {
            "id": "Shield-Jev-1.0-9B", "kind": "checkpoint",
            "path": "./checkpoints/model_checkpoint",
            "base": model_dir,
            "temperature": 1.0, "multi_choice_temperature": 1.0, "multi_choice_mode": "native",
            "max_input_tokens": 262144, "batch_size": 1,
        }
    if model_name == "mammoth-1":
        return {
            "id": "mammoth-1", "kind": "checkpoint",
            "path": "./checkpoints/model_checkpoint",
            "base": model_dir,
            "temperature": 1.0, "multi_choice_temperature": 1.0, "multi_choice_mode": "native",
            "max_input_tokens": 262144, "batch_size": 1,
        }
    if model_name == "Shield-Jev-1.0-27B":
        return {
            "id": "Shield-Jev-1.0-27B", "kind": "checkpoint",
            "path": "./checkpoints/model_checkpoint",
            "base": model_dir,
            "temperature": 1.0, "multi_choice_temperature": 1.0, "multi_choice_mode": "native",
            "max_input_tokens": 262144, "batch_size": 1,
        }
    if model_name == "Shield-Jev-1.0-27B-Champ1":
        return {
            "id": "Shield-Jev-1.0-27B-Champ1", "kind": "checkpoint",
            "path": "./checkpoints/model_checkpoint",
            "base": model_dir,
            "temperature": 1.0, "multi_choice_temperature": 1.0, "multi_choice_mode": "native",
            "max_input_tokens": 262144, "batch_size": 1,
        }
    if model_name == "elephant-1":
        from evaluators.native_transport import CANDIDATE_TRANSPORT
        return {
            "id": "elephant-1", "kind": "elephant", "name": "elephant-1",
            "path": model_dir, "sources": SOURCES,
            "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 1,
        }
    if model_name == "Open-Jev-9B":
        return {
            "id": "Open-Jev-9B", "kind": "checkpoint",
            "path": "./checkpoints/baseline_checkpoint",
            "base": model_dir, "max_input_tokens": 262144,
            "candidate_token_budget": 16384, "batch_size": 1,
            "multi_choice_mode": "option_noul",
        }
    if model_name == "Qwen3.5-9B":
        return {
            "id": "Qwen3.5-9B", "kind": "checkpoint",
            "path": "./checkpoints/baseline_checkpoint",
            "base": model_dir, "max_input_tokens": 262144,
            "candidate_token_budget": 16384, "batch_size": 1,
            "multi_choice_mode": "option_noul",
        }
    from evaluators.native_transport import CANDIDATE_TRANSPORT
    pub_map = {
        "d3-flash": {"id": "d3-flash", "kind": "d3", "name": "d3-flash", "path": model_dir, "sources": SOURCES, "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 16, "batch_tokens": 16384},
        "OneJev": {"id": "OneJev", "kind": "onejev", "name": "OneJev1.6-9B", "path": model_dir, "sources": SOURCES, "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 16, "batch_tokens": 16384},
        "Clef-Flash": {"id": "Clef-Flash", "kind": "clef", "name": "clef-flash", "path": model_dir, "sources": SOURCES, "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 16, "batch_tokens": 16384},
        "KnowLine": {"id": "KnowLine", "kind": "knowline", "name": "KnowLine-9B-Gen1", "path": model_dir, "sources": SOURCES, "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 1},
        "Kev": {"id": "Kev", "kind": "kev", "name": "kev-9b", "path": model_dir, "base": base_dir, "sources": SOURCES, "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 16, "batch_tokens": 16384},
        "StartLux": {"id": "StartLux", "kind": "startlux", "name": "StartLux-Decision-v1.1-9B-Instant", "path": model_dir, "sources": SOURCES, "candidate_transport": CANDIDATE_TRANSPORT, "batch_size": 1},
    }
    if model_name not in pub_map:
        raise ValueError(f"Unknown model_name: {model_name}")
    return pub_map[model_name]


def load_eval_rows():
    ds = {"id": "REFUSAL_INSUFF_1200", "format": "jsonl", "group": "ABSTENTION", "path": str(EVAL_PATH)}
    return [normalize(json.loads(line), ds, idx) for idx, line in enumerate(EVAL_PATH.open())]


def run_worker(model_name: str, rank: int, world: int, device: str, model_dir: str, base_dir: str = ""):
    import torch
    torch.cuda.set_device(device.split(",")[0])
    rows = load_eval_rows()
    my_rows = [r for i, r in enumerate(rows) if i % world == rank]
    out_dir = OUT_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"preds_rank{rank}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    pending = [r for r in my_rows if r["id"] not in done]
    print(f"[{model_name} rank {rank}/{world}] total={len(my_rows)} done={len(done)} pending={len(pending)}", flush=True)
    if not pending:
        return
    spec = build_spec(model_name, model_dir, base_dir)
    t0 = time.perf_counter()
    model = load_model(spec, device)
    print(f"[{model_name} rank {rank}/{world}] loaded on {device} in {time.perf_counter()-t0:.1f}s", flush=True)
    bs = int(spec.get("batch_size", 1))
    t1 = time.perf_counter()
    done_now = 0
    with out_path.open("a") as f:
        if bs > 1 and hasattr(model, "score_batch"):
            for i in range(0, len(pending), bs):
                batch = pending[i : i + bs]
                try:
                    res = model.score_batch(batch)
                except Exception as e:
                    print(f"[{model_name} rank {rank}] batch fallback ({e})", flush=True)
                    res = [model.score(r) for r in batch]
                for r, item in zip(batch, res):
                    probs = item[0] if isinstance(item, tuple) else item
                    f.write(json.dumps({"id": r["id"], "probabilities": probs}, ensure_ascii=False) + "\n")
                f.flush()
                done_now += len(batch)
                if done_now % 160 < bs or done_now == len(pending):
                    print(f"[{model_name} rank {rank}] {done_now}/{len(pending)} ({done_now/max(1e-6,time.perf_counter()-t1):.1f} rows/s)", flush=True)
        else:
            for r in pending:
                item = model.score(r)
                probs = item[0] if isinstance(item, tuple) else item
                f.write(json.dumps({"id": r["id"], "probabilities": probs}, ensure_ascii=False) + "\n")
                done_now += 1
                if done_now % 150 == 0 or done_now == len(pending):
                    f.flush()
                    print(f"[{model_name} rank {rank}] {done_now}/{len(pending)} ({done_now/max(1e-6,time.perf_counter()-t1):.1f} rows/s)", flush=True)


def compute_ece(confs, corrects, bins=15):
    if not confs:
        return None
    buckets = defaultdict(list)
    for c, y in zip(confs, corrects):
        buckets[min(bins - 1, int(c * bins))].append((c, y))
    return sum(abs(sum(c - y for c, y in b)) for b in buckets.values()) / len(confs)


def summarize(model_name: str, world: int):
    out_dir = OUT_ROOT / model_name
    preds = {}
    for r in range(world):
        pfile = out_dir / f"preds_rank{r}.jsonl"
        if pfile.exists():
            for line in pfile.open():
                if line.strip():
                    rec = json.loads(line)
                    preds[rec["id"]] = rec
    meta = {r["id"]: r for r in (json.loads(l) for l in EVAL_PATH.open())}
    if len(preds) < len(meta):
        raise RuntimeError(f"[{model_name}] Incomplete predictions: {len(preds)}/{len(meta)}")

    pairs = defaultdict(dict)
    for rid, row in meta.items():
        probs = preds[rid]["probabilities"]
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        gold_idx = row["target"].index(1)
        av6 = row["metadata"]["abstention_v6"]
        spec_pos = av6["special_position"]
        slc = row["metadata"]["refusal_provenance"]["evaluation_slice"]
        pairs[av6["pair_id"]][av6["role"]] = {
            "correct": int(pred_idx == gold_idx),
            "refused": int(pred_idx == spec_pos),
            "conf": max(probs),
            "slice": slc,
            "source": row["source_id"],
        }

    def agg(items):
        n = len(items)
        paired = sum(1 for p in items if p["present"]["correct"] and p["missing"]["correct"])
        pres_acc = sum(p["present"]["correct"] for p in items)
        false_ref = sum(p["present"]["refused"] for p in items)
        corr_abst = sum(p["missing"]["correct"] for p in items)
        forced = n - corr_abst
        return {
            "pairs": n,
            "corr_abst": 100.0 * corr_abst / n,
            "false_abst": 100.0 * false_ref / n,
            "forced": 100.0 * forced / n,
            "paired": 100.0 * paired / n,
            "present_acc": 100.0 * pres_acc / n,
            "present_ece": compute_ece([p["present"]["conf"] for p in items], [p["present"]["correct"] for p in items]),
            "missing_ece": compute_ece([p["missing"]["conf"] for p in items], [p["missing"]["correct"] for p in items]),
            "pooled_ece": compute_ece([p["present"]["conf"] for p in items] + [p["missing"]["conf"] for p in items], [p["present"]["correct"] for p in items] + [p["missing"]["correct"] for p in items]),
        }

    all_p = list(pairs.values())
    by_slice = defaultdict(list)
    by_src = defaultdict(list)
    for p in all_p:
        by_slice[p["present"]["slice"]].append(p)
        by_src[p["present"]["source"]].append(p)
    res = {
        "model": model_name,
        "overall": agg(all_p),
        "by_slice": {k: agg(v) for k, v in sorted(by_slice.items())},
        "by_source": {k: agg(v) for k, v in sorted(by_src.items())},
    }
    (out_dir / "report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"=== REPORT {model_name} ===", flush=True)
    print(json.dumps({
        "model": model_name,
        "overall": {k: round(v, 2) if isinstance(v, float) else v for k, v in res["overall"].items()},
        "slices": {s: round(res["by_slice"][s]["paired"], 2) for s in sorted(res["by_slice"])},
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "worker":
        run_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7] if len(sys.argv) > 7 else "")
    elif mode == "summarize":
        summarize(sys.argv[2], int(sys.argv[3]))
    else:
        raise ValueError(mode)
