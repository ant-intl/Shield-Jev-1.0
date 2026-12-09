#!/usr/bin/env python3
"""
Merge Decision Index shard outputs, score via official decision_index 0.3 scorers,
compute Calibration ECE/Brier, and generate side-by-side comparison vs Elephant-1 (9B).
"""
import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

SHIELD_JEV_ROOT = Path(".")
DI_KIT_ROOT = SHIELD_JEV_ROOT / "tools" / "decision_index_kit"
for _p in (str(SHIELD_JEV_ROOT), str(DI_KIT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decision_index.pipeline import score_run_v02
from decision_index.scoring import index02
from decision_index.scoring.metrics import prediction
from decision_index.suite.io import Suite, read_jsonl

ELEPHANT_SPACE_JSON = Path("../benchmark/benchmark/shield_jev/jev_decision_index_v0.3/data/index.json")


def merge_shards(out_dir: Path, extra_dirs=None) -> Path:
    dirs = [out_dir] + [Path(d) for d in (extra_dirs or [])]
    shard_files = []
    for d in dirs:
        sf = sorted((d / "shards").glob("results_*.jsonl"))
        if sf:
            shard_files.extend(sf)
        elif (d / "results.jsonl").exists():
            shard_files.append(d / "results.jsonl")
    if not shard_files:
        raise FileNotFoundError(f"No shard results found in {dirs}")
    best = {}
    prio = {"ok": 3, "unsupported": 2, "abstained": 2, "error": 1}
    for sf in shard_files:
        for r in read_jsonl(sf, complete_lines_only=True):
            rid = r["run_id"]
            old = best.get(rid)
            if old is None or prio.get(r.get("status"), 0) >= prio.get(old.get("status"), 0):
                best[rid] = r
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = out_dir / "results.jsonl"
    with merged.open("w", encoding="utf-8") as f:
        for rid in sorted(best):
            f.write(json.dumps(best[rid], ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"[merge] merged {len(shard_files)} shard files -> {len(best)} unique run_ids at {merged}", flush=True)
    return merged


def compute_calibration(suite, results, spec):
    """Compute BOTH official equal-benchmark Macro Calibration ECE (10 bins, excl ToolRet/BRIGHT/RouterBench)
    and Micro field-level ECE/Brier."""
    area_of = {bid: a["id"] for a in spec["areas"] for bid in a["benchmarks"]}
    # Per-benchmark 10-bin accumulators: cid -> [[count, conf_sum, acc_sum], ...], brier_sum, over95_wrong, total_n
    by_cid = {}
    bins_micro = [[0, 0.0, 0.0] for _ in range(10)]
    brier_micro = 0.0
    n_micro = 0

    for row in suite.rows(apply_exclusions=True):
        cid = row["_evaluation"]["catalog_id"]
        if cid not in area_of:
            continue
        # Official calibration_note excludes ToolRet (#2), BRIGHT (#36), RouterBench (#6) and non-hard-gold scorers
        if cid in (2, 6, 36) or row.get("scoring", {}).get("type") in ("retrieval_ranking", "routing_outcome", "forecast_probability"):
            continue
        res = results.get(row["_evaluation"]["run_id"])
        if not res or res.get("status") != "ok":
            continue
        ans = res["response"]["answers"]
        unscored = set(row.get("scoring", {}).get("unscored_fields") or [])
        accepted_list = row.get("scoring", {}).get("accepted")
        entry = by_cid.setdefault(cid, {"bins": [[0, 0.0, 0.0] for _ in range(10)], "brier": 0.0, "over95_w": 0.0, "n": 0})
        for qid, q in row["questions"].items():
            if qid in unscored:
                continue
            gold = row["expected"].get(qid)
            if gold is None:
                continue
            a = ans[qid]
            pred = prediction(q, a)
            correct = (pred in accepted_list) if accepted_list else (pred == gold)
            if q["type"] == "choice":
                probs = a["probabilities"]
                conf = float(probs[pred])
                brier = sum((float(v) - (1.0 if (k in accepted_list if accepted_list else k == gold) else 0.0)) ** 2 for k, v in probs.items())
            elif q["type"] == "noul":
                p_true = float(a["noul"])
                conf = p_true if pred else (1.0 - p_true)
                y = 1.0 if gold else 0.0
                brier = 2.0 * (p_true - y) ** 2
            else:
                continue
            bi = min(9, max(0, int(conf * 10)))
            c_val = 1.0 if correct else 0.0
            entry["bins"][bi][0] += 1
            entry["bins"][bi][1] += conf
            entry["bins"][bi][2] += c_val
            entry["brier"] += brier
            if conf >= 0.95 and not correct:
                entry["over95_w"] += 1.0
            entry["n"] += 1
            bins_micro[bi][0] += 1
            bins_micro[bi][1] += conf
            bins_micro[bi][2] += c_val
            brier_micro += brier
            n_micro += 1

    def _macro_from_cids(cid_list):
        valid = [c for c in cid_list if c in by_cid and by_cid[c]["n"] > 0]
        if not valid:
            return {"benchmarks": 0, "n": 0, "acc": None, "conf": None, "ece": None, "brier": None, "over95": None}
        B = float(len(valid))
        agg_conf = [0.0] * 10
        agg_acc = [0.0] * 10
        tot_acc = 0.0
        tot_conf = 0.0
        tot_brier = 0.0
        tot_over95 = 0.0
        tot_n = 0
        for c in valid:
            e = by_cid[c]
            nc = float(e["n"])
            tot_n += e["n"]
            tot_brier += e["brier"] / nc
            tot_over95 += e["over95_w"] / nc
            for bi in range(10):
                agg_conf[bi] += e["bins"][bi][1] / nc
                agg_acc[bi] += e["bins"][bi][2] / nc
                tot_conf += e["bins"][bi][1] / nc
                tot_acc += e["bins"][bi][2] / nc
        ece = sum(abs(agg_conf[bi] - agg_acc[bi]) for bi in range(10)) / B
        return {
            "benchmarks": len(valid),
            "n": tot_n,
            "acc": round(tot_acc / B, 4),
            "conf": round(tot_conf / B, 4),
            "ece": round(ece, 4),
            "brier": round(tot_brier / B, 4),
            "over95": round(tot_over95 / B, 4),
        }

    macro = _macro_from_cids(sorted(by_cid))
    macro["areas"] = {a["id"]: _macro_from_cids(a["benchmarks"]) for a in spec["areas"]}
    micro_acc = sum(b[2] for b in bins_micro) / max(1, n_micro)
    micro_conf = sum(b[1] for b in bins_micro) / max(1, n_micro)
    micro_ece = sum(abs(b[1] - b[2]) for b in bins_micro) / max(1, n_micro)
    macro["micro"] = {
        "n": n_micro,
        "acc": round(micro_acc, 4),
        "conf": round(micro_conf, 4),
        "ece": round(micro_ece, 4),
        "brier": round(brier_micro / max(1, n_micro), 4),
    }
    return macro

def compute_matched_index(bench_values: dict, spec: dict, present_ids: set):
    """Recompute exact Decision Index 0.3 weighted aggregation over the present benchmark subset (36/37 or 37/37)."""
    area_w = spec["area_sizing"]["fixed"]
    gold = spec.get("gold", {})
    areas_out = []
    tot_raw = 0.0
    tot_skill = 0.0
    breadth_prod = 1.0
    w_tot = sum(area_w[a["id"]] for a in spec["areas"])
    for a in spec["areas"]:
        ids = [bid for bid in a["benchmarks"] if bid in present_ids]
        ws = [gold.get(str(bid), 1.0) for bid in ids]
        ws_sum = sum(ws)
        a_raw = sum(w * bench_values[str(bid)]["raw"] for bid, w in zip(ids, ws)) / ws_sum
        a_skill = sum(w * bench_values[str(bid)]["skill"] for bid, w in zip(ids, ws)) / ws_sum
        aw = area_w[a["id"]] / w_tot
        tot_raw += aw * a_raw
        tot_skill += aw * a_skill
        breadth_prod *= (0.1 + 0.9 * a_skill) ** aw
        areas_out.append({"id": a["id"], "n": len(ids), "raw": round(a_raw * 100, 2), "skill": round(a_skill * 100, 2)})
    breadth = (breadth_prod - 0.1) / 0.9
    return {
        "n_benchmarks": len(present_ids),
        "public_skill": round(tot_skill * 100, 2),
        "raw_index": round(tot_raw * 100, 2),
        "breadth_skill": round(breadth * 100, 2),
        "areas": areas_out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--engine-name", required=True)
    p.add_argument("--edition", default="0.3")
    p.add_argument("--extra-results-dir", action="append", default=[])
    args = p.parse_args()

    merged = merge_shards(args.out_dir, extra_dirs=args.extra_results_dir)
    suite = Suite(args.suite_dir, args.edition)
    from decision_index.scoring.report import load_results
    results = load_results(merged)

    # Guard index02.benchmark_value when running partial Phase-A suite (missing track_scored benchmarks)
    _orig_bv = index02.benchmark_value
    def _safe_bv(n, s, track=None, native=None):
        if n in s["track_scored"] and track is None:
            return dict(raw=0.0, skill=0.0, coverage=0.0, random=index02.chance_of(n, s), rule="missing_in_subset")
        return _orig_bv(n, s, track=track, native=native)
    index02.benchmark_value = _safe_bv

    scores = score_run_v02(suite, results, args.engine_name, args.out_dir)
    spec = index02.spec(args.edition)

    present_ids = {r["_evaluation"]["catalog_id"] for r in suite.rows(apply_exclusions=True)}
    index_ids = {bid for a in spec["areas"] for bid in a["benchmarks"]}
    matched_ids = present_ids & index_ids

    ours_matched = compute_matched_index(scores["index_benchmarks"], spec, matched_ids)
    cal = compute_calibration(suite, results, spec)

    el_matched = None
    el_entry = None
    if ELEPHANT_SPACE_JSON.exists():
        space = json.loads(ELEPHANT_SPACE_JSON.read_text())
        el_entry = next((m for m in space["models"] if "elephant-1" in m["name"].lower()), None)
        if el_entry:
            el_matched = compute_matched_index(el_entry["benchmarks"], spec, matched_ids)

    per_bench = []
    names = {k: v["name"] for k, v in spec["chance"].items()}
    for a in spec["areas"]:
        for bid in a["benchmarks"]:
            k = str(bid)
            if bid not in matched_ids:
                continue
            ov = scores["index_benchmarks"][k]
            ev = el_entry["benchmarks"][k] if el_entry else {}
            per_bench.append({
                "id": bid,
                "area": a["id"],
                "name": names.get(k, k),
                "ours_raw": round(ov["raw"] * 100, 2),
                "el_raw": round(ev.get("raw", 0) * 100, 2) if ev else None,
                "ours_skill": round(ov["skill"] * 100, 2),
                "el_skill": round(ev.get("skill", 0) * 100, 2) if ev else None,
                "delta_skill": round((ov["skill"] - ev.get("skill", 0)) * 100, 2) if ev else None,
                "coverage": ov["coverage"],
            })

    report = {
        "engine": args.engine_name,
        "matched_benchmark_count": len(matched_ids),
        "missing_from_37": sorted(index_ids - matched_ids),
        "official_37_scores": scores["scores"],
        "ours_matched": ours_matched,
        "elephant1_matched": el_matched,
        "elephant1_official_37": el_entry["scores"] if el_entry else None,
        "ours_calibration": cal,
        "elephant1_calibration": el_entry["calibration"] if el_entry else None,
        "counts": scores["counts"],
        "per_benchmark": per_bench,
    }
    comp_path = args.out_dir / "comparison_vs_elephant1.json"
    comp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print("\n================ DECISION INDEX COMPARISON ================", flush=True)
    print(f"Model: {args.engine_name} | Matched benchmarks: {len(matched_ids)}/37 (missing: {sorted(index_ids - matched_ids)})", flush=True)
    print(f"Ours ({len(matched_ids)}/37):     Public Skill = {ours_matched['public_skill']:.2f} | Raw = {ours_matched['raw_index']:.2f} | Breadth = {ours_matched['breadth_skill']:.2f}", flush=True)
    if el_matched:
        print(f"Elephant-1 ({len(matched_ids)}/37): Public Skill = {el_matched['public_skill']:.2f} | Raw = {el_matched['raw_index']:.2f} | Breadth = {el_matched['breadth_skill']:.2f}", flush=True)
        print(f"Delta ({len(matched_ids)}/37):      Skill = {ours_matched['public_skill']-el_matched['public_skill']:+.2f} | Raw = {ours_matched['raw_index']-el_matched['raw_index']:+.2f}", flush=True)
    print(f"Calibration (all scored): n={cal['n']}, acc={cal['acc']}, conf={cal['conf']}, ECE={cal['ece']}, brier={cal['brier']}", flush=True)
    if el_entry:
        ec = el_entry["calibration"]
        print(f"Elephant-1 official cal:  n={ec['n']}, acc={ec['acc']}, conf={ec['conf']}, ECE={ec['ece']}, brier={ec['brier']}", flush=True)
    print("\nPer-Area Skill (Ours vs Elephant-1):", flush=True)
    el_a = {a["id"]: a for a in el_matched["areas"]} if el_matched else {}
    for a in ours_matched["areas"]:
        ea = el_a.get(a["id"], {})
        d = a["skill"] - ea.get("skill", 0)
        print(f"  {a['id']:<12s} ({a['n']:>2d}): Ours {a['skill']:6.2f} (raw {a['raw']:6.2f}) | El-1 {ea.get('skill', 0):6.2f} (raw {ea.get('raw', 0):6.2f}) | delta {d:+.2f}", flush=True)
    print(f"\nSaved full comparison to {comp_path}", flush=True)


if __name__ == "__main__":
    main()
