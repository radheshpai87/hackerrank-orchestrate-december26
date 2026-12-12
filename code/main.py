"""Campaign budget agent: entry point.

Usage (from the repository root):
    uv run --project code python code/main.py                 # all 500 scored requests -> ./output.csv
    uv run --project code python code/main.py --samples       # 37 sample requests -> code/evaluation/sample_predictions.csv
    uv run --project code python code/main.py --cases case_01 case_36
    uv run --project code python code/main.py --no-llm        # deterministic engine only (clearly marked fallback)
    uv run --project code python code/main.py --warm-creatives  # pre-inspect all media with the vision model

Writes one agent trace per case to code/traces/<split>/<case_id>.json and a run summary
(usage, timing, fallbacks) to code/traces/<split>/_run_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import creative, llm  # noqa: E402
from agent.data import REPO_ROOT, load  # noqa: E402
from agent.pipeline import COLUMNS, run_case, serialize_row  # noqa: E402

CODE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="store_true", help="run the 37 sample requests instead of the scored set")
    ap.add_argument("--cases", nargs="*", help="run only these case ids")
    ap.add_argument("--out", help="output CSV path")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-llm", action="store_true", help="deterministic engine only")
    ap.add_argument("--mode", choices=["batch", "agentic"], default="batch",
                    help="batch: one LLM call reasons over several evidence dossiers (fits free-tier quotas, default); "
                         "agentic: per-case tool-calling planner + composer + critic (~8 calls per case)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--warm-creatives", action="store_true", help="inspect all media files with the vision model and exit")
    args = ap.parse_args(argv)

    ds = load()
    if args.warm_creatives:
        files = sorted(str(p.relative_to(creative.DATASET)) for p in (creative.DATASET / "media").rglob("*") if p.is_file())
        print(json.dumps(creative.describe_batch(files)))
        return 0
    if args.cases:
        ids = args.cases
        split = "adhoc"
    elif args.samples:
        ids = sorted(ds.sample_ids, key=lambda c: int(c.split("_")[1]))
        split = "samples"
    else:
        ids = list(ds.scored_ids)
        split = "scored"
    out_path = Path(args.out) if args.out else (REPO_ROOT / "output.csv" if split == "scored" else CODE / "evaluation" / f"{split}_predictions.csv")
    trace_dir = CODE / "traces" / split
    trace_dir.mkdir(parents=True, exist_ok=True)
    use_llm = not args.no_llm
    if use_llm and not llm.available():
        print("WARNING: GEMINI_API_KEY not set; running the deterministic engine only (fallback is recorded per case).", file=sys.stderr)

    t0 = time.time()
    rows, records = {}, {}
    if args.mode == "batch" and use_llm and llm.available():
        from agent import batch_agent
        batches = batch_agent.make_batches(ds, ids, args.batch_size)
        print(f"batch mode: {len(batches)} LLM calls for {len(ids)} cases", file=sys.stderr)

        def do_batch(b):
            try:
                outs, meta = batch_agent.call_batch(ds, b)
            except Exception as e:  # noqa: BLE001
                outs, meta = {}, {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            # focused creative-compliance check when a requirement restricts which creative may run
            comp = [c for c in b if c in outs and batch_agent.needs_compliance(ds, c)]
            if comp:
                for c, inf in batch_agent.check_compliance(ds, outs, comp).items():
                    outs[c]["_compliance"] = inf
            # focused re-plan when the request states fixed/indivisible options but the plan cannot execute them
            why = {c: r for c in b if c in outs for r in [batch_agent.needs_block_replan(ds, c, outs[c])] if r}
            if why:
                try:
                    for c, inf in batch_agent.replan_blocks(ds, outs, sorted(why), why).items():
                        outs[c]["_block_replan"] = inf
                except Exception as e:  # noqa: BLE001
                    meta = dict(meta, block_replan_error=f"{type(e).__name__}: {str(e)[:200]}")
            # independent critic: only for cases whose grounded constraints would change the allocation
            changed = [c for c in b if c in outs and batch_agent.changes_allocation(ds, c, outs[c])]
            if changed:
                try:
                    meta = dict(meta, critic=batch_agent.critique_constraints(ds, outs, changed))
                except Exception as e:  # noqa: BLE001
                    meta = dict(meta, critic_error=f"{type(e).__name__}: {str(e)[:200]}")
            res = []
            share = {}
            if "usage" in meta:
                share = {k: round(v / len(b), 1) for k, v in meta["usage"].items() if k != "latency_s"}
            for cid in b:
                row, rec = batch_agent.run_case_from_llm(ds, cid, outs.get(cid), dict(meta, batch=b, apportioned_usage=share))
                rec["llm_calls"] = round(1 / len(b), 3) if "usage" in meta else 0
                rec["tokens_in"] = share.get("input_tokens", 0)
                rec["tokens_out"] = share.get("output_tokens", 0)
                if "error" in meta:
                    rec["errors"].append("batch call failed: " + meta["error"])
                res.append((cid, row, rec))
            return res

        with ThreadPoolExecutor(max(1, min(args.workers, 3))) as ex:
            for i, fut in enumerate(as_completed([ex.submit(do_batch, b) for b in batches]), 1):
                for cid, row, rec in fut.result():
                    rows[cid], records[cid] = row, rec
                    (trace_dir / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))
                print(f"[batch {i}/{len(batches)}] {time.time() - t0:.0f}s fallbacks={sum(r['fallback'] for r in records.values())}", file=sys.stderr)
        need = [{"case_id": c, "plan": r["plan"], "optimizer": r["optimizer"]} for c, r in sorted(records.items(), key=lambda kv: int(kv[0].split("_")[1])) if r.get("needs_repair")]
        if need:
            print(f"narrative repair for {len(need)} cases", file=sys.stderr)
            fixed = batch_agent.repair_narratives(ds, need)
            for c, rat in fixed.items():
                if c in rows and rat:
                    rows[c]["rationale"] = rat
                    records[c]["errors"].append("rationale rewritten by the repair pass to match the executed allocation")
                    records[c]["repaired_rationale"] = rat
                    (trace_dir / f"{c}.json").write_text(json.dumps(records[c], ensure_ascii=False, indent=1, default=str))
        # completeness critic: every ask of the request must be answered; one bounded completion pass for the gaps
        todo = [{"case_id": c, "plan": r["plan"], "optimizer": r["optimizer"], "row": rows[c], "issues": r["completeness_issues"]}
                for c, r in sorted(records.items(), key=lambda kv: int(kv[0].split("_")[1])) if r.get("completeness_issues")]
        if todo:
            print(f"completion pass for {len(todo)} cases", file=sys.stderr)
            comps = batch_agent.complete_rows(ds, todo)
            for it in todo:
                c = it["case_id"]
                rec = records[c]
                if c in comps:
                    notes = batch_agent.merge_completion(ds, c, rec["plan"], rows[c], it["issues"], comps[c])
                    rec["trace"].append({"stage": "completion", "model": comps[c].get("_model"), "issues": it["issues"],
                                         "output": {k: v for k, v in comps[c].items() if k != "_model"}, "notes": notes})
                    rec["errors"] += notes
                else:
                    rec["errors"].append("completion pass returned nothing for this case")
                an_c = batch_agent.analysis_for(ds, c, rec["plan"])
                rec["completeness_after"] = batch_agent.completeness_issues(an_c, {"request_asks": rec.get("request_asks")}, rows[c])
                (trace_dir / f"{c}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))
        ids_left = []
    else:
        ids_left = ids
    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        futs = {ex.submit(run_case, ds, cid, use_llm): cid for cid in ids_left}
        for i, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            row, rec = fut.result()
            rows[cid], records[cid] = row, rec
            (trace_dir / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str))
            if i % 25 == 0 or i == len(ids_left):
                print(f"[{i}/{len(ids)}] {time.time() - t0:.0f}s fallbacks={sum(r['fallback'] for r in records.values())}", file=sys.stderr)

    order = sorted(ids, key=lambda c: int(c.split("_")[1]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for cid in order:
            w.writerow(serialize_row(rows[cid]))

    usage = llm.USAGE.snapshot()
    summary = {"split": split, "cases": len(ids), "seconds": round(time.time() - t0, 1), "use_llm": use_llm, "mode": args.mode,
               "batch_size": args.batch_size if args.mode == "batch" else None,
               "model": llm.DEFAULT_MODEL, "vision_model": llm.VISION_MODEL,
               "fallback_cases": sorted(c for c, r in records.items() if r["fallback"]),
               "changed_vs_baseline": sorted(c for c, r in records.items() if r.get("changed_vs_baseline")),
               "errors": {c: r["errors"] for c, r in records.items() if r["errors"]},
               "usage_by_model": usage,
               "per_case": {c: {"llm_calls": r.get("llm_calls", 0), "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"], "seconds": r["seconds"]} for c, r in records.items()}}
    (trace_dir / "_run_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out_path} ({len(order)} rows) in {summary['seconds']}s; fallbacks={len(summary['fallback_cases'])}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
