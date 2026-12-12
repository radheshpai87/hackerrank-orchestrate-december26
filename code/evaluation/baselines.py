"""Ablation baselines scored against the 37 sample gold plans (allocation level only).

naive_cpa   : fund the cheapest cost-per-outcome ad in every eligible scope (scope cap only), using the LATEST report
              regardless of the as_of cutoff, ignoring the secondary limit, pending reports and ad limits.
naive_ctr   : like naive_cpa but ranks by click-through rate (the "most clicks" trap).
no_cutoff   : the full deterministic engine but with the cutoff disabled (as_of moved far into the future).
no_secondary: the full deterministic engine but without the secondary-limit check.
engine      : the full deterministic engine (what the LLM agent starts from).

Usage: uv run --project code python code/evaluation/baselines.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.analysis import CaseAnalysis  # noqa: E402
from agent.data import DATASET, load  # noqa: E402
from agent.optimizer import allocate  # noqa: E402


def naive(ds, cid, key):
    req = ds.requests[cid]
    budget = math.floor(req["budget_usd"] or 0)
    allocs = []
    for s in ds.scopes_by_case.get(cid, []):
        if not s["eligible"] or (s["max_spend_usd"] is not None and s["max_spend_usd"] <= 0):
            continue
        best, bv = None, None
        for d in ds.deliveries_by_scope.get(s["scope_id"], []):
            ad = ds.ads[d["ad_id"]]
            if ad["ad_source"] != "campaign":
                continue
            outs = [r for r in ds.outcomes_by_delivery.get(d["delivery_id"], []) if r["stage"] == "outcome" and r["count"]]
            if not outs:
                continue
            o = max(outs, key=lambda r: r["reported_on"])["count"]
            v = (d["spend_usd"] / o) if key == "cpa" else -(d["clicks"] / max(1, d["impressions"]))
            if bv is None or v < bv:
                best, bv = d["ad_id"], v
        if best:
            cap = s["max_spend_usd"] if s["max_spend_usd"] is not None else budget
            amt = min(cap, budget)
            if amt > 0:
                allocs.append((best, s["scope_id"], float(amt)))
                budget -= amt
    return set(allocs)


def engine(ds, cid, **kw):
    an = CaseAnalysis(ds, cid)
    if kw.get("no_cutoff"):
        an.as_of = "2099-12-31"
        an.deadline = "2099-12-31"
        an.deliveries, an.limits, an.limit_notes, an.candidates = {}, {}, [], []
        an._build()
    if kw.get("no_secondary"):
        for c in an.candidates:
            if c.exclusion in ("fails secondary limit",) or (c.exclusion or "").startswith("secondary"):
                c.exclusion, c.fundable = None, True
    return {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocate(an)["allocations"]}


def main():
    ds = load()
    gold = {r["case_id"]: {(a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(r["allocations_json"])}
            for r in csv.DictReader(open(DATASET / "sample_output.csv", encoding="utf-8"))}
    variants = {
        "naive_ctr": lambda c: naive(ds, c, "ctr"),
        "naive_cpa": lambda c: naive(ds, c, "cpa"),
        "no_cutoff": lambda c: engine(ds, c, no_cutoff=True),
        "no_secondary": lambda c: engine(ds, c, no_secondary=True),
        "engine": lambda c: engine(ds, c),
    }
    res = {}
    for name, fn in variants.items():
        exact = tp = fp = fn_ = 0
        for cid, g in gold.items():
            p = fn(cid)
            exact += p == g
            gp, pp = {(a, s) for a, s, _ in g}, {(a, s) for a, s, _ in p}
            tp += len(gp & pp)
            fp += len(pp - gp)
            fn_ += len(gp - pp)
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn_)
        res[name] = {"allocation_exact": f"{exact}/{len(gold)}", "pair_precision": round(prec, 3), "pair_recall": round(rec, 3)}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
