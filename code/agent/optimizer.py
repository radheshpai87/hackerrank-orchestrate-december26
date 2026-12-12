"""Budget optimizer.

Two allocation modes are supported. The LLM planner picks the mode and its
parameters from the request text; the arithmetic always happens here.

``greedy`` (default): a linear program that maximizes the client's objective
(outcomes per dollar, or net value per dollar). Constraints:

* total allocation <= budget;
* the allocations in a scope stay within that scope's signed cap;
* an (ad, scope) pair stays within its ad-specific limit;
* each shared cap that covers several ads or scopes holds;
* only candidates whose primary result is confirmed, and whose secondary
  metric is confirmed and meets the client's limit, can receive money.

With a single budget row and nested caps, the LP optimum comes from a greedy
fill in decreasing efficiency (the fractional-knapsack argument). It is exact,
deterministic and easy to audit. Amounts are whole dollars.

``blocks``: fixed, indivisible booking options quoted in the request or in the
signed account notes, such as "book at most one complete block, no partial
blocks". Every feasible subset (or a single block, when max_blocks == 1) is
enumerated and the one with the best projected objective is chosen. Each
subset must stay within the budget, the scope caps and the secondary limit.

Historical average efficiency is the planning estimate. The optimizer never
spends beyond the signed caps, which is where the historical average stops
being a reliable marginal estimate.
"""
from __future__ import annotations

import itertools
import math

from .analysis import CaseAnalysis, meets


def _whole(x: float) -> float:
    return math.floor(x + 1e-9)


def allocate(an: CaseAnalysis, budget: float | None = None, shared_caps: list[dict] | None = None,
             forced_order: list[tuple[str, str]] | None = None) -> dict:
    budget = float(an.req["budget_usd"] if budget is None else budget or 0)
    remaining = _whole(budget)
    shared_caps = [dict(sc) for sc in (shared_caps or []) if sc.get("cap_usd") is not None]
    for sc in shared_caps:
        sc["used"] = 0.0
    fundable = [c for c in an.candidates if c.fundable]
    ranked = sorted(fundable, key=lambda c: (-an.score(c), c.scope_id, c.ad_id))
    if forced_order:
        pos = {k: i for i, k in enumerate(forced_order)}
        ranked.sort(key=lambda c: pos.get((c.scope_id, c.ad_id), 10_000))
    scope_used: dict[str, float] = {}
    allocations: list[dict] = []
    steps: list[str] = []
    for c in ranked:
        if remaining <= 0:
            steps.append(f"{c.ad_id}@{c.scope_id}: not funded, budget exhausted")
            continue
        limits = {"budget": remaining}
        cap = an.scope_room(c.scope_id)
        if cap is not None:
            limits["scope cap"] = cap - scope_used.get(c.scope_id, 0)
        if c.ad_limit_usd is not None:
            limits["ad limit"] = c.ad_limit_usd
        for sc in shared_caps:
            ads = sc.get("ad_ids") or []
            scopes = sc.get("scope_ids") or []
            if (not ads or c.ad_id in ads) and (not scopes or c.scope_id in scopes):
                limits[f"shared cap {sc.get('label') or ','.join(ads)}"] = sc["cap_usd"] - sc["used"]
        binding = min(limits, key=lambda k: limits[k])
        amt = _whole(limits[binding])
        if amt <= 0:
            steps.append(f"{c.ad_id}@{c.scope_id}: not funded, no room ({binding})")
            continue
        allocations.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": amt})
        scope_used[c.scope_id] = scope_used.get(c.scope_id, 0) + amt
        for sc in shared_caps:
            ads = sc.get("ad_ids") or []
            scopes = sc.get("scope_ids") or []
            if (not ads or c.ad_id in ads) and (not scopes or c.scope_id in scopes):
                sc["used"] += amt
        remaining -= amt
        steps.append(f"{c.ad_id}@{c.scope_id}: ${amt} (binding constraint: {binding})")
    return _result(budget, allocations, steps, [(c.scope_id, c.ad_id) for c in ranked], mode="greedy")


def _result(budget, allocations, steps, ranked, mode, extra=None) -> dict:
    total = sum(a["allocation_usd"] for a in allocations)
    unalloc = round(budget - total, 2)
    if float(unalloc).is_integer():
        unalloc = int(unalloc)
    out = {"mode": mode, "allocations": allocations, "unallocated_budget_usd": unalloc, "steps": steps, "ranked": ranked}
    if extra:
        out.update(extra)
    return out


def evaluate_block(an: CaseAnalysis, block: dict) -> dict:
    """Project outcomes, cost and the secondary check for one booking option."""
    cand = {(c.scope_id, c.ad_id): c for c in an.candidates}
    outcomes = 0
    proj_given = block.get("projected_outcomes")
    sec_num = block.get("projected_secondary_numerator")
    sec_den = block.get("projected_secondary_denominator")
    hist_num = hist_den = 0
    problems: list[str] = []
    value = 0.0
    for part in block.get("allocations", []):
        c = cand.get((part["scope_id"], part["ad_id"]))
        if c is None:
            problems.append(f"no evidence for {part['ad_id']}@{part['scope_id']}")
            continue
        if not c.scope_eligible or (c.scope_cap is not None and c.scope_cap <= 0 and not block.get("ignore_scope_cap")):
            problems.append(f"{part['scope_id']} not bookable")
        if c.ad_source != "campaign":
            problems.append(f"{part['ad_id']} is a peer ad")
        if c.primary_status != "confirmed" or not c.outcomes:
            problems.append(f"{part['ad_id']}@{part['scope_id']} primary {c.primary_status}")
        else:
            proj = part.get("projected_outcomes")
            if proj is None:
                proj = math.floor(part["usd"] / c.spend * c.outcomes + 1e-9)
            part["projected_outcomes"] = proj
            outcomes += proj
            if c.unit_value is not None:
                value += proj * c.unit_value - part["usd"]
            elif an.req["objective"] == "net_value":
                problems.append(f"{part['ad_id']}: no contribution value per outcome available")
        if c.ad_limit_usd is not None and part["usd"] > c.ad_limit_usd + 1e-9:
            problems.append(f"{part['ad_id']}@{part['scope_id']} ${part['usd']} exceeds its ad limit ${c.ad_limit_usd}")
        if c.sec_status == "confirmed":
            hist_num += c.sec_num
            hist_den += c.sec_den
        elif sec_num is None:
            problems.append(f"{part['ad_id']}@{part['scope_id']} secondary {c.sec_status}")
    if proj_given is not None:
        outcomes = proj_given
    cost = sum(p["usd"] for p in block.get("allocations", []))
    if sec_num is not None and sec_den:
        rate = 100.0 * sec_num / sec_den
    else:
        rate = 100.0 * hist_num / hist_den if hist_den else None
    ok = meets(rate, an.req["secondary_operator"], an.req["secondary_limit_pct"])
    return {"label": block.get("label"), "cost": cost, "projected_outcomes": outcomes, "conflicts_with": block.get("conflicts_with") or [],
            "projected_secondary_numerator": sec_num, "projected_secondary_denominator": sec_den,
            "projected_net_value": round(value, 2), "secondary_rate": None if rate is None else round(rate, 2),
            "meets_limit": ok, "problems": problems, "allocations": block.get("allocations", [])}


def choose_blocks(an: CaseAnalysis, blocks: list[dict], max_blocks: int = 1, budget: float | None = None) -> dict:
    budget = float(an.req["budget_usd"] if budget is None else budget or 0)
    evals = [evaluate_block(an, b) for b in blocks]
    obj = an.req["objective"]
    best, best_key = None, None
    steps = []
    for e in evals:
        steps.append(f"block {e['label']}: cost ${e['cost']}, projected {e['projected_outcomes']} outcomes, "
                     f"secondary {e['secondary_rate']}% meets={e['meets_limit']}, problems={e['problems']}")
    n = len(evals)
    for k in range(1, max(1, min(max_blocks, n)) + 1):
        for combo in itertools.combinations(range(n), k):
            es = [evals[i] for i in combo]
            labels = {e["label"] for e in es}
            if any(set(e["conflicts_with"]) & (labels - {e["label"]}) for e in es):
                continue
            if any(e["problems"] for e in es):
                continue
            if len(es) > 1 and all(e["projected_secondary_denominator"] for e in es):
                num = sum(e["projected_secondary_numerator"] or 0 for e in es)
                den = sum(e["projected_secondary_denominator"] for e in es)
                if meets(100.0 * num / den, an.req["secondary_operator"], an.req["secondary_limit_pct"]) is not True:
                    continue
            elif any(e["meets_limit"] is not True for e in es):
                continue
            cost = sum(e["cost"] for e in es)
            if cost > budget + 1e-9:
                continue
            per_scope: dict[str, float] = {}
            for e in es:
                for p in e["allocations"]:
                    per_scope[p["scope_id"]] = per_scope.get(p["scope_id"], 0) + p["usd"]
            if any(an.scope_room(s) is not None and v > an.scope_room(s) + 1e-9 for s, v in per_scope.items()):
                continue
            outs = sum(e["projected_outcomes"] for e in es)
            if obj == "net_value" and sum(e["projected_net_value"] for e in es) <= 0:
                continue  # a booking that does not return positive net value is never worth buying
            if obj == "net_value":
                key = (sum(e["projected_net_value"] for e in es), -cost)
            elif obj == "cost_per_outcome":
                key = (-(cost / outs) if outs else -1e9, outs)
            else:
                key = (outs, -cost)
            if best_key is None or key > best_key:
                best, best_key = es, key
    allocations = []
    if best:
        merged: dict[tuple[str, str], float] = {}
        for e in best:
            for p in e["allocations"]:
                merged[(p["ad_id"], p["scope_id"])] = merged.get((p["ad_id"], p["scope_id"]), 0) + p["usd"]
        allocations = [{"ad_variant_id": a, "scope": {"scope_id": s}, "allocation_usd": int(v) if float(v).is_integer() else v}
                       for (a, s), v in merged.items()]
        steps.append("chosen: " + ", ".join(str(e["label"]) for e in best))
    else:
        steps.append("no feasible block: hold the budget")
    return _result(budget, allocations, steps, [], mode="blocks", extra={"block_evaluations": evals})


def validate_allocation(an: CaseAnalysis, allocations: list[dict], unallocated: float, mode: str = "greedy") -> list[str]:
    """Independent constraint check used by the critic and the evaluator."""
    errs: list[str] = []
    budget = float(an.req["budget_usd"] or 0)
    total = sum(a["allocation_usd"] for a in allocations)
    if total - budget > 1e-6:
        errs.append(f"allocations ${total} exceed budget ${budget}")
    if abs((budget - total) - float(unallocated)) > 0.01:
        errs.append(f"unallocated {unallocated} != budget - allocations {budget - total}")
    cand = {(c.scope_id, c.ad_id): c for c in an.candidates}
    per_scope: dict[str, float] = {}
    for a in allocations:
        sid, ad = a["scope"]["scope_id"], a["ad_variant_id"]
        if a["allocation_usd"] <= 0:
            errs.append(f"non-positive allocation for {ad}@{sid}")
        if sid not in an.scope_ids:
            errs.append(f"{sid} is not a scope of {an.case_id}")
            continue
        c = cand.get((sid, ad))
        if c is None:
            errs.append(f"{ad} has no visible delivery evidence in {sid}")
            continue
        if mode == "greedy" and not c.fundable:
            errs.append(f"{ad}@{sid} not fundable: {c.exclusion}")
        if mode == "blocks" and (not c.scope_eligible or c.ad_source != "campaign"):
            errs.append(f"{ad}@{sid} not bookable")
        if mode == "greedy" and c.ad_limit_usd is not None and a["allocation_usd"] > c.ad_limit_usd + 1e-6:
            errs.append(f"{ad}@{sid} exceeds ad limit {c.ad_limit_usd}")
        per_scope[sid] = per_scope.get(sid, 0) + a["allocation_usd"]
    for sid, used in per_scope.items():
        cap = an.scope_room(sid)
        if cap is not None and used > cap + 1e-6:
            errs.append(f"{sid} allocation {used} exceeds scope cap {cap}")
    return errs
