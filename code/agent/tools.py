"""Evidence-retrieval and calculation tools exposed to the LLM planner.

Each tool returns compact JSON with the source IDs a recommendation can cite.
Records published after the request's ``as_of`` cutoff are marked
``visible_at_cutoff: false``. They stay listed so the agent can explain that a
report is pending, but they can never support today's allocation.
"""
from __future__ import annotations

import ast
import json
import operator as op

from . import creative
from .analysis import CaseAnalysis, is_visible, r2
from .optimizer import allocate, choose_blocks


def _ad_row(an: CaseAnalysis, ad_id: str) -> dict:
    a = an.ds.ads.get(ad_id)
    if not a:
        return {"error": f"unknown ad {ad_id}"}
    return {"ad_id": a["ad_id"], "brand": a["brand"], "ad_source": a["ad_source"], "campaign_id": a["campaign_id"],
            "cta": a["cta"], "ad_copy": a["ad_copy"], "media_path": a["media_path"] or None}


def candidate_table(an: CaseAnalysis, eligible_only: bool = False) -> list[dict]:
    rows = []
    for c in an.candidates:
        if eligible_only and not c.scope_eligible:
            continue
        rows.append({
            "scope_id": c.scope_id, "ad_id": c.ad_id, "ad_source": c.ad_source, "deliveries": c.deliveries,
            "scope_eligible": c.scope_eligible, "scope_cap_usd": c.scope_cap,
            "ad_limit_usd": c.ad_limit_usd, "ad_limit_id": c.ad_limit["limit_id"] if c.ad_limit else None,
            "spend_usd": c.spend, "impressions": c.impressions, "clicks": c.clicks,
            "qualifying_outcomes": c.outcomes, "primary_status": c.primary_status,
            "primary": {c.primary_name: c.primary_value},
            "secondary": f"{c.sec_num}/{c.sec_den}" if c.sec_num is not None else (f"pending (settles {c.sec_settles_on})" if c.sec_status == "pending" else c.sec_status),
            "secondary_pct": c.sec_value, "meets_limit": c.meets_limit,
            "fundable_by_default": c.fundable, "default_exclusion": c.exclusion,
        })
    return rows


def overview(an: CaseAnalysis) -> dict:
    req = an.req
    camp_ads = [_ad_row(an, a["ad_id"]) for a in sorted(an.ds.ads_by_campaign.get(an.campaign_id, []), key=lambda a: a["ad_id"])]
    for a in camp_ads:
        if a.get("ad_copy") and len(a["ad_copy"]) > 220:
            a["ad_copy"] = a["ad_copy"][:220] + "…"
    ab_ids = sorted({t["comparison_id"] for f in an.deliveries.values() for t in an.ds.ab_by_delivery.get(f.delivery_id, [])})
    vids = sorted({f.delivery_id for f in an.deliveries.values() if an.ds.video_by_delivery.get(f.delivery_id)})
    limits = [{k: n[k] for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "status")}
              | {"reason": n["reason"]} for n in an.limit_notes]
    multi = []
    for f in an.deliveries.values():
        reps = [r for r in an.ds.outcomes_by_delivery.get(f.delivery_id, []) if r["stage"] == "outcome"]
        if len(reps) > 1 or any(r.get("measurement_definition") for r in reps):
            multi.append({"delivery_id": f.delivery_id, "chosen_report": f.outcome_report["report_id"] if f.outcome_report else None,
                          "snapshots": [{"report_id": r["report_id"], "count": r["count"], "reported_on": r["reported_on"],
                                         "visible_at_cutoff": is_visible(r["reported_on"], an.as_of),
                                         "definition": r["measurement_definition"]} for r in sorted(reps, key=lambda r: r["reported_on"])]})
    return {
        "request": {k: req[k] for k in ("case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                                         "success_event", "outcome_value_usd", "incentive_cost_usd", "secondary_metric",
                                         "secondary_operator", "secondary_limit_pct")},
        "brief_file": an.ds.brief_files.get(an.campaign_id),
        "brief": an.ds.briefs.get(an.campaign_id, "")[:3000],
        "scopes": [{k: s[k] for k in ("scope_id", "country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band", "eligible", "max_spend_usd")}
                   for s in an.scopes],
        "ads_in_campaign_catalog": camp_ads,
        "candidates_scope_x_ad": candidate_table(an),
        "ad_limits": limits,
        "multi_snapshot_outcomes": multi,
        "ab_tests_touching_case": ab_ids,
        "deliveries_with_video_segments": vids,
    }


# ----------------------------------------------------------------------------- tools

def get_delivery_reports(an: CaseAnalysis, delivery_id: str) -> dict:
    d = an.ds.deliveries.get(delivery_id)
    if not d:
        return {"error": f"unknown delivery {delivery_id}"}
    scope = an.ds.scopes.get(d["scope_id"], {})
    outs = [dict(r, visible_at_cutoff=is_visible(r["reported_on"], an.as_of)) for r in an.ds.outcomes_by_delivery.get(delivery_id, [])]
    secs = []
    for r in an.ds.secondary_by_delivery.get(delivery_id, []):
        rr = dict(r, visible_at_cutoff=is_visible(r["reported_on"], an.as_of))
        if r["numerator"] is not None and r["denominator"]:
            rr["rate_pct"] = r2(100.0 * r["numerator"] / r["denominator"])
        secs.append(rr)
    return {"delivery": d, "delivery_visible_at_cutoff": d["delivery_date"] <= an.as_of,
            "scope": scope, "scope_belongs_to_this_case": scope.get("case_id") == an.case_id,
            "ad": _ad_row(an, d["ad_id"]),
            "derived": {"ctr_pct": r2(100 * d["clicks"] / d["impressions"]) if d["impressions"] else None,
                        "cpc_usd": r2(d["spend_usd"] / d["clicks"]) if d["clicks"] else None,
                        "cpm_usd": r2(1000 * d["spend_usd"] / d["impressions"]) if d["impressions"] else None},
            "outcome_and_funnel_reports": sorted(outs, key=lambda r: r["reported_on"]),
            "secondary_reports": sorted(secs, key=lambda r: r["reported_on"]),
            "ab_test_assignments": an.ds.ab_by_delivery.get(delivery_id, []),
            "has_video_segments": bool(an.ds.video_by_delivery.get(delivery_id))}


def get_ad_creative(an: CaseAnalysis, ad_id: str, inspect_media: bool = True) -> dict:
    row = _ad_row(an, ad_id)
    if "error" in row:
        return row
    if inspect_media:
        row["media_inspection"] = creative.describe(row["media_path"] or "")
    return row


def get_ab_test(an: CaseAnalysis, comparison_id: str) -> dict:
    rows = an.ds.ab_by_comparison.get(comparison_id)
    if not rows:
        return {"error": f"unknown comparison {comparison_id}"}
    arms = []
    for t in sorted(rows, key=lambda t: (t["arm_id"], t["delivery_id"])):
        rep = get_delivery_reports(an, t["delivery_id"])
        f = an.deliveries.get(t["delivery_id"])
        arm = {"arm_id": t["arm_id"], "delivery_id": t["delivery_id"], "visible_at_cutoff": is_visible(t["reported_on"], an.as_of),
               "reported_on": t["reported_on"], "assignment_method": t["assignment_method"],
               "changed_element": t["changed_element"], "held_fixed": t["held_fixed"],
               "ad": rep["ad"], "scope_id": rep["delivery"]["scope_id"], "spend_usd": rep["delivery"]["spend_usd"],
               "impressions": rep["delivery"]["impressions"], "clicks": rep["delivery"]["clicks"]}
        if f is not None:
            arm.update({"outcome_status": f.outcome_status, "qualifying_outcomes": f.outcomes,
                        "outcome_report": f.outcome_report["report_id"] if f.outcome_report else None,
                        "cost_per_outcome": r2(f.spend_usd / f.outcomes) if f.outcomes else None,
                        "secondary": f"{f.sec_num}/{f.sec_den}" if f.sec_num is not None else f.secondary_status,
                        "secondary_pct": r2(100 * f.sec_num / f.sec_den) if f.sec_num is not None and f.sec_den else None,
                        "secondary_report": f.secondary_report["report_id"] if f.secondary_report else None})
        else:
            arm["reports"] = {"outcomes": rep["outcome_and_funnel_reports"], "secondary": rep["secondary_reports"]}
        arms.append(arm)
    return {"comparison_id": comparison_id, "arms": arms}


def get_video_segments(an: CaseAnalysis, delivery_id: str) -> dict:
    segs = sorted(an.ds.video_by_delivery.get(delivery_id, []), key=lambda s: s["segment_start_ms"])
    out = []
    for s in segs:
        out.append(dict(s, visible_at_cutoff=is_visible(s["reported_on"], an.as_of),
                        window=f"{s['segment_start_ms'] / 1000:.2f}s–{s['segment_end_ms'] / 1000:.2f}s",
                        retention_pct=r2(100 * s["playbacks_at_end"] / s["playbacks_at_start"]) if s["playbacks_at_start"] else None,
                        cta_clicks_per_100_playbacks_at_start=r2(100 * s["cta_clicks"] / s["playbacks_at_start"]) if s["playbacks_at_start"] and s["cta_clicks"] is not None else None))
    d = an.ds.deliveries.get(delivery_id, {})
    return {"delivery_id": delivery_id, "ad_id": d.get("ad_id"), "segments": out}


def get_peer_context(an: CaseAnalysis) -> dict:
    """Peer (competitor) ads of this campaign and their peer-scope deliveries, for benchmarking only."""
    peers = [a for a in an.ds.ads_by_campaign.get(an.campaign_id, []) if a["ad_source"] == "peer"]
    res = []
    for a in peers:
        dels = []
        for d in an.ds.deliveries_by_ad.get(a["ad_id"], []):
            s = an.ds.scopes.get(d["scope_id"], {})
            dels.append({"delivery_id": d["delivery_id"], "scope_id": d["scope_id"], "country": s.get("country"), "region": s.get("region"),
                         "audience": s.get("audience"), "language": s.get("language"), "delivery_date": d["delivery_date"],
                         "spend_usd": d["spend_usd"], "impressions": d["impressions"], "clicks": d["clicks"]})
        res.append({"ad": _ad_row(an, a["ad_id"]), "deliveries": dels})
    return {"peer_ads": res}


_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv,
        ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod}
_FUN = {"min": min, "max": max, "round": round, "abs": abs, "floor": __import__("math").floor, "ceil": __import__("math").ceil}


def calculate(expression: str) -> dict:
    """Safe arithmetic, so the model never does mental math."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUN:
            return _FUN[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("unsupported expression")
    try:
        v = ev(ast.parse(expression, mode="eval"))
        return {"expression": expression, "value": round(v, 6) if isinstance(v, float) else v}
    except Exception as e:  # noqa: BLE001
        return {"expression": expression, "error": str(e)}


def simulate_plan(an_factory, plan: dict) -> dict:
    """Run the optimizer under a proposed constraint set (used by the planner to sanity-check)."""
    an = an_factory(plan)
    if plan.get("allocation_mode") == "blocks" and plan.get("blocks"):
        res = choose_blocks(an, _blocks(plan), int(plan.get("max_blocks") or 1))
    elif plan.get("allocation_mode") == "hold":
        res = {"allocations": [], "unallocated_budget_usd": an.req["budget_usd"], "steps": ["hold"]}
    else:
        res = allocate(an, shared_caps=plan.get("shared_caps"))
    return {"allocations": res["allocations"], "unallocated_budget_usd": res["unallocated_budget_usd"], "steps": res["steps"],
            "fundable_candidates": [(c.ad_id, c.scope_id) for c in an.candidates if c.fundable]}


def _blocks(plan: dict) -> list[dict]:
    out = []
    for b in plan.get("blocks") or []:
        out.append({"label": b.get("label"), "projected_outcomes": b.get("projected_outcomes"), "conflicts_with": b.get("conflicts_with") or [],
                    "projected_secondary_numerator": b.get("projected_secondary_numerator"),
                    "projected_secondary_denominator": b.get("projected_secondary_denominator"),
                    "allocations": [{"ad_id": p["ad_id"], "scope_id": p["scope_id"], "usd": p["usd"],
                                     **({"projected_outcomes": p["projected_outcomes"]} if p.get("projected_outcomes") is not None else {})}
                                    for p in b.get("parts", [])]})
    return out


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)
