"""End-to-end agent for one request: plan -> optimize -> compose -> critique (bounded retry) -> validated row."""
from __future__ import annotations

import re

import json
import time
import traceback
from functools import lru_cache

from . import creative, llm, prompts, tools
from .analysis import CaseAnalysis, is_visible, r2
from .optimizer import allocate, choose_blocks, validate_allocation
from .planner import Plan, analysis_for, run_planner

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


# ----------------------------------------------------------------------------- deterministic parts

def decision_metrics(an: CaseAnalysis) -> list[dict]:
    """Primary and secondary metrics for every (ad, scope) pair in the case's eligible scopes."""
    out = []
    for c in sorted(an.candidates, key=lambda c: (c.scope_id, c.ad_id)):
        if not c.scope_eligible or c.ad_source != "campaign":
            continue
        out.append({
            "ad_variant_id": c.ad_id,
            "scope": {"scope_id": c.scope_id},
            "spend_usd": c.spend,
            "qualifying_outcomes": c.outcomes,
            "primary": {"name": c.primary_name, "value": c.primary_value, "unit": c.primary_unit, "status": c.primary_status},
            "secondary": {"name": c.sec_name, "value": c.sec_value, "unit": "percent", "status": c.sec_status,
                          "operator": c.sec_operator, "limit": c.sec_limit, "meets_limit": c.meets_limit},
        })
    return out


def _fmt_money(x) -> str:
    return f"${x:,.2f}".replace(".00", "")


def default_refs(an: CaseAnalysis, allocations: list[dict]) -> list[dict]:
    req = an.req
    # The request row is the source for the goal, budget and cutoff; the shared campaign brief is read through it
    # (the brief is a file, not a record id, so it is named in the detail rather than cited as its own source).
    brief = an.ds.brief_files.get(an.campaign_id)
    refs = [{"source_id": an.case_id, "detail": f"${req['budget_usd']} budget; {req['objective']} on {req['success_event']}; "
             f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%; evidence cutoff {an.as_of}"
             + (f"; campaign brief {brief}." if brief else ".")}]
    funded = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in allocations}
    for s in an.scopes:
        if not s["eligible"]:
            continue
        refs.append({"source_id": s["scope_id"], "detail": f"Eligible {s['region'] or s['country']} {s['platform']} {s['channel']} "
                     f"{s['device'] or ''} {s['os'] or ''} scope; spend cap {('$' + format(s['max_spend_usd'], 'g')) if s['max_spend_usd'] is not None else 'not set'}."})
    for c in sorted(an.candidates, key=lambda c: (c.scope_id, c.ad_id)):
        if not c.scope_eligible or c.ad_source != "campaign":
            continue
        for d in c.deliveries:
            f = an.deliveries[d]
            if f.outcome_report:
                o = f.outcome_report
                cnt = o["count"]
                refs.append({"source_id": o["report_id"], "detail": f"{c.ad_id} in {c.scope_id} ({d}): "
                             + (f"{cnt} {o['event']} on ${f.spend_usd:g} spend" if cnt is not None else f"{o['event']} pending until {o['settles_on']}")})
            if f.secondary_report:
                sr = f.secondary_report
                refs.append({"source_id": sr["report_id"], "detail": f"{c.ad_id} in {c.scope_id}: "
                             + (f"{sr['metric']} {sr['numerator']} of {sr['denominator']} over {sr['window_days']} days"
                                if sr["numerator"] is not None else f"{sr['metric']} pending, expected {sr['settles_on']}")})
            elif f.secondary_status == "pending" and f.sec_settles_on:
                refs.append({"source_id": d, "detail": f"{c.ad_id} in {c.scope_id}: secondary report not published by cutoff (due {f.sec_settles_on})."})
        if c.ad_limit and c.scope_eligible:
            refs.append({"source_id": c.ad_limit["limit_id"], "detail": f"{c.ad_id} in {c.scope_id} limited to "
                         + (f"${c.ad_limit['max_spend_usd']:g}" if c.ad_limit["max_spend_usd"] is not None else f"{c.ad_limit['remaining_capacity']} units")
                         + f" (effective {c.ad_limit['effective_on']})."})
        if (c.scope_id, c.ad_id) in funded:
            for d in c.deliveries:
                f = an.deliveries[d]
                refs.append({"source_id": d, "detail": f"{c.ad_id} ran in {c.scope_id} on {f.delivery_date}: ${f.spend_usd:g} spend, "
                             f"{f.impressions:,} impressions, {f.clicks:,} clicks."})
    return refs


@lru_cache(maxsize=1)
def id_universe() -> set:
    from .data import load
    ds = load()
    ids = set(ds.requests) | set(ds.ads) | set(ds.scopes) | set(ds.deliveries) | set(ds.ab_by_comparison) | set(ds.briefs)
    for v in ds.outcomes_by_delivery.values():
        ids |= {r["report_id"] for r in v}
    for v in ds.secondary_by_delivery.values():
        ids |= {r["report_id"] for r in v}
    for v in ds.limits_by_scope.values():
        ids |= {r["limit_id"] for r in v}
    for v in ds.video_by_delivery.values():
        ids |= {r["segment_report_id"] for r in v}
    return ids


def _published_on(ds, sid: str) -> str | None:
    for table in (ds.outcomes_by_delivery, ds.secondary_by_delivery):
        for v in table.values():
            for r in v:
                if r["report_id"] == sid:
                    return r["reported_on"]
    return None


@lru_cache(maxsize=1)
def _pub_index():
    from .data import load
    ds = load()
    idx = {}
    for v in ds.outcomes_by_delivery.values():
        for r in v:
            idx[r["report_id"]] = r["reported_on"]
    for v in ds.secondary_by_delivery.values():
        for r in v:
            idx[r["report_id"]] = r["reported_on"]
    for v in ds.limits_by_scope.values():
        for r in v:
            idx[r["limit_id"]] = r["reported_on"]
    for v in ds.video_by_delivery.values():
        for r in v:
            idx[r["segment_report_id"]] = r["reported_on"]
    for cid, rows in ds.ab_by_comparison.items():
        idx[cid] = min(r["reported_on"] for r in rows)
    return idx


def clean_refs(an: CaseAnalysis, refs: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop unknown IDs and records published after the cutoff; dedupe. Returns (refs, dropped notes)."""
    ids, pub = id_universe(), _pub_index()
    seen, out, dropped = set(), [], []
    for r in refs:
        sid = str(r.get("source_id", "")).strip()
        if not sid or sid in seen:
            continue
        if sid not in ids:
            dropped.append(f"unknown id {sid}")
            continue
        if sid.startswith("campaign_"):
            dropped.append(f"{sid}: the brief is cited through the request row, not as a record")
            continue
        p = pub.get(sid)
        if p and not is_visible(p, an.as_of) and "pending" not in str(r.get("detail", "")).lower():
            dropped.append(f"{sid} published {p} after cutoff")
            continue
        seen.add(sid)
        out.append({"source_id": sid, "detail": str(r.get("detail", ""))[:400]})
    return out, dropped


# ----------------------------------------------------------------------------- composer / critic

COMPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
            "ad_variant_id": {"type": "string", "nullable": True}, "element": {"type": "string"},
            "proposed_change": {"type": "string"}, "reference": {"type": "string", "nullable": True},
            "reason": {"type": "string"}, "source_id": {"type": "string", "nullable": True}},
            "required": ["ad_variant_id", "element", "proposed_change", "reason"]}},
        "comparisons": {"type": "array", "items": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["analyzed", "proposed"]},
            "comparison_id": {"type": "string", "nullable": True},
            "arms": {"type": "array", "items": {"type": "string"}},
            "varied": {"type": "array", "items": {"type": "string"}},
            "held_fixed": {"type": "array", "items": {"type": "string"}},
            "finding": {"type": "string", "nullable": True},
            "decision_rule": {"type": "string", "nullable": True},
            "estimated_cost_usd": {"type": "number", "nullable": True},
            "available_for_test_usd": {"type": "number", "nullable": True},
            "fits_budget": {"type": "boolean", "nullable": True},
            "fits_deadline": {"type": "boolean", "nullable": True},
            "timing_note": {"type": "string", "nullable": True}},
            "required": ["status", "comparison_id", "arms", "varied", "held_fixed"]}},
        "extra_evidence_refs": {"type": "array", "items": {"type": "object", "properties": {
            "source_id": {"type": "string"}, "detail": {"type": "string"}}, "required": ["source_id", "detail"]}},
    },
    "required": ["rationale", "creative_recommendations", "comparisons", "extra_evidence_refs"],
}

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "revise_plan", "revise_text"]},
        "issues": {"type": "array", "items": {"type": "string"}},
        "fix_instructions": {"type": "string"},
    },
    "required": ["verdict", "issues", "fix_instructions"],
}


def _composer_context(an: CaseAnalysis, plan: Plan | None, result: dict, retrieved: list) -> dict:
    ctx = {
        "request": {k: an.req[k] for k in ("case_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                                            "success_event", "outcome_value_usd", "incentive_cost_usd", "secondary_metric",
                                            "secondary_operator", "secondary_limit_pct")},
        "final_allocation": result["allocations"], "unallocated_budget_usd": result["unallocated_budget_usd"],
        "optimizer_steps": result["steps"], "block_evaluations": result.get("block_evaluations"),
        "plan": plan.model_dump() if plan else None,
        "candidates_scope_x_ad": tools.candidate_table(an),
        "ad_limits": [n for n in an.limit_notes],
        "ads": [tools._ad_row(an, a["ad_id"]) for a in an.ds.ads_by_campaign.get(an.campaign_id, [])],
    }
    abs_ = sorted({t["comparison_id"] for f in an.deliveries.values() for t in an.ds.ab_by_delivery.get(f.delivery_id, [])})
    ctx["ab_tests"] = [tools.get_ab_test(an, cid) for cid in abs_]
    vids = sorted({f.delivery_id for f in an.deliveries.values() if an.ds.video_by_delivery.get(f.delivery_id)})
    ctx["video_segments"] = [tools.get_video_segments(an, d) for d in vids][:12]
    cre = {}
    for a in result["allocations"]:
        ad = an.ds.ads.get(a["ad_variant_id"], {})
        if ad.get("media_path"):
            cre[a["ad_variant_id"]] = creative.describe(ad["media_path"])
    ctx["inspected_creatives_of_funded_ads"] = cre
    ctx["planner_tool_results"] = [{"tool": r["tool"], "args": r["args"], "result": r["result"]} for r in retrieved][:16]
    return ctx


def compose(an: CaseAnalysis, plan: Plan | None, result: dict, retrieved: list, trace: list, feedback: str | None = None) -> dict:
    from google.genai import types
    ctx = _composer_context(an, plan, result, retrieved)
    text = "Write the plan text for this request. Context JSON:\n" + tools.dumps(ctx)
    if feedback:
        text += "\n\nReviewer feedback to address:\n" + feedback
    parsed, meta = llm.generate_json([types.Content(role="user", parts=[types.Part(text=text)])], schema=COMPOSE_SCHEMA,
                                     system=prompts.COMPOSER_SYSTEM, cache_tag=f"compose:{an.case_id}:{bool(feedback)}")
    trace.append({"stage": "composer", "usage": meta["usage"], "cached": meta.get("cached"), "output": parsed})
    return parsed


def critique(an: CaseAnalysis, plan: Plan | None, result: dict, composed: dict, det_issues: list[str], trace: list) -> dict:
    from google.genai import types
    ctx = {"request": an.req["question"], "budget": an.req["budget_usd"], "objective": an.req["objective"],
           "secondary": f"{an.req['secondary_metric']} {an.req['secondary_operator']} {an.req['secondary_limit_pct']}",
           "candidates": tools.candidate_table(an, eligible_only=True),
           "ad_limits_in_force": [n for n in an.limit_notes if n["status"] in ("in_force",)],
           "plan": plan.model_dump() if plan else None,
           "allocation": result["allocations"], "unallocated": result["unallocated_budget_usd"], "steps": result["steps"],
           "composed": composed, "deterministic_validator_issues": det_issues}
    parsed, meta = llm.generate_json([types.Content(role="user", parts=[types.Part(text="Review this plan:\n" + tools.dumps(ctx))])],
                                     schema=CRITIC_SCHEMA, system=prompts.CRITIC_SYSTEM, cache_tag=f"critic:{an.case_id}")
    trace.append({"stage": "critic", "usage": meta["usage"], "cached": meta.get("cached"), "output": parsed})
    return parsed


# ----------------------------------------------------------------------------- post-processing

_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
# A deadline for the *test result* is a date the request gives ("settle by December 13", "before 2026-10-01").
RESULT_DATE_RX = re.compile(rf"\b(?:by|before|until|no later than)\s+(?:the\s+)?(?:{_MONTHS}\.?\s+\d{{1,2}}|\d{{1,2}}\s+{_MONTHS}|\d{{4}}-\d{{2}}-\d{{2}})", re.I)
# Test prices: a per-arm media floor, a fee, or an explicit instruction to price the test.
PRICE_RX = re.compile(r"(per[- ]arm|for each arm|\$\s?\d[\d,.]*[^.?!]{0,40}\barms?\b|setup fee|set-up fee|readout fee|one-time fee|\bfees?\b|"
                      r"\bprice[sd]?\b|\bpricing\b|media floor|\bminimum\b)", re.I)
DELIBERATION_RX = re.compile(r"(\?\s*wait\b|\bwait,|\bactually,|\bhmm\b|\blet me\b|\bre-?calculat)", re.I)


def test_price_given(an: CaseAnalysis) -> bool:
    """True when the request or a visible record attached to the case states a price for running a test."""
    texts = [an.req["question"]] + [n["reason"] for n in an.limit_notes if n["status"] != "not_visible_at_cutoff"]
    return any(PRICE_RX.search(t or "") for t in texts)


def result_deadline_given(an: CaseAnalysis) -> bool:
    return bool(RESULT_DATE_RX.search(an.req["question"] or ""))


def _post_comparisons(an: CaseAnalysis, comps: list[dict], unalloc: float) -> list[dict]:
    """Contract guards on the model's comparisons (field rules from the JSON field guide), never content edits.

    - analyzed tests must use a recorded comparison id; they carry a finding, not a decision rule;
    - proposed tests need a design; a missing decision rule is backfilled from the request's own objective and limit;
    - cost fields only when the request (or a visible record) gives test prices; the budget check is recomputed
      against the actual unallocated balance; deadline fields only when the request names a date for the result.
    """
    out = []
    price, dated = test_price_given(an), result_deadline_given(an)
    for c in comps or []:
        c = {k: v for k, v in c.items() if v is not None or k in ("comparison_id",)}
        if c.get("status") == "proposed":
            if not c.get("varied") and not c.get("decision_rule"):
                continue  # an empty test design is worse than none
            if not c.get("decision_rule"):
                r = an.req
                obj = {"cost_per_outcome": "lowers cost per qualifying outcome", "net_value": "raises net contribution",
                       "max_confirmed_outcomes": "increases confirmed qualifying outcomes"}.get(r["objective"], "improves the primary metric")
                c["decision_rule"] = (f"Switch if the changed arm {obj} ({r['success_event'].replace('_', ' ')}) and "
                                      f"{r['secondary_metric'].replace('_', ' ')} stays {r['secondary_operator']} {r['secondary_limit_pct']}% "
                                      f"once both arms settle; otherwise keep the current version.")
            c["comparison_id"] = None
            if not price:
                for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                    c.pop(k, None)
            if "estimated_cost_usd" in c:
                c["available_for_test_usd"] = unalloc
                c["fits_budget"] = bool(c["estimated_cost_usd"] <= unalloc + 1e-9)
            if not dated:
                c.pop("fits_deadline", None)
                c.pop("timing_note", None)
        elif c.get("comparison_id") not in an.ds.ab_by_comparison:
            continue
        else:
            for k in ("decision_rule", "estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline", "timing_note"):
                c.pop(k, None)
        for k in ("arms", "varied", "held_fixed"):
            c[k] = [str(x) for x in (c.get(k) or [])]
        out.append(c)
    return out


def creative_refs(recs: list[dict]) -> list[dict]:
    """A creative recommendation relies on the edited ad's actual creative and on its cited evidence record."""
    out = []
    for r in recs or []:
        if r.get("ad_variant_id"):
            out.append({"source_id": r["ad_variant_id"], "detail": f"{r['ad_variant_id']} {r.get('element', 'creative')}: "
                        + str(r.get("reference") or r.get("proposed_change") or "")[:160]})
        if r.get("source_id"):
            out.append({"source_id": r["source_id"], "detail": str(r.get("reason") or r.get("reference") or "creative evidence")[:200]})
    return out


def _post_creatives(recs: list[dict]) -> list[dict]:
    ids = id_universe()
    out = []
    for r in recs or []:
        r = {k: v for k, v in r.items() if v is not None or k == "ad_variant_id"}
        if r.get("ad_variant_id") and r["ad_variant_id"] not in ids:
            r["ad_variant_id"] = None
        if r.get("source_id") and r["source_id"] not in ids:
            r.pop("source_id")
        out.append(r)
    return out


def fallback_rationale(an: CaseAnalysis, result: dict) -> str:
    if not result["allocations"]:
        reasons = sorted({c.exclusion for c in an.candidates if c.scope_eligible and c.exclusion})
        return f"Hold the ${an.req['budget_usd']}: no eligible option has settled results that meet the limit ({'; '.join(reasons)[:200]})."
    parts = []
    cand = {(c.scope_id, c.ad_id): c for c in an.candidates}
    for a in result["allocations"]:
        c = cand[(a["scope"]["scope_id"], a["ad_variant_id"])]
        parts.append(f"{c.ad_id} in {c.scope_id} gets ${a['allocation_usd']} ({c.primary_name} {c.primary_value}, "
                     f"{c.sec_name} {c.sec_value}% vs {c.sec_operator} {c.sec_limit}%)")
    return "Fund " + "; ".join(parts) + f". ${result['unallocated_budget_usd']} stays unallocated where no further capped, settled option qualifies."


def _execute(ds, case_id: str, plan: Plan | None) -> tuple[CaseAnalysis, dict]:
    an = analysis_for(ds, case_id, plan)
    if plan and plan.allocation_mode == "hold":
        res = {"mode": "hold", "allocations": [], "unallocated_budget_usd": an.req["budget_usd"], "steps": ["hold: " + plan.hold_reason]}
    elif plan and plan.allocation_mode == "blocks" and plan.blocks:
        from .tools import _blocks
        res = choose_blocks(an, _blocks(plan.model_dump()), max(1, plan.max_blocks or 1))
    else:
        res = allocate(an, shared_caps=[s.model_dump() for s in plan.shared_caps] if plan else None)
    return an, res


def run_case(ds, case_id: str, use_llm: bool = True, max_revisions: int = 1) -> tuple[dict, dict]:
    t0 = time.time()
    trace: list = []
    record = {"case_id": case_id, "use_llm": use_llm, "fallback": False, "errors": []}
    base = CaseAnalysis(ds, case_id)
    baseline = allocate(base)
    record["baseline_allocation"] = {"allocations": baseline["allocations"], "unallocated": baseline["unallocated_budget_usd"]}
    plan, retrieved, composed = None, [], None
    an, result = base, baseline
    if use_llm and llm.available():
        try:
            feedback = None
            for attempt in range(max_revisions + 1):
                plan, retrieved = run_planner(ds, case_id, feedback=feedback, trace=trace)
                an, result = _execute(ds, case_id, plan)
                det = validate_allocation(an, result["allocations"], result["unallocated_budget_usd"], result.get("mode", "greedy"))
                composed = compose(an, plan, result, retrieved, trace)
                review = critique(an, plan, result, composed, det, trace)
                record.setdefault("critic", []).append(review)
                if review["verdict"] == "pass" and not det:
                    break
                if review["verdict"] == "revise_text" and not det:
                    composed = compose(an, plan, result, retrieved, trace, feedback="; ".join(review["issues"]) + " " + review["fix_instructions"])
                    break
                feedback = "; ".join(det + review["issues"]) + " " + review["fix_instructions"]
        except Exception as e:  # noqa: BLE001
            record["fallback"] = True
            record["errors"].append(f"{type(e).__name__}: {e}")
            record["traceback"] = traceback.format_exc()[-2000:]
            if plan is None:
                an, result = base, baseline
    else:
        record["fallback"] = True
        record["errors"].append("LLM disabled or no API key: deterministic baseline with templated text")

    det = validate_allocation(an, result["allocations"], result["unallocated_budget_usd"], result.get("mode", "greedy"))
    if det:
        # never ship an allocation that breaks a hard constraint: revert to the verified deterministic baseline
        record["errors"].append("validator rejected allocation, reverted to baseline: " + "; ".join(det))
        an, result = base, baseline
    composed = composed or {}
    refs, dropped = clean_refs(an, default_refs(an, result["allocations"]) + list(composed.get("extra_evidence_refs") or []))
    record["dropped_refs"] = dropped
    row = {
        "case_id": case_id,
        "allocations_json": result["allocations"],
        "unallocated_budget_usd": result["unallocated_budget_usd"],
        "decision_metrics_json": decision_metrics(an),
        "creative_recommendations_json": _post_creatives(composed.get("creative_recommendations")),
        "comparisons_json": _post_comparisons(an, composed.get("comparisons"), result["unallocated_budget_usd"]),
        "evidence_refs_json": refs,
        "rationale": (composed.get("rationale") or fallback_rationale(an, result)).strip(),
    }
    record.update({"plan": plan.model_dump() if plan else None, "optimizer": {k: v for k, v in result.items() if k != "ranked"},
                   "trace": trace, "seconds": round(time.time() - t0, 2),
                   "llm_calls": sum(1 for t in trace if "usage" in t),
                   "tokens_in": sum(t["usage"]["input_tokens"] for t in trace if "usage" in t),
                   "tokens_out": sum(t["usage"]["output_tokens"] for t in trace if "usage" in t),
                   "changed_vs_baseline": sorted(map(json.dumps, result["allocations"])) != sorted(map(json.dumps, baseline["allocations"]))})
    return row, record


def serialize_row(row: dict) -> dict:
    out = {}
    for k in COLUMNS:
        v = row[k]
        if k.endswith("_json"):
            out[k] = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        elif k == "unallocated_budget_usd":
            out[k] = (int(v) if float(v).is_integer() else r2(v))
        else:
            out[k] = v
    return out
