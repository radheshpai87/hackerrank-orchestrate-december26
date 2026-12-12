"""Deterministic evidence analysis for one marketing request.

This module never guesses: it reconstructs, for every (scope, ad) pair that the
request's case can see, what was *knowable at the `as_of` cutoff*:

* which outcome snapshot is authoritative (signed/final reviews replace
  dashboard placeholders and open reviews; later-published reports are hidden);
* whether the primary metric is confirmed, pending or unavailable;
* the pooled secondary-metric rate, its status and the limit check;
* the spend room left by the scope cap and by any ad-specific limit that is
  visible at the cutoff and effective by the decision deadline.

The LLM planner receives these facts through tools and decides how to use them;
the optimizer turns the accepted candidates into dollars.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .data import Dataset

NON_FINAL_MARKERS = (
    "placeholder",
    "still open",
    "dashboard export",
    "rolling",
    "reconciliation pending",
    "denominator for this dashboard",
    "tracked starts",
    "paid outbound clicks",
    "provisional",
)
FINAL_MARKERS = ("signed", "final", "reconciled", "replacing the cumulative")


def is_visible(reported_on: str | None, as_of: str) -> bool:
    return bool(reported_on) and reported_on <= as_of


def _definition_rank(defn: str | None) -> int:
    """Higher is more authoritative. 0 = non-final, 1 = neutral, 2 = signed/final."""
    d = (defn or "").lower()
    if any(m in d for m in NON_FINAL_MARKERS):
        return 0
    if any(m in d for m in FINAL_MARKERS):
        return 2
    return 1


def pick_outcome_report(reports: list[dict], event: str, as_of: str) -> tuple[dict | None, list[dict], list[dict]]:
    """Return (chosen, visible_reports, hidden_future_reports) for one delivery/event."""
    rel = [r for r in reports if r["event"] == event]
    visible = [r for r in rel if is_visible(r["reported_on"], as_of)]
    hidden = [r for r in rel if not is_visible(r["reported_on"], as_of)]
    if not visible:
        return None, visible, hidden
    chosen = max(visible, key=lambda r: (_definition_rank(r.get("measurement_definition")), r["reported_on"], r["report_id"]))
    return chosen, visible, hidden


def pick_secondary_report(reports: list[dict], metric: str | None, as_of: str) -> tuple[dict | None, list[dict], list[dict]]:
    rel = [r for r in reports if metric is None or r["metric"] == metric] or list(reports)
    visible = [r for r in rel if is_visible(r["reported_on"], as_of)]
    hidden = [r for r in rel if not is_visible(r["reported_on"], as_of)]
    if not visible:
        return None, visible, hidden
    chosen = max(visible, key=lambda r: (r["reported_on"], r["report_id"]))
    return chosen, visible, hidden


def meets(value: float | None, op: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    eps = 1e-9
    if op == "<=":
        return value <= limit + eps
    if op == ">=":
        return value >= limit - eps
    if op == "<":
        return value < limit - eps
    if op == ">":
        return value > limit + eps
    return None


def r2(x: float | None) -> float | None:
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return round(x + 0.0, 2)


@dataclass
class DeliveryFacts:
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    visible: bool
    outcome_report: dict | None = None
    outcome_status: str = "unavailable"  # confirmed | pending | unavailable
    outcomes: int | None = None
    outcome_settles_on: str | None = None
    funnel: list[dict] = field(default_factory=list)
    secondary_report: dict | None = None
    secondary_status: str = "unavailable"
    sec_num: int | None = None
    sec_den: int | None = None
    sec_settles_on: str | None = None
    hidden_reports: list[str] = field(default_factory=list)
    ab: list[dict] = field(default_factory=list)


@dataclass
class Candidate:
    scope_id: str
    ad_id: str
    deliveries: list[str]
    spend: float
    outcomes: int | None
    primary_status: str
    primary_name: str
    primary_value: float | None
    primary_unit: str
    sec_name: str
    sec_num: int | None
    sec_den: int | None
    sec_value: float | None
    sec_status: str
    sec_operator: str
    sec_limit: float | None
    meets_limit: bool | None
    net_value: float | None
    value_per_dollar: float | None
    outcomes_per_dollar: float | None
    impressions: int
    clicks: int
    sources: list[str]
    sec_settles_on: str | None = None
    outcome_settles_on: str | None = None
    scope_eligible: bool = False
    scope_cap: float | None = None
    ad_limit: dict | None = None
    ad_limit_usd: float | None = None
    ad_source: str = "campaign"
    fundable: bool = False
    exclusion: str | None = None
    unit_value: float | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class CaseAnalysis:
    """All deterministic facts for one request."""

    def __init__(self, ds: Dataset, case_id: str, overrides: dict | None = None):
        self.ds = ds
        self.case_id = case_id
        self.req = ds.requests[case_id]
        self.as_of = self.req["as_of"]
        self.deadline = self.req["decision_deadline"] or self.as_of
        self.campaign_id = self.req["campaign_id"]
        self.overrides = overrides or {}
        self.scopes = sorted(ds.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"])
        self.scope_ids = [s["scope_id"] for s in self.scopes]
        self.deliveries: dict[str, DeliveryFacts] = {}
        self.limits: dict[tuple[str, str], dict] = {}
        self.limit_notes: list[dict] = []
        self.candidates: list[Candidate] = []
        self._build()

    # ------------------------------------------------------------------ build
    def _unit_value(self, ad_id: str) -> float | None:
        per_ad = self.overrides.get("unit_value_by_ad") or {}
        inc = self.req.get("incentive_cost_usd") or 0
        if ad_id in per_ad and per_ad[ad_id] is not None:
            return float(per_ad[ad_id]) - float(inc)
        v = self.req.get("outcome_value_usd")
        if v is None:
            return None
        return float(v) - float(inc)

    def _build(self) -> None:
        ds, as_of = self.ds, self.as_of
        event = self.req["success_event"]
        sec_metric = self.req["secondary_metric"]
        for s in self.scopes:
            for d in ds.deliveries_by_scope.get(s["scope_id"], []):
                f = DeliveryFacts(
                    delivery_id=d["delivery_id"], scope_id=d["scope_id"], ad_id=d["ad_id"],
                    delivery_date=d["delivery_date"], impressions=d["impressions"], clicks=d["clicks"],
                    interactions=d["interactions"], video_starts=d["video_starts"], spend_usd=d["spend_usd"],
                    visible=d["delivery_date"] <= as_of,
                )
                reps = ds.outcomes_by_delivery.get(d["delivery_id"], [])
                chosen, vis, hid = pick_outcome_report([r for r in reps if r["stage"] == "outcome"], event, as_of)
                if chosen is None:
                    # fall back to any outcome-stage event (event names always match in this release)
                    outs = [r for r in reps if r["stage"] == "outcome"]
                    if outs:
                        chosen, vis, hid = pick_outcome_report(outs, outs[0]["event"], as_of)
                f.hidden_reports += [r["report_id"] for r in hid]
                if chosen is not None:
                    f.outcome_report = chosen
                    if chosen["count"] is None:
                        f.outcome_status = "pending"
                        f.outcome_settles_on = chosen["settles_on"]
                    else:
                        f.outcome_status = "confirmed"
                        f.outcomes = chosen["count"]
                elif hid:
                    f.outcome_status = "pending"
                    f.outcome_settles_on = min(r["reported_on"] for r in hid)
                f.funnel = [r for r in reps if r["stage"] == "funnel" and is_visible(r["reported_on"], as_of)]
                f.hidden_reports += [r["report_id"] for r in reps if r["stage"] == "funnel" and not is_visible(r["reported_on"], as_of)]

                sreps = ds.secondary_by_delivery.get(d["delivery_id"], [])
                sch, svis, shid = pick_secondary_report(sreps, sec_metric, as_of)
                f.hidden_reports += [r["report_id"] for r in shid]
                if sch is not None:
                    f.secondary_report = sch
                    f.sec_den = sch["denominator"]
                    if sch["numerator"] is None:
                        f.secondary_status = "pending" if sch["settles_on"] else "unavailable"
                        f.sec_settles_on = sch["settles_on"]
                    elif not sch["denominator"]:
                        f.secondary_status = "unavailable"
                        f.sec_num = sch["numerator"]
                    else:
                        f.secondary_status = "confirmed"
                        f.sec_num = sch["numerator"]
                elif shid:
                    f.secondary_status = "pending"
                    f.sec_settles_on = min(r["reported_on"] for r in shid)
                f.ab = [t for t in ds.ab_by_delivery.get(d["delivery_id"], []) if is_visible(t["reported_on"], as_of)]
                self.deliveries[d["delivery_id"]] = f

            # ad-specific limits: visible at cutoff and in force by the decision deadline
            for lim in ds.limits_by_scope.get(s["scope_id"], []):
                note = dict(lim)
                if not is_visible(lim["reported_on"], as_of):
                    note["status"] = "not_visible_at_cutoff"
                elif lim["effective_on"] > self.deadline:
                    note["status"] = "effective_after_deadline"
                else:
                    note["status"] = "candidate"
                self.limit_notes.append(note)
            groups: dict[str, list[dict]] = {}
            for note in self.limit_notes:
                if note["scope_id"] == s["scope_id"] and note["status"] == "candidate":
                    groups.setdefault(note["ad_id"], []).append(note)
            for ad_id, notes in groups.items():
                best = max(notes, key=lambda n: (n["effective_on"], n["reported_on"], n["limit_id"]))
                for n in notes:
                    n["status"] = "in_force" if n is best else "superseded"
                self.limits[(s["scope_id"], ad_id)] = best

        self._build_candidates()

    def _build_candidates(self) -> None:
        req = self.req
        op = req["secondary_operator"]
        limit = req["secondary_limit_pct"]
        excluded = set(self.overrides.get("excluded_scopes") or [])
        excluded_ads = set(self.overrides.get("excluded_ads") or [])
        cap_override = self.overrides.get("scope_cap_override") or {}
        by_pair: dict[tuple[str, str], list[DeliveryFacts]] = {}
        for f in self.deliveries.values():
            if not f.visible:
                continue
            by_pair.setdefault((f.scope_id, f.ad_id), []).append(f)
        for (sid, ad_id), fs in sorted(by_pair.items()):
            scope = self.ds.scopes[sid]
            ad = self.ds.ads.get(ad_id, {})
            spend = sum(f.spend_usd for f in fs)
            statuses = {f.outcome_status for f in fs}
            outcomes = None
            if statuses == {"confirmed"}:
                outcomes = sum(f.outcomes for f in fs)
                p_status = "confirmed"
            elif "pending" in statuses:
                p_status = "pending"
            else:
                p_status = "unavailable"
            s_statuses = {f.secondary_status for f in fs}
            num = den = None
            if s_statuses == {"confirmed"}:
                num = sum(f.sec_num for f in fs)
                den = sum(f.sec_den for f in fs)
                s_status = "confirmed"
            elif "pending" in s_statuses:
                s_status = "pending"
            else:
                s_status = "unavailable"
            bound = (self.overrides.get("secondary_bounds") or {}).get((sid, ad_id))
            if bound and s_status == "pending" and bound.get("denominator"):
                # the request itself states how to bound a pending result (e.g. worst case: every unresolved
                # case counts against the limit); the bounded value is reported as projected, not confirmed
                num, den = int(bound["numerator"]), int(bound["denominator"])
                s_status = "projected"
            sec_value = (100.0 * num / den) if (num is not None and den) else None
            uv = self._unit_value(ad_id)
            net = (outcomes * uv - spend) if (outcomes is not None and uv is not None) else None
            cand = Candidate(
                scope_id=sid, ad_id=ad_id, deliveries=[f.delivery_id for f in fs], spend=spend,
                outcomes=outcomes, primary_status=p_status, primary_name=req["objective"],
                primary_value=None, primary_unit="USD",
                sec_name=req["secondary_metric"], sec_num=num, sec_den=den, sec_value=r2(sec_value),
                sec_status=s_status, sec_operator=op, sec_limit=limit,
                meets_limit=meets(sec_value, op, limit) if s_status in ("confirmed", "projected") else None,
                net_value=r2(net), value_per_dollar=r2(net / spend) if (net is not None and spend) else None,
                outcomes_per_dollar=(outcomes / spend) if (outcomes is not None and spend) else None,
                impressions=sum(f.impressions for f in fs), clicks=sum(f.clicks for f in fs),
                sources=[f.delivery_id for f in fs]
                + [f.outcome_report["report_id"] for f in fs if f.outcome_report]
                + [f.secondary_report["report_id"] for f in fs if f.secondary_report],
                sec_settles_on=max([f.sec_settles_on for f in fs if f.sec_settles_on] or [None], key=lambda x: x or ""),
                outcome_settles_on=max([f.outcome_settles_on for f in fs if f.outcome_settles_on] or [None], key=lambda x: x or ""),
                scope_eligible=bool(scope.get("eligible")),
                scope_cap=cap_override.get(sid, scope.get("max_spend_usd")),
                ad_source=ad.get("ad_source", "unknown"),
                unit_value=uv,
            )
            if req["objective"] == "cost_per_outcome":
                cand.primary_name = "cost_per_outcome"
                cand.primary_value = r2(spend / outcomes) if outcomes else None
                if outcomes == 0:
                    cand.primary_status = "unavailable"
            elif req["objective"] == "net_value":
                cand.primary_name = "net_value"
                cand.primary_value = r2(net)
            else:
                cand.primary_name = "max_confirmed_outcomes"
                cand.primary_value = outcomes
                cand.primary_unit = "count"
            lim = self.limits.get((sid, ad_id))
            if lim:
                cand.ad_limit = lim
                cand.ad_limit_usd = lim["max_spend_usd"]
                if lim["max_spend_usd"] is None and lim["remaining_capacity"] is not None and outcomes:
                    # capacity in qualifying units -> dollars at the observed cost per unit
                    cand.ad_limit_usd = math.floor(lim["remaining_capacity"] * spend / outcomes)
            # ---- fundability
            reason = None
            if ad.get("ad_source") != "campaign" or ad.get("campaign_id") != self.campaign_id:
                reason = "peer or other-campaign ad"
            elif sid in excluded:
                reason = "scope excluded by request"
            elif ad_id in excluded_ads:
                reason = "ad excluded by request"
            elif not cand.scope_eligible:
                reason = "scope not eligible"
            elif cand.scope_cap is not None and cand.scope_cap <= 0:
                reason = "scope cap is zero"
            elif cand.ad_limit_usd is not None and cand.ad_limit_usd <= 0:
                reason = "ad limit is zero"
            elif cand.primary_status != "confirmed" or cand.outcomes in (None, 0):
                reason = f"primary {cand.primary_status}" if cand.outcomes != 0 else "zero confirmed outcomes"
            elif cand.sec_status not in ("confirmed", "projected"):
                reason = f"secondary {cand.sec_status}"
            elif cand.meets_limit is False:
                reason = "fails secondary limit"
            elif req["objective"] == "net_value" and (cand.net_value is None or cand.net_value <= 0):
                reason = "non-positive net value"
            elif self.overrides.get("min_confirmed_outcomes") and (cand.outcomes or 0) < int(self.overrides["min_confirmed_outcomes"]):
                reason = f"fewer than {int(self.overrides['min_confirmed_outcomes'])} confirmed outcomes required by the request"
            cand.exclusion = reason
            cand.fundable = reason is None
            self.candidates.append(cand)

    # ------------------------------------------------------------------ helpers
    def score(self, c: Candidate) -> float:
        """Efficiency used to rank fundable candidates (higher is better)."""
        obj = self.req["objective"]
        if obj == "cost_per_outcome":
            return -(c.spend / c.outcomes)
        if obj == "net_value":
            return c.value_per_dollar if c.value_per_dollar is not None else -1e9
        return c.outcomes_per_dollar or 0.0

    def scope_room(self, sid: str) -> float | None:
        cap = (self.overrides.get("scope_cap_override") or {}).get(sid, self.ds.scopes[sid].get("max_spend_usd"))
        return cap
