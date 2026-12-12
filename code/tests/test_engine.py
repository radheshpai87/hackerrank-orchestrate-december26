"""Synthetic edge-case tests for the deterministic evidence engine and optimizer.

Run: uv run --project code python -m pytest code/tests -q   (or: python code/tests/test_engine.py)

Each test builds a tiny in-memory Dataset so the behaviour is checked independently of the supplied data.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.analysis import CaseAnalysis  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.optimizer import allocate, choose_blocks, validate_allocation  # noqa: E402


def make_ds(budget=100, objective="cost_per_outcome", op="<=", limit=10, as_of="2026-01-10", deadline="2026-01-12",
            value=None, incentive=None):
    ds = Dataset()
    ds.requests["case_t"] = {"case_id": "case_t", "campaign_id": "camp", "question": "q", "as_of": as_of,
                             "decision_deadline": deadline, "budget_usd": budget, "objective": objective,
                             "success_event": "win", "outcome_value_usd": value, "incentive_cost_usd": incentive,
                             "secondary_metric": "bad_rate", "secondary_operator": op, "secondary_limit_pct": limit}
    for k in ("ads_by_campaign", "scopes_by_case", "deliveries_by_scope", "deliveries_by_ad", "outcomes_by_delivery",
              "secondary_by_delivery", "limits_by_scope", "ab_by_delivery", "ab_by_comparison", "video_by_delivery"):
        setattr(ds, k, defaultdict(list))
    return ds


def add_scope(ds, sid, eligible=1, cap=50.0, case="case_t"):
    s = {"scope_id": sid, "case_id": case, "country": "US", "region": sid, "audience": "a", "platform": "p", "channel": "c",
         "device": "mobile", "os": "iOS", "language": "en-US", "age_band": "18+", "eligible": eligible, "max_spend_usd": cap}
    ds.scopes[sid] = s
    ds.scopes_by_case[case].append(s)


def add_ad(ds, ad, source="campaign"):
    a = {"ad_id": ad, "campaign_id": "camp", "ad_copy": "x", "cta": "Go", "media_path": "", "ad_source": source, "brand": "B"}
    ds.ads[ad] = a
    ds.ads_by_campaign["camp"].append(a)


_n = [0]


def add_delivery(ds, sid, ad, spend, outcomes, num, den, date="2026-01-01", out_rep="2026-01-03", sec_rep="2026-01-05",
                 out_settles=None, sec_settles=None, clicks=100, definition=None):
    _n[0] += 1
    did = f"d{_n[0]}"
    d = {"delivery_id": did, "scope_id": sid, "delivery_date": date, "impressions": 1000, "clicks": clicks,
         "interactions": None, "video_starts": None, "spend_usd": spend, "ad_id": ad}
    ds.deliveries[did] = d
    ds.deliveries_by_scope[sid].append(d)
    ds.deliveries_by_ad[ad].append(d)
    ds.outcomes_by_delivery[did].append({"report_id": f"o{_n[0]}", "delivery_id": did, "event": "win", "stage": "outcome",
                                         "count": outcomes, "reported_on": out_rep, "settles_on": out_settles,
                                         "measurement_definition": definition})
    ds.secondary_by_delivery[did].append({"report_id": f"s{_n[0]}", "delivery_id": did, "metric": "bad_rate", "numerator": num,
                                          "denominator": den, "window_days": 7, "reported_on": sec_rep, "settles_on": sec_settles})
    return did


def alloc_set(res):
    return {(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in res["allocations"]}


def test_zero_spend_and_zero_budget():
    ds = make_ds(budget=0)
    add_scope(ds, "s1")
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 50, 10, 0, 10)
    res = allocate(CaseAnalysis(ds, "case_t"))
    assert res["allocations"] == [] and res["unallocated_budget_usd"] == 0


def test_zero_outcomes_not_funded():
    ds = make_ds()
    add_scope(ds, "s1")
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 50, 0, 0, 10)
    an = CaseAnalysis(ds, "case_t")
    assert not an.candidates[0].fundable and allocate(an)["unallocated_budget_usd"] == 100


def test_high_ctr_poor_outcomes_loses():
    ds = make_ds(budget=50)
    add_scope(ds, "s1", cap=50)
    add_ad(ds, "a_ctr")
    add_ad(ds, "a_out")
    add_delivery(ds, "s1", "a_ctr", 50, 5, 0, 10, clicks=900)   # $10 / outcome despite huge CTR
    add_delivery(ds, "s1", "a_out", 50, 10, 0, 10, clicks=50)   # $5 / outcome
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t"))) == {("a_out", "s1", 50)}


def test_strong_primary_but_secondary_fails():
    ds = make_ds(limit=10)
    add_scope(ds, "s1", cap=40)
    add_ad(ds, "cheap")
    add_ad(ds, "safe")
    add_delivery(ds, "s1", "cheap", 30, 15, 3, 20)   # 15% > 10%
    add_delivery(ds, "s1", "safe", 30, 6, 1, 20)     # 5%
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t"))) == {("safe", "s1", 40)}


def test_ge_operator_boundary_passes():
    ds = make_ds(op=">=", limit=94)
    add_scope(ds, "s1", cap=40)
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 30, 10, 47, 50)     # exactly 94%
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t"))) == {("a1", "s1", 40)}


def test_pending_secondary_and_future_reports_excluded():
    ds = make_ds(as_of="2026-01-10")
    add_scope(ds, "s1", cap=40)
    add_ad(ds, "pending")
    add_ad(ds, "future")
    add_delivery(ds, "s1", "pending", 30, 30, None, 20, sec_rep="2026-01-10", sec_settles="2026-01-11")
    add_delivery(ds, "s1", "future", 30, 30, 0, 20, sec_rep="2026-01-11")   # published after the cutoff
    an = CaseAnalysis(ds, "case_t")
    st = {c.ad_id: c.sec_status for c in an.candidates}
    assert st == {"pending": "pending", "future": "pending"}
    assert allocate(an)["allocations"] == []


def test_zero_denominator_is_unavailable():
    ds = make_ds()
    add_scope(ds, "s1")
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 30, 10, 0, 0)
    c = CaseAnalysis(ds, "case_t").candidates[0]
    assert c.sec_status == "unavailable" and c.meets_limit is None and not c.fundable


def test_ineligible_scope_cap_zero_and_peer_ad():
    ds = make_ds()
    add_scope(ds, "inelig", eligible=0, cap=None)
    add_scope(ds, "zero", eligible=1, cap=0)
    add_scope(ds, "ok", eligible=1, cap=30)
    add_ad(ds, "a1")
    add_ad(ds, "peer", source="peer")
    add_delivery(ds, "inelig", "a1", 10, 50, 0, 50)    # best numbers but ineligible audience
    add_delivery(ds, "zero", "a1", 10, 40, 0, 50)
    add_delivery(ds, "ok", "peer", 10, 30, 0, 50)
    add_delivery(ds, "ok", "a1", 30, 5, 0, 20)
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t"))) == {("a1", "ok", 30)}


def test_ad_limit_visibility_and_effective_dates():
    ds = make_ds(as_of="2026-01-10", deadline="2026-01-12")
    add_scope(ds, "s1", cap=80)
    add_ad(ds, "a1")
    add_ad(ds, "a2")
    add_delivery(ds, "s1", "a1", 30, 15, 0, 20)
    add_delivery(ds, "s1", "a2", 30, 6, 0, 20)
    ds.limits_by_scope["s1"] += [
        {"limit_id": "l_old", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 60.0, "remaining_capacity": None,
         "effective_on": "2026-01-05", "reported_on": "2026-01-05", "reason": "provisional"},
        {"limit_id": "l_signed", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 25.0, "remaining_capacity": None,
         "effective_on": "2026-01-09", "reported_on": "2026-01-09", "reason": "signed"},
        {"limit_id": "l_late", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 70.0, "remaining_capacity": None,
         "effective_on": "2026-01-11", "reported_on": "2026-01-11", "reason": "published after cutoff"},
        {"limit_id": "l_next", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 5.0, "remaining_capacity": None,
         "effective_on": "2026-01-20", "reported_on": "2026-01-08", "reason": "next window after deadline"},
    ]
    an = CaseAnalysis(ds, "case_t")
    res = allocate(an)
    # a1 limited by the signed $25; the rest of the scope cap goes to the next-best qualifying ad
    assert alloc_set(res) == {("a1", "s1", 25), ("a2", "s1", 55)}
    assert not validate_allocation(an, res["allocations"], res["unallocated_budget_usd"])


def test_signed_snapshot_beats_newer_placeholder():
    ds = make_ds()
    add_scope(ds, "s1", cap=40)
    add_ad(ds, "a1")
    did = add_delivery(ds, "s1", "a1", 40, 40, 0, 20, out_rep="2026-01-03", definition="Signed review replacing the cumulative snapshot.")
    ds.outcomes_by_delivery[did].append({"report_id": "o_dash", "delivery_id": did, "event": "win", "stage": "outcome", "count": 400,
                                         "reported_on": "2026-01-08", "settles_on": None,
                                         "measurement_definition": "Dashboard placeholder. The signed report controls."})
    c = CaseAnalysis(ds, "case_t").candidates[0]
    assert c.outcomes == 40 and c.primary_value == 1.0


def test_budget_binding_greedy_by_efficiency():
    ds = make_ds(budget=100)
    add_scope(ds, "s1", cap=80)
    add_scope(ds, "s2", cap=80)
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 40, 10, 0, 20)   # $4
    add_delivery(ds, "s2", "a1", 40, 20, 0, 20)   # $2 -> filled first
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t"))) == {("a1", "s2", 80), ("a1", "s1", 20)}


def test_multiple_similar_alternatives_deterministic_tiebreak():
    ds = make_ds(budget=30)
    add_scope(ds, "s1", cap=30)
    add_ad(ds, "a1")
    add_ad(ds, "a2")
    add_delivery(ds, "s1", "a2", 40, 10, 0, 20)
    add_delivery(ds, "s1", "a1", 40, 10, 0, 20)
    r1 = alloc_set(allocate(CaseAnalysis(ds, "case_t")))
    r2 = alloc_set(allocate(CaseAnalysis(ds, "case_t")))
    assert r1 == r2 == {("a1", "s1", 30)}


def test_net_value_and_min_outcomes_and_unit_values():
    ds = make_ds(budget=60, objective="net_value", value=10)
    add_scope(ds, "s1", cap=60)
    add_ad(ds, "big")
    add_ad(ds, "small")
    add_delivery(ds, "s1", "big", 50, 20, 0, 20)    # net 150 -> 3.0 per $
    add_delivery(ds, "s1", "small", 10, 8, 0, 20)   # net 70 -> 7.0 per $ but only 8 outcomes
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t")))== {("small", "s1", 60)}
    an = CaseAnalysis(ds, "case_t", {"min_confirmed_outcomes": 10})
    assert alloc_set(allocate(an)) == {("big", "s1", 60)}
    an = CaseAnalysis(ds, "case_t", {"unit_value_by_ad": {"small": 1}})   # small loses money at $1/unit
    assert alloc_set(allocate(an)) == {("big", "s1", 60)}


def test_shared_cap_across_ads():
    ds = make_ds(budget=200)
    add_scope(ds, "s1", cap=100)
    add_scope(ds, "s2", cap=100)
    add_ad(ds, "a1")
    add_ad(ds, "a2")
    add_delivery(ds, "s1", "a1", 40, 20, 0, 20)
    add_delivery(ds, "s2", "a2", 40, 10, 0, 20)
    res = allocate(CaseAnalysis(ds, "case_t"), shared_caps=[{"ad_ids": ["a1", "a2"], "cap_usd": 120}])
    assert alloc_set(res) == {("a1", "s1", 100), ("a2", "s2", 20)} and res["unallocated_budget_usd"] == 80


def test_indivisible_blocks_pick_most_outcomes():
    ds = make_ds(budget=145, objective="max_confirmed_outcomes")
    add_scope(ds, "s1", cap=None)
    add_ad(ds, "a1")
    add_ad(ds, "a2")
    add_delivery(ds, "s1", "a1", 447.08, 88, 36, 468)
    add_delivery(ds, "s1", "a2", 447.08, 64, 20, 268)
    an = CaseAnalysis(ds, "case_t")
    res = choose_blocks(an, [{"label": "A", "allocations": [{"ad_id": "a1", "scope_id": "s1", "usd": 65}]},
                             {"label": "B", "allocations": [{"ad_id": "a2", "scope_id": "s1", "usd": 138}]}], 1)
    assert alloc_set(res) == {("a2", "s1", 138)} and res["unallocated_budget_usd"] == 7


def test_fixed_options_combined_secondary_and_overlap():
    ds = make_ds(budget=120, objective="max_confirmed_outcomes", limit=10)
    add_scope(ds, "sea", cap=80)
    add_scope(ds, "bos", cap=64)
    add_ad(ds, "vid")
    add_ad(ds, "txt")
    add_delivery(ds, "sea", "vid", 105, 30, 4, 50)
    add_delivery(ds, "bos", "txt", 105, 20, 4, 48)
    an = CaseAnalysis(ds, "case_t")
    blocks = [
        {"label": "SV", "allocations": [{"ad_id": "vid", "scope_id": "sea", "usd": 60}], "projected_outcomes": 12,
         "projected_secondary_numerator": 3, "projected_secondary_denominator": 20, "conflicts_with": ["B"]},
        {"label": "BT", "allocations": [{"ad_id": "txt", "scope_id": "bos", "usd": 60}], "projected_outcomes": 8,
         "projected_secondary_numerator": 1, "projected_secondary_denominator": 20, "conflicts_with": ["B"]},
        {"label": "B", "allocations": [{"ad_id": "vid", "scope_id": "sea", "usd": 42}, {"ad_id": "txt", "scope_id": "bos", "usd": 58}],
         "projected_outcomes": 17, "projected_secondary_numerator": 2, "projected_secondary_denominator": 30, "conflicts_with": ["SV", "BT"]},
    ]
    res = choose_blocks(an, blocks, 3)
    # SV alone fails 15% but SV+BT combined is exactly 10% and beats the 17-order bundle
    assert alloc_set(res) == {("vid", "sea", 60), ("txt", "bos", 60)}


def test_missing_media_reported_not_invented():
    from agent import creative
    assert creative.describe("")["inspected"] is False
    assert creative.describe("media/does-not-exist.jpg")["inspected"] is False


def test_net_value_block_needs_positive_net():
    # full-budget alternatives: book the one with positive net value; never book a loss-making option
    ds = make_ds(budget=135, objective="net_value", limit=10, incentive=0.55)
    add_scope(ds, "la", cap=135)
    add_ad(ds, "a1")
    add_ad(ds, "a2")
    add_delivery(ds, "la", "a1", 1024.2, 160, 1, 20)
    add_delivery(ds, "la", "a2", 1024.2, 220, 1, 20)
    an = CaseAnalysis(ds, "case_t", {"unit_value_by_ad": {"a1": 9.20, "a2": 6.30}})
    blocks = [{"label": "A1", "allocations": [{"ad_id": "a1", "scope_id": "la", "usd": 135}]},
              {"label": "A2", "allocations": [{"ad_id": "a2", "scope_id": "la", "usd": 135}]}]
    res = choose_blocks(an, blocks, 1)
    # a1: floor(135/1024.2*160)=21 orders x (9.20-0.55) - 135 = 46.65 > a2: 28 x 5.75 - 135 = 26
    assert alloc_set(res) == {("a1", "la", 135)}, res["steps"]
    an_low = CaseAnalysis(ds, "case_t", {"unit_value_by_ad": {"a1": 5.0, "a2": 4.0}})
    res = choose_blocks(an_low, blocks, 1)
    assert res["allocations"] == [] and res["unallocated_budget_usd"] == 135, res["steps"]


def test_question_target_leader_resolution():
    # "the variant with the most installs" is resolved by code from the funnel, not by the model
    from agent.batch_agent import case_targets
    ds = make_ds()
    add_scope(ds, "s1")
    add_ad(ds, "a1")
    add_ad(ds, "a2")
    d1 = add_delivery(ds, "s1", "a1", 50, 20, 1, 20)
    d2 = add_delivery(ds, "s1", "a2", 50, 10, 1, 20)
    ds.outcomes_by_delivery[d1].append({"report_id": "f1", "delivery_id": d1, "event": "app_install", "stage": "funnel",
                                        "count": 30, "reported_on": "2026-01-03", "settles_on": None, "measurement_definition": None})
    ds.outcomes_by_delivery[d2].append({"report_id": "f2", "delivery_id": d2, "event": "app_install", "stage": "funnel",
                                        "count": 45, "reported_on": "2026-01-03", "settles_on": None, "measurement_definition": None})
    an = CaseAnalysis(ds, "case_t")
    got = case_targets(an, [{"phrase": "most installs", "kind": "leader", "metric": "installs", "scope_ids": ["s1"]},
                            {"phrase": "volume leader", "kind": "leader", "metric": "qualifying outcomes", "scope_ids": ["s1"]},
                            {"phrase": "foreign id", "kind": "id", "source_id": "delivery_999999"}])
    assert [g["source_id"] for g in got] == [d2, d1], got


def test_contract_guards_on_test_fields():
    # cost fields only with stated prices, deadline fields only with a stated date; analyzed tests carry no decision rule
    from agent.pipeline import _post_comparisons
    ds = make_ds(budget=100)
    add_scope(ds, "s1")
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 50, 10, 1, 20)
    ds.ab_by_comparison["ab-x"] = [{"comparison_id": "ab-x"}]
    comps = [{"status": "proposed", "comparison_id": None, "arms": ["A", "B"], "varied": ["cta"], "held_fixed": ["audience"],
              "decision_rule": "Switch if cheaper.", "estimated_cost_usd": 50, "fits_budget": True, "fits_deadline": True,
              "timing_note": "fits"},
             {"status": "analyzed", "comparison_id": "ab-x", "arms": ["arm_01", "arm_02"], "varied": ["cta"], "held_fixed": [],
              "finding": "B cheaper", "decision_rule": "n/a"}]
    out = _post_comparisons(CaseAnalysis(ds, "case_t"), [dict(c) for c in comps], 30)
    assert "estimated_cost_usd" not in out[0] and "fits_deadline" not in out[0] and "decision_rule" not in out[1], out
    ds.requests["case_t"]["question"] = "A test needs $25 of media per arm. Can both arms settle by December 13?"
    out = _post_comparisons(CaseAnalysis(ds, "case_t"), [dict(c) for c in comps], 30)
    assert out[0]["estimated_cost_usd"] == 50 and out[0]["available_for_test_usd"] == 30 and out[0]["fits_budget"] is False
    assert out[0]["fits_deadline"] is True, out


def test_completeness_check_flags_missing_test():
    from agent.batch_agent import completeness_issues
    ds = make_ds()
    add_scope(ds, "s1")
    add_ad(ds, "a1")
    add_delivery(ds, "s1", "a1", 50, 10, 1, 20)
    ds.requests["case_t"]["question"] = "Fund the placement and propose a follow-up test of the opening."
    an = CaseAnalysis(ds, "case_t")
    row = {"comparisons_json": [], "creative_recommendations_json": [], "rationale": "Fund a1."}
    items = {i["item"] for i in completeness_issues(an, {"request_asks": ["allocation"]}, row)}
    assert items == {"propose_test", "creative_recommendation"}, items
    row["rationale"] = "Fund a1? Wait, a1 is over the cap."
    assert "rewrite_text" in {i["item"] for i in completeness_issues(an, {}, row)}


def test_request_stated_worst_case_bound_on_pending_secondary():
    # pending result with a request-stated worst case (0 observed + 2 unresolved of a fixed 100 -> 2%) at a <= 2% limit
    ds = make_ds(budget=140, limit=2)
    add_scope(ds, "s1", cap=140)
    add_ad(ds, "en")
    add_ad(ds, "es")
    add_delivery(ds, "s1", "en", 112.7, 14, 1, 101)
    add_delivery(ds, "s1", "es", 112.7, 28, None, 100, sec_settles="2026-01-20")
    assert alloc_set(allocate(CaseAnalysis(ds, "case_t"))) == {("en", "s1", 140)}
    an = CaseAnalysis(ds, "case_t", {"secondary_bounds": {("s1", "es"): {"numerator": 2, "denominator": 100}}})
    es = next(c for c in an.candidates if c.ad_id == "es")
    assert es.sec_status == "projected" and es.meets_limit is True
    assert alloc_set(allocate(an)) == {("es", "s1", 140)}
    an = CaseAnalysis(ds, "case_t", {"secondary_bounds": {("s1", "es"): {"numerator": 3, "denominator": 100}}})
    assert alloc_set(allocate(an)) == {("en", "s1", 140)}


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    raise SystemExit(1 if fails else 0)
