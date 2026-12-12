"""Read-only access to the participant-facing dataset.

Every table is loaded once into memory (the SQLite files are small) and exposed
through simple indexed lookups. Nothing here decides anything; the evidence
tools in ``tools.py`` and the analysis in ``analysis.py`` build on top of it.
"""
from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "dataset"


def _rows(db: str, table: str) -> list[dict]:
    con = sqlite3.connect(f"file:{DATASET / (db + '.sqlite')}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


def _num(v):
    if v is None or v == "":
        return None
    f = float(v)
    return int(f) if f.is_integer() else f


@dataclass
class Dataset:
    requests: dict[str, dict] = field(default_factory=dict)
    sample_ids: set[str] = field(default_factory=set)
    scored_ids: list[str] = field(default_factory=list)
    ads: dict[str, dict] = field(default_factory=dict)
    ads_by_campaign: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    scopes: dict[str, dict] = field(default_factory=dict)
    scopes_by_case: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    deliveries: dict[str, dict] = field(default_factory=dict)
    deliveries_by_scope: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    deliveries_by_ad: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    outcomes_by_delivery: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    secondary_by_delivery: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    limits_by_scope: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    ab_by_delivery: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    ab_by_comparison: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    video_by_delivery: dict[str, list[dict]] = field(default_factory=lambda: defaultdict(list))
    briefs: dict[str, str] = field(default_factory=dict)  # campaign_id -> markdown
    brief_files: dict[str, str] = field(default_factory=dict)


@lru_cache(maxsize=1)
def load() -> Dataset:
    ds = Dataset()
    for fname, is_sample in (("sample_marketing_requests.csv", True), ("marketing_requests.csv", False)):
        with open(DATASET / fname, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                for k in ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"):
                    r[k] = _num(r.get(k))
                r["is_sample"] = is_sample
                ds.requests[r["case_id"]] = r
                if is_sample:
                    ds.sample_ids.add(r["case_id"])
                else:
                    ds.scored_ids.append(r["case_id"])

    for a in _rows("ads", "ads"):
        ds.ads[a["ad_id"]] = a
        ds.ads_by_campaign[a["campaign_id"]].append(a)

    for s in _rows("case_scopes", "case_scopes"):
        ds.scopes[s["scope_id"]] = s
        if s["case_id"]:
            ds.scopes_by_case[s["case_id"]].append(s)

    for d in _rows("delivery_report", "delivery_report"):
        ds.deliveries[d["delivery_id"]] = d
        ds.deliveries_by_scope[d["scope_id"]].append(d)
        ds.deliveries_by_ad[d["ad_id"]].append(d)

    for o in _rows("outcome_reports", "outcome_reports"):
        ds.outcomes_by_delivery[o["delivery_id"]].append(o)
    for o in _rows("secondary_reports", "secondary_reports"):
        ds.secondary_by_delivery[o["delivery_id"]].append(o)
    for lim in _rows("ad_limits", "ad_limits"):
        ds.limits_by_scope[lim["scope_id"]].append(lim)
    for t in _rows("ab_tests", "ab_tests"):
        ds.ab_by_delivery[t["delivery_id"]].append(t)
        ds.ab_by_comparison[t["comparison_id"]].append(t)
    for v in _rows("video_segment_metrics", "video_segment_metrics"):
        ds.video_by_delivery[v["delivery_id"]].append(v)

    for p in sorted((DATASET / "campaign_briefs").glob("*.md")):
        text = p.read_text(encoding="utf-8")
        cid = None
        for line in text.splitlines():
            if "Campaign ID" in line and "`" in line:
                cid = line.split("`")[1]
                break
        if cid:
            ds.briefs[cid] = text
            ds.brief_files[cid] = p.name
    return ds
