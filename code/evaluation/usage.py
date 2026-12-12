"""Render evaluation/usage_report.md from the final run summary and the LLM response cache.

Usage: uv run --project code python code/evaluation/usage.py [--summary code/traces/scored/_run_summary.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

EVAL = Path(__file__).resolve().parent
CODE = EVAL.parent
sys.path.insert(0, str(CODE))

from agent.llm import CACHE_DIR, price_for  # noqa: E402


def vision_usage() -> dict:
    """One-time creative inspection calls, recovered from the response cache (they are reused by every run)."""
    per = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0})
    for p in CACHE_DIR.rglob("*.json"):
        try:
            d = json.loads(p.read_text())
            body = json.loads(d.get("text") or "{}")
        except Exception:
            continue
        if isinstance(body, dict) and ("media_type" in body or ("items" in body and body["items"] and "media_index" in body["items"][0])):
            m = per[d["model"]]
            m["calls"] += 1
            m["input_tokens"] += d["usage"]["input_tokens"]
            m["output_tokens"] += d["usage"]["output_tokens"]
    return dict(per)


def cost(model: str, tin: int, tout: int) -> float:
    pi, po = price_for(model)
    return tin / 1e6 * pi + tout / 1e6 * po


def render(summary: dict, vis: dict) -> str:
    n = summary["cases"]
    usage = summary.get("usage_by_model", {})
    L = ["# Token usage and cost report", "",
         f"Source: `code/traces/{summary['split']}/_run_summary.json`, written by the final full-dataset run that produced the",
         f"submitted `output.csv` ({n} requests, mode `{summary.get('mode')}`"
         + (f", {summary.get('batch_size')} cases per batched call" if summary.get("batch_size") else "") + f", wall time {summary['seconds']} s).", "",
         "Provider: **Google Gemini API** (`google-genai` SDK). All calls used a free-tier key with per-model daily request quotas,",
         "so the run rotated through a pool of Gemini models (see `GEMINI_MODEL_POOL` in `code/agent/llm.py`). The **billed** cost",
         "was **$0**. The *estimated* cost below applies list prices for these models (USD per 1M input/output tokens,",
         "configurable in `code/agent/llm.py`) to show what the same run would cost on a paid tier.", "",
         "## Final run: per-model breakdown", "",
         "| Provider | Model | Calls | of which cache hits | Input tokens | Output tokens | Total tokens | Est. cost (USD) |",
         "|---|---|---|---|---|---|---|---|"]
    ti = to = tc = 0
    tcost = 0.0
    for m, u in sorted(usage.items()):
        c = cost(m, u["input_tokens"], u["output_tokens"])
        L.append(f"| Google | `{m}` | {u['calls']} | {u['cached_calls']} | {u['input_tokens']:,} | {u['output_tokens']:,} | "
                 f"{u['input_tokens'] + u['output_tokens']:,} | {c:.4f} |")
        ti += u["input_tokens"]
        to += u["output_tokens"]
        tc += u["calls"]
        tcost += c
    L.append(f"| **Overall** | | **{tc}** | | **{ti:,}** | **{to:,}** | **{ti + to:,}** | **{tcost:.4f}** |")
    L += ["", "## Per-request averages (final run)", "",
          f"- Requests in the run: **{n}**",
          f"- Model calls: {tc} in total, **{tc / n:.3f} per request** (each batched call covers several requests)",
          f"- Total tokens: {ti + to:,}; **average {(ti + to) / n:,.0f} tokens per request** ({ti / n:,.0f} input + {to / n:,.0f} output)",
          f"- Estimated cost: **${tcost:.4f} total, ${tcost / n:.5f} per request** (billed: $0, free tier)",
          f"- Requests that fell back to the deterministic plan because no LLM output was available: {len(summary.get('fallback_cases', []))}", ""]
    if vis:
        vi = sum(v["input_tokens"] for v in vis.values())
        vo = sum(v["output_tokens"] for v in vis.values())
        vc = sum(v["calls"] for v in vis.values())
        vcost = sum(cost(m, v["input_tokens"], v["output_tokens"]) for m, v in vis.items())
        L += ["## One-time creative inspection (vision), reused by the run", "",
              "The 88 media files (60 images, 28 videos) were inspected once with the vision model. The results are cached in",
              "`code/.cache/creatives/` and read by every run without further calls. This cost is not part of the per-request",
              "numbers above; it is listed separately for completeness.", "",
              "| Model | Calls | Input tokens | Output tokens | Est. cost (USD) |", "|---|---|---|---|---|"]
        for m, v in sorted(vis.items()):
            L.append(f"| `{m}` | {v['calls']} | {v['input_tokens']:,} | {v['output_tokens']:,} | {cost(m, v['input_tokens'], v['output_tokens']):.4f} |")
        L += [f"| **Total** | **{vc}** | **{vi:,}** | **{vo:,}** | **{vcost:.4f}** |", "",
              f"Including the vision preprocessing, the overall total is {ti + to + vi + vo:,} tokens, with an estimated "
              f"${tcost + vcost:.4f} (${(tcost + vcost) / n:.5f} per request).", ""]
    L += ["## Notes", "",
          "- Token counts come from the API's `usage_metadata`. Output tokens include the model's thinking tokens where reported.",
          "- Cache hits replay a stored response and cost nothing; they are counted as calls with their original token counts so",
          "  that totals reflect the work behind the submitted output.",
          "- Per-request token figures in the traces (`code/traces/scored/<case>.json`) apportion each batched call evenly across",
          "  the requests in its batch.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(CODE / "traces" / "scored" / "_run_summary.json"))
    ap.add_argument("--out", default=str(EVAL / "usage_report.md"))
    a = ap.parse_args(argv)
    summary = json.loads(Path(a.summary).read_text())
    Path(a.out).write_text(render(summary, vision_usage()), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
