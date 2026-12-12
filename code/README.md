# Campaign budget agent: "Are the Campaigns Working?" (HackerRank Orchestrate, December 2026)

The agent decides, for each marketing request, which client ads to fund, in which scopes (market × audience ×
placement), and how many dollars each one gets. It reports the primary and secondary metrics behind the
decision, analyses completed A/B tests, proposes follow-up tests and creative edits, and cites the records it
used. The plan follows the client's objective and secondary limit, uses only evidence published by the
request's `as_of` cutoff, and leaves money unallocated when nothing qualifies to spend it.

## Architecture

```
request ──► evidence tools (deterministic) ──► LLM reasoning (Gemini) ──► budget optimizer ──► critic/validator ──► output row + trace
             data.py / analysis.py / tools.py     batch_agent.py | planner.py    optimizer.py        optimizer.validate_allocation,
             creative.py (vision, cached)                                                              grounding check, ref cleaning
```

| Component | File | What it does |
|---|---|---|
| Data access | `agent/data.py` | Loads every SQLite table, the CSVs and the campaign briefs (read-only) into indexed lookups. |
| Evidence engine | `agent/analysis.py` | Reconstructs what was knowable at `as_of`. Hides reports published after the cutoff. Prefers signed or final reconciliations over dashboard placeholders, open reviews and operational exports. Marks pending (`settles_on`) and unavailable (zero denominator) results. Pools each (scope, ad) pair's deliveries. Computes cost per outcome, net value (per-ad unit values supported), confirmed outcomes and the pooled secondary rate with its limit check. Applies scope eligibility and caps and the ad limit in force (visible at the cutoff, effective by the decision deadline, latest wins). |
| Tools | `agent/tools.py` | `get_delivery_reports`, `get_ad_creative` (copy plus vision inspection), `get_ab_test` (per-arm results), `get_video_segments` (retention and CTA per 100 playbacks), `get_peer_context`, `calculate` (safe arithmetic) and `simulate_plan` (runs the optimizer under proposed constraints). |
| Creative vision | `agent/creative.py` | Sends every image and video (inline, frames and audio) to the Gemini vision model and gets back structured descriptions: product presentation, verbatim on-screen text, offer and CTA, and a timestamped timeline for videos. Results are cached per file hash. Text-only or missing media is reported as `inspected: false`, never invented. |
| LLM reasoning (default, batch mode) | `agent/batch_agent.py` | Builds an evidence dossier per case from the tools, groups cases by campaign so they share one brief and creative catalog, and makes one structured call per batch. The LLM extracts request-specific constraints (closed markets, creative or handoff exclusions, per-ad unit values, minimum outcomes, shared caps, indivisible booking blocks, hold) and writes the rationale, comparisons, creative recommendations and extra citations. |
| LLM reasoning (agentic mode) | `agent/planner.py` + `pipeline.py` | A per-case tool-calling loop (up to 8 rounds) that ends with `submit_plan`, followed by a composer call and an LLM critic with one bounded revision. Same constraint schema. Needs about 8 calls per case, so it suits paid keys. |
| Optimizer | `agent/optimizer.py` | Exact LP solution by greedy efficiency fill (one budget row with nested caps), in whole dollars, respecting scope caps, ad limits and shared caps. A `blocks` mode enumerates indivisible booking options. `validate_allocation` independently checks budget reconciliation, eligibility, caps and fundability. |
| Analytics: per-scope leaders | `batch_agent.leaders`, `case_targets` | For each scope, which delivery leads on outcomes, clicks, CTR, cost per outcome and each funnel event (installs, form submits), plus the pending candidates. The LLM classifies phrases such as "the volume leader" or "the install leader in each market" as a role, metric and scope (`question_targets`), and code looks up the delivery id. The model never types the id itself. |
| Completeness critic | `batch_agent.completeness_issues`, `complete_rows` | The LLM declares a checklist of what the request asks for (`request_asks`). A deterministic check, backed by a lexical detector, compares it with the composed row: a requested test with no proposed comparison, a creative test with no creative recommendation, stated prices without a cost estimate, a stated date without `fits_deadline`, or deliberation in client-facing text. One bounded, batched completion call fills only the gaps. The model may decline a conditional ask whose condition does not hold, and it must give a reason, which is logged. |
| Focused block re-plan | `batch_agent.needs_block_replan`, `replan_blocks` | If the request states fixed or indivisible options but the plan cannot execute them, a narrow extraction call re-encodes the options: signed booking quotes, fixed options with projected counts and overlaps, and contribution values from signed finance terms. If the model declares blocks but lists none, they are seeded from the case's signed booking records. |
| Critic and guardrails | `batch_agent.py`, `pipeline.py` | (1) Each LLM constraint must quote verbatim the request sentence or record it relies on; ungrounded constraints are rejected and logged. (2) Allocations that fail validation revert to the verified baseline. (3) If the executed allocation differs from the one the LLM expected, the rationale is replaced with a templated one so the text never contradicts the numbers. (4) Citations to unknown IDs or to records published after the cutoff are dropped. (5) Test budgets are recomputed (`available_for_test_usd` is the post-rollout balance; `fits_budget` is recalculated). (6) Field-guide contract: cost fields only when the request or a visible record states test prices; `fits_deadline` only when the request names a date for the result; analyzed tests carry a finding, not a decision rule. (7) Evidence refs: the request row (naming the brief file), every eligible scope, the reports behind every decision metric, the ads edited by creative recommendations and their cited evidence, and the question's resolved targets. |

**Why hybrid.** Dollars, rates, caps and cutoff visibility are computed by code; an LLM doing mental arithmetic
is a liability there. The requests, though, are written in free text and carry rules the tables cannot express
("Require at least 9 confirmed outcomes", "the shared cap covers ad_85 and ad_86", "Book at most one complete
block", a signed handoff that only approves the creative showing the white shoe). The LLM reads those rules and
the inspected creatives, and turns them into typed constraints for the optimizer. It also writes the
client-facing analysis.

## Setup

Requires Python ≥ 3.12, [uv](https://docs.astral.sh/uv/), and `ffprobe` (ffmpeg) for video durations.

```bash
cd code
uv sync                      # installs google-genai, pydantic, python-dotenv (see pyproject.toml / uv.lock)
cp .env.example .env         # then put your key in .env:  GEMINI_API_KEY=...
```

Environment variables (secrets are read only from the environment or an uncommitted `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | (required for LLM stages) | Google AI Studio key |
| `GEMINI_MODEL` | `gemini-3.6-flash` | preferred model |
| `GEMINI_MODEL_POOL` | `gemini-3.6-flash,gemini-3.5-flash,gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite` | fallback order when a model's daily quota is exhausted |
| `GEMINI_VISION_MODEL` | `GEMINI_MODEL` | model for creative inspection |
| `CAMPAIGN_AGENT_ENV_FILE` | – | optional path to another env file |
| `CAMPAIGN_AGENT_NO_CACHE` | – | `1` disables the response cache |

## Run

From the repository root:

```bash
# reproduce output.csv (500 scored requests) -> ./output.csv, traces -> code/traces/scored/
uv run --project code python code/main.py --batch-size 6

# the 37 sample requests -> code/evaluation/samples_predictions.csv
uv run --project code python code/main.py --samples --batch-size 6

# options: --mode agentic (per-case tool loop), --no-llm (deterministic only), --cases case_01 case_36,
#          --warm-creatives (inspect all media once)
```

## Evaluate

```bash
uv run --project code python code/evaluation/main.py --samples      # gold comparison on the 37 samples
uv run --project code python code/evaluation/main.py                # per-case verdicts for output.csv -> evaluation/evaluation.md
uv run --project code python code/evaluation/main.py --judge        # + LLM judge (uses quota)
uv run --project code python code/evaluation/usage.py               # evaluation/usage_report.md from the final run summary
uv run --project code python code/tests/test_engine.py              # synthetic edge-case tests
```

The evaluator works at three levels.
1. **Sample gold comparison:** allocation exact match, unallocated, funded-pair precision/recall/F1, dollar
   overlap, field-level decision metrics, evidence-reference recall/precision, analyzed-test IDs, proposed-test
   presence, test budget feasibility, and creative-recommendation presence.
2. **One verdict per scored case:** Evidence (request and brief cited; no record published after the cutoff;
   scopes belong to the case; secondary reports of funded pairs cited), Reasoning (secondary rates recomputed
   from raw SQL rather than the agent's module; analyzed tests exist and were visible at the cutoff; proposed
   tests have varied/held_fixed/decision_rule and consistent costs), and Decision (budget reconciles, eligible
   scopes, client ads only, caps respected, funded pairs confirmed and within the secondary limit). Planner
   changes from the baseline and any fallbacks are flagged.
3. **Optional LLM judge.**

See `evaluation/evaluation_summary.md` for the measured results, failure analysis and improvements, and
`evaluation/evaluation.md` for the per-case verdicts.

## How comparisons are used

Completed A/B tests (`ab_tests.sqlite`) visible by `as_of` are joined to their arm deliveries. Each arm's
spend, qualifying outcomes, cost per outcome and secondary rate are computed from its own reports, and the
assignment and held-fixed notes are passed to the LLM. A finding credits a specific element only when the test
isolated it; otherwise the full ads are compared, and a follow-up test is proposed that varies one element.
Today's allocation always comes from the evidence available at the cutoff. Proposed tests are plans for later,
and their cost is checked against the unallocated balance after the rollout.

## Optional provider: NVIDIA Nemotron (or any OpenAI-compatible endpoint)

Text reasoning calls can run on an OpenAI-compatible endpoint; image/video inspection stays on Gemini (cached):

```bash
LLM_PROVIDER=openai_compat NVIDIA_API_KEY=... \
OPENAI_COMPAT_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b uv run --project code python code/main.py --batch-size 6
```

It uses schema-constrained decoding (`json_schema`), caps thinking tokens (`OPENAI_COMPAT_MAX_THINKING`, default 4096)
and keeps a separate cache namespace. Measured on the 37 samples with the same code (see
`evaluation/evaluation_summary.md`), it matched every allocation but had lower evidence precision and dropped 5 cases
from one batch, so the submitted run uses Gemini.

## Reproducibility and nondeterminism

- Ordering, tie-breaks, rounding (whole-dollar allocations, two-decimal metrics) and JSON serialization are
  deterministic.
- The deterministic engine alone (`--no-llm`) is fully reproducible. It reproduces all 37 sample allocations and
  every decision-metric field.
- LLM outputs use temperature 0 and are cached on disk (`code/.cache/llm`) keyed by request content, so a rerun
  of the same inputs replays the same answers. Without the cache, provider-side sampling can change wording,
  and occasionally a constraint. Every constraint is then grounding-checked and validated.
- Replaying the final run from the cache regenerates the submitted `output.csv` byte for byte (repair and
  completion batches are chunked in case-id order so their cache keys are stable).
- Free-tier quotas: the pool rotation means different batches can be answered by different Gemini models. The
  model used is recorded in each case trace (`batch_meta.model`).

## Traces

`code/traces/scored/<case_id>.json` holds one trace per case: the baseline allocation, the dossier tool step,
the LLM output, the grounded plan and any rejected constraints, the optimizer steps (binding constraint per
allocation), the critic/validator results, dropped citations, fallback flags and the apportioned token usage.
`_run_summary.json` aggregates usage, timing and fallbacks.

## Limitations

- The historical average cost per outcome is used as the planning estimate up to the signed caps. Marginal
  returns beyond the caps are not modelled, and the optimizer never spends past them.
- In batch mode, retrieval is "all relevant tools, run up front" rather than chosen by the LLM turn by turn.
  The agentic mode keeps the model-driven tool loop but needs a paid quota.
- Vision descriptions come from a model and may miss small details; they are cached, cited and treated as
  evidence, not ground truth.
