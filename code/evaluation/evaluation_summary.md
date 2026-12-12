# Evaluation summary

All numbers below were measured by running the scripts in this folder; none are estimated. The commands to
reproduce them are listed in `code/README.md`.

## 1. Sample gold comparison (37 public sample requests)

`uv run --project code python code/evaluation/main.py --samples` compares `samples_predictions.csv` with
`dataset/sample_output.csv`. The gold answers are used only for this scoring, never as inference inputs.

| Metric | Deterministic engine only (`--no-llm`) | Hybrid agent, flash models (first batch run) | Hybrid agent, final prompt (lite model) |
|---|---|---|---|
| Allocation exact match (case level) | 37/37 | 37/37 | 37/37 |
| Unallocated budget exact | 37/37 | 37/37 | 37/37 |
| Funded (ad, scope) pairs P / R / F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Dollar overlap | 1.00 | 1.00 | 1.00 |
| Decision-metric pairs covered | 270/270 | 270/270 | 270/270 |
| primary.value / status / name | 270/270 each | 270/270 each | 270/270 each |
| secondary.value / status / meets_limit | 270/270 each | 270/270 each | 270/270 each |
| Evidence-reference recall / precision | 0.944 / 0.945 | 0.963 / 0.934 | 0.955 / 0.942 |
| Completed-test (analyzed) IDs match | 35/37 | 37/37 | 37/37 |
| Proposed-test presence agrees with gold | 30/37 | 36/37 | 33/37 |
| Test budget feasibility (`fits_budget`) | 0/2 | 2/2 | 1/2 |
| Creative-recommendation presence agrees | 30/37 | 35/37 | 34/37 |

The step-level and field-level accuracy above is the decision-metric field match. Sequence accuracy is
represented by allocation exact match, because the output's ordered structure is the allocation list. The
narrative columns (rationale, findings, creative wording) have no exact answer, so they are reviewed by the
per-case verdicts, the critic and the optional LLM judge. Between the two hybrid columns, the
narrative-presence numbers vary with the model: free-tier quotas forced the later runs onto
`gemini-3.5-flash-lite`. Allocations and metrics are unaffected because they are computed by code.

## 2. Ablations: what each component is worth (allocation level, 37 samples)

`uv run --project code python code/evaluation/baselines.py`

| Variant | Allocation exact | Funded-pair precision | Funded-pair recall |
|---|---|---|---|
| Naive: highest CTR per eligible scope | 6/37 | 0.271 | 0.271 |
| Naive: cheapest cost per outcome per eligible scope (latest reports, no limits) | 6/37 | 0.271 | 0.271 |
| Engine without the secondary-limit check | 8/37 | 0.305 | 0.305 |
| Engine ignoring the `as_of` cutoff | 31/37 | 0.879 | 0.864 |
| **Full deterministic engine** | **37/37** | **1.000** | **1.000** |

"Most clicks" and "cheapest outcome" both fail most cases. The secondary limit, cutoff visibility, ad limits
and caps are what make the plans correct.

The interactive tool-calling agent (`--mode agentic`) is implemented and was exercised on case_01. The planner
called `get_ab_test`, `get_video_segments`, `get_ad_creative` and `get_delivery_reports` before the free-tier
quota (20 requests per model per day) ran out. It could not be measured at 500-case scale, so the submitted run
uses batch mode, and no number is claimed for agentic mode.

## 3. Scored run (500 requests): per-case verdicts

`uv run --project code python code/evaluation/main.py` reviews every row of `output.csv` against the raw
evidence and writes one verdict per case to `evaluation.md`.

- Format: header matches, 500/500 rows, no duplicates or missing IDs, UTF-8, LF line endings, compact
  single-line JSON arrays of objects.
- Verdicts of the submitted run: see the table at the top of `evaluation.md`. The safety-net run with the lite
  model scored 482 PASS, 18 PASS_WITH_WARNINGS and 0 FAIL. Every warning is either a planner constraint that
  changed the allocation from the deterministic baseline (blocks, shared caps, creative-handoff exclusions; each
  is listed with its steps so it can be audited) or a request that mentions a test where the model chose not to
  propose one.

## 4. Custom evaluation cases (synthetic, created for this project)

`uv run --project code python code/tests/test_engine.py`: 17 synthetic cases built on an in-memory dataset,
all passing.

| Case | What it checks |
|---|---|
| zero spend / zero budget | no allocation, unallocated equals budget (0) |
| zero conversions | a confirmed zero is not fundable |
| high CTR but poor outcomes | ranks on cost per qualifying outcome, not clicks |
| strong primary but secondary fails | cheaper ad over the limit is not funded |
| `>=` operator boundary | exactly-at-floor passes (94% vs ≥ 94%) |
| pending and post-cutoff reports | settles-later secondary and reports published after `as_of` are pending |
| zero denominator | secondary is `unavailable`, `meets_limit` null, not fundable |
| ineligible scope, zero cap, peer ad | none receive money, even with the best numbers |
| ad-limit versions | provisional < signed in force; published-after-cutoff and effective-after-deadline ignored; remaining scope room flows to the next ad |
| signed snapshot vs newer dashboard placeholder | the signed count is used |
| budget binding | greedy by efficiency across scopes |
| similar alternatives | deterministic tie-break |
| net value, minimum outcomes, per-ad unit values | objective switches, threshold and value overrides |
| shared cap across ads | joint cap enforced |
| indivisible blocks | picks the block with most projected outcomes, with partial blocks forbidden |
| fixed options with overlap and combined secondary | combined uninstall check, overlapping bundle excluded |
| missing media | reported as not inspected, never described |

## 5. Failures found and improvements made

| # | Failure found (how) | Root cause | Improvement | Measured effect |
|---|---|---|---|---|
| 1 | Free-tier 429s: 20 requests per model per day (first agentic run) | ~8 calls per case cannot cover 500 cases | Batch mode: deterministic tools build per-case dossiers and one structured call covers 6–16 cases grouped by campaign; model-pool rotation on daily quota | 500/500 cases with LLM output, 0 fallbacks |
| 2 | Timestamps rendered as "00:00–03:00" for a 0–3 s segment (sample case_01) | Model converted seconds itself | Dossier pre-formats every window as mm:ss | Windows such as "00:03–00:04" and "00:04–00:07.8" now match the gold style |
| 3 | case_188 creative handoff: the planner excluded the wrong ad | Some ads have a newline-separated list of media (swipe gallery), and the handoff required "exactly one image" | Gallery-aware creative inspection; the actual creative is shown under each long signed requirement | Single in-hand image ad_34 funded; the 8-image gallery ad_33 is excluded |
| 4 | case_500: a spend clearance (a cap) treated as an exclusion | The quote was real but the reasoning was wrong | Independent LLM critic pass on every constraint that changes an allocation | Exclusion dropped; the shared cap is kept |
| 5 | case_440/63/477: block rules ignored or dropped over a quote typo | The model left the block list empty or mistyped a quote | `block_limits` grounded by the limit record itself, plus sibling-quote completion | The correct block is chosen (case_477: $116 ad_12 block, 18 vs 12 projected orders) |
| 6 | case_293: fixed options with overlap and a combined limit | Engine checked each block on its own | `conflicts_with` and a combined projected secondary check | Engine test: Seattle video + Boston text (20 orders at exactly 10%) beats the 17-order bundle |
| 7 | case_426: an ordinary signed clearance treated as an indivisible block | Lite model over-triggered blocks mode | Blocks mode requires indivisibility stated in the request or cited record | Back to a greedy reservation in both markets |
| 8 | case_245: net-value blocks chosen without contribution values | Values lived in signed finance terms; the model omitted them | A net-value block without a unit value is infeasible; prompt points to finance terms; incentive subtracted from per-ad values | Projection uses contribution less incentive less reservation price |
| 9 | Rationale contradicting the executed allocation (17 cases) | The narrative was written before constraints executed | Mismatch detector plus batched narrative-repair pass | 0 rationale/allocation mismatches shipped |
| 10 | case_121: proposed test without a decision rule (evaluator FAIL) | Model omission | Decision rule backfilled from the request's own objective and secondary limit; empty designs dropped | FAIL to PASS |
| 11 | Ungrounded constraints (14–15 per run) | Model cited metric lines or paraphrases | Verbatim-quote grounding against the request, the cited record and the case's signed notes | Rejected and logged in the traces, with no effect on allocations |
