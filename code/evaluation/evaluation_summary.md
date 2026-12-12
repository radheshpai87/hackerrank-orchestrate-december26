# Evaluation summary

All numbers below were measured by running the scripts in this folder; none are estimated. The commands to
reproduce them are listed in `code/README.md`.

## 1. Sample gold comparison (37 public sample requests)

`uv run --project code python code/evaluation/main.py --samples` compares `samples_predictions.csv` with
`dataset/sample_output.csv`. The gold answers are used only for this scoring, never as inference inputs. All hybrid
columns use the same model (`gemini-3.5-flash-lite`, batch size 6), so the difference between the pre-audit and the
final column is the code, not the model. The Nemotron column runs the final code with only the text-reasoning model
swapped (`LLM_PROVIDER=openai_compat`, `nvidia/nemotron-3.5-super-vl-120b-a12b`).

| Metric | Deterministic only (`--no-llm`) | Hybrid, pre-audit | **Hybrid, final (submitted config)** | Final code on Nemotron Super |
|---|---|---|---|---|
| Allocation exact match (case level) | 37/37 | 37/37 | **37/37** | 37/37 |
| Unallocated budget exact | 37/37 | 37/37 | **37/37** | 37/37 |
| Funded (ad, scope) pairs P / R / F1, dollar overlap | 1.00 | 1.00 | **1.00** | 1.00 |
| Decision-metric fields (8 checks x 270 pairs) | 270/270 each | 270/270 each | **270/270 each** | 270/270 each |
| Evidence-ref recall / precision | 0.944 / 0.994 | 0.955 / 0.942 | **0.969 / 0.976** | 0.976 / 0.907 |
| Evidence-ref F1 | 0.969 | 0.949 | **0.973** | 0.940 |
| Delivery-ref recall / ad-ref recall | 0.73 / 0.00 | 0.77 / 0.00 | **0.85 / 0.53** | 0.92 / 0.47 |
| Completed-test (analyzed) IDs match | 35/37 | 37/37 | **37/37** | 37/37 |
| Proposed-test presence agrees with gold | 30/37 | 33/37 | **37/37** | 37/37 |
| Test budget feasibility (`fits_budget`) | 0/2 | 1/2 | **2/2** | 2/2 |
| Optional test fields (cost, balance, fits) agree | 35/37 | 34/37 | **37/37** | 37/37 |
| Analyzed tests carrying a decision rule (format) | 0 | 2 | **0** | 0 |
| Creative-recommendation presence / ad ids agree | 30/37 / 30/37 | 34/37 / 33/37 | **36/37 / 35/37** | 36/37 / 33/37 |
| Per-case verdicts | n/a | 37 PASS | **37 PASS** | 31 PASS, 5 warn, 1 FAIL |
| Cases without LLM output (fallback) | 37 | 0 | **0** | 5 |

Field and step accuracy are the decision-metric field matches; sequence accuracy is the allocation exact match
(the allocation list is the ordered structure of the output). Caveat: the sample gold was also the development set,
so the narrative-column gains are not a held-out estimate. The scored-set checks in section 3 are gold-free.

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

## 3. Scored run (500 requests): per-case verdicts and gold-free defect counts

`uv run --project code python code/evaluation/main.py` reviews every row of `output.csv` against the raw
evidence and writes one verdict per case to `evaluation.md`.

- Format: header matches, 500/500 rows, no duplicates or missing IDs, UTF-8, LF line endings, compact
  single-line JSON arrays of objects.
- Final run: **448 PASS, 52 PASS_WITH_WARNINGS, 0 FAIL**. Every warning is the informational note "allocation
  differs from the deterministic baseline (planner constraint applied)": a block, handoff, shared-cap or bound
  constraint changed the money, and each one is listed with its grounded quote and steps so it can be audited.
- Reproducibility: replaying the final run from the LLM cache regenerates `output.csv` byte for byte.

Defect classes from the adversarial audit, counted on the same 500 rows before and after (no gold needed):

| Defect class (scored output) | Pre-audit submission | Final |
|---|---|---|
| Request asks for a test, no proposed comparison | 52 | 3 (conditional asks declined with a logged reason) |
| Cost fields with no stated test price | 12 | 0 |
| `fits_deadline` with no date stated for the result | 21 | 0 |
| Deliberation text ("Wait, ...") in client-facing fields | 1 | 0 |
| Rows citing the campaign id (never cited in the gold) | 500 | 0 |
| Analyzed tests carrying a decision rule | 75 | 0 |
| Rows with a proposed test / with a creative recommendation | 72 / 128 | 131 / 191 |
| Ad ids cited as evidence | 1 | 221 |
| Hand-computed fixed-booking cases correct (case_59, case_63, case_293) | 0/3 | 3/3 |

Hand computations (from each request's own stated rule): case_63 books the $131 ad_28 block (floor(131/414.16 x 48)
= 15 households vs 9 for the $62 ad_29 block); case_59 books ad_101 for $135 (21 orders x ($9.20 - $0.55) - $135 =
+$46.65 vs +$26.00); case_293 books Seattle video $60 + Boston text $60 (20 orders, 4/40 = 10% uninstalls, at the
limit) over the 17-order bundle. The pre-audit output prorated case_63 and case_293 greedily and left case_59 unfunded.

## 4. Custom evaluation cases (synthetic, created for this project)

`uv run --project code python code/tests/test_engine.py`: 22 synthetic cases built on an in-memory dataset,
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
| net-value booking blocks | the positive-net block is booked; when every block loses money the budget is held |
| question-target resolution | "the install leader" resolves to the funnel leader by code; foreign ids are dropped |
| test-field contract guards | cost fields only with stated prices, `fits_deadline` only with a stated date, analyzed tests carry no rule |
| completeness critic | a requested test with no proposal is flagged, and so is deliberation text |
| request-stated worst-case bound | a pending result bounded at 2/100 passes a 2% limit and wins; 3/100 does not |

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
| 12 | Audit: 52 scored requests asked for a test but got none | Lite model omitted parts of multi-part requests | Model-declared `request_asks` checklist, deterministic completeness critic, one bounded completion pass | 52 to 3; samples proposed-test presence 33 to 37/37 |
| 13 | Audit: campaign id cited on all 500 rows, trap deliveries missed | Default refs added the brief id; the model rarely cited singled-out deliveries | Brief named in the request ref; per-scope leader table; LLM classifies the phrase, code resolves the id | Sample ref F1 0.949 to 0.973; delivery recall 0.77 to 0.85 |
| 14 | Audit: case_63/293/442 prorated, case_59 family unfunded | `conflicts_with` dropped in `to_plan`; blocks declared but not listed; net-value blocks with no positive-net check | Pass-through fix, focused block re-plan, seeding from signed booking quotes, booking-only block limits, projected numbers grounded in the quote, positive-net requirement | 0/3 to 3/3 hand-checked cases |
| 15 | Audit: handoff exclusions flipped between runs (case_171, case_188) | One batched call judged many ads at once | Focused compliance check with per-ad evidence; a second opinion must agree before an all-reject hold | case_171 and case_188 book the compliant ad; 3 over-strict holds reversed, 3 genuine holds kept |
| 16 | Audit: cost/deadline fields without prices/dates; decision rules on analyzed tests | Model over-filled optional fields | Contract guards from the JSON field guide | 12/21/75 to 0/0/0 |
| 17 | Replays not byte-identical | Repair/completion chunks followed thread completion order | Chunk by sorted case id | Replay of the final run is byte-identical |
| 18 | Usage report credited cache hits to the current pool model | Attribution used the requested model | Cache hits credited to the model that produced the answer | Correct per-model table |
| 19 | Nemotron trial: invalid JSON and dropped cases | No schema-constrained decoding; long reasoning | `json_schema` response format, thinking cap, unparseable answers never cached | Ran, but lower ref precision and 5 dropped cases, so the submission stays on Gemini |

