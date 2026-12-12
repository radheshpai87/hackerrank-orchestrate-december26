# AI interview prep: "Are the Campaigns Working?" (Orchestrate, December 2026)

Everything here describes the solution actually built in `code/`. Numbers come from runs of the evaluator.

## 60-second explanation

For each of the 500 client requests, the agent decides which client ads to fund, in which scopes (market ×
audience × placement), and how many dollars each one gets. It also reports the supporting metrics, analyses
completed A/B tests, proposes follow-up tests and creative edits, and cites the records it used. It is a hybrid
system. Deterministic code reconstructs what was knowable at the `as_of` cutoff: hidden later reports, signed
reconciliations over dashboard placeholders, pending results, eligibility, scope caps and the ad limit in force.
It computes cost per outcome or net value and the pooled secondary rate, and it allocates the budget with an
exact greedy LP solution. A Gemini model reads each request's free-text rules and the inspected creatives (images
and videos analysed by a vision model). It turns them into typed constraints (closed markets, creative-handoff
exclusions, shared caps, per-ad contribution values, minimum outcomes, indivisible booking blocks) and writes the
analysis. Every LLM constraint has to quote its source verbatim. A separate critic call re-checks any constraint
that changes the money, and the optimizer, not the LLM, produces the dollars. On the 37 public samples the
system matches 37/37 allocations exactly and 270/270 metric fields. Naive "most clicks" or "cheapest outcome"
baselines get 6/37.

## Architecture in detail

1. **Data layer** (`agent/data.py`): read-only, in-memory index of the 8 SQLite tables, the request CSVs and
   the 30 briefs.
2. **Evidence engine** (`agent/analysis.py`), per case:
   - A record counts only if `reported_on <= as_of`. A secondary report with a null numerator and `settles_on`
     is *pending*; a zero denominator is *unavailable*.
   - Outcome snapshot precedence: signed/final/reconciled > neutral > placeholder/open review/operational
     export. Among equals, the latest visible one wins.
   - Ad limits: visible at the cutoff and effective by the decision deadline; the latest effective one wins
     (provisional < signed < revised, and later "next window" limits are ignored).
   - Each (scope, ad) pair pools its visible deliveries into spend, outcomes, cost per outcome, net value per
     dollar or outcomes per dollar, the pooled secondary rate and `meets_limit`, plus a fundability reason.
3. **Optimizer** (`agent/optimizer.py`): greedy fill by efficiency under the budget, scope caps, ad limits and
   shared caps, in whole dollars. With one budget row and nested caps this is the LP optimum. `blocks` mode
   enumerates indivisible options with `conflicts_with` and a combined projected secondary check.
   `validate_allocation` is an independent hard-constraint checker.
4. **Creative vision** (`agent/creative.py`): Gemini inspects all 88 media files (60 images and 28 videos sent
   inline) and returns structured JSON: product presentation, verbatim on-screen text, offer/CTA, notable
   details, and a timestamped timeline for videos. Galleries (several paths in one ad) are handled. Results
   are cached by content hash.
5. **LLM reasoning, batch mode (submitted run)** (`agent/batch_agent.py`): the tools run up front and build a
   dossier per case containing candidates, limits with status and reason text, snapshots, A/B arms, video
   segments in mm:ss, referenced deliveries and the baseline allocation. A campaign block holds the brief and
   the inspected creatives. One structured call per batch returns, for each case, the constraints (each with
   `source_id` and a verbatim `quote`) and the narrative.
6. **Critic layer**:
   - verbatim-quote grounding check;
   - independent LLM critic, run only when the grounded constraints would change the allocation;
   - deterministic validator, which reverts the case to the baseline on any violation;
   - a check that the LLM's expected allocation equals the executed one, followed by a batched narrative repair;
   - citation cleaning (unknown IDs and post-cutoff records are dropped);
   - recomputation of test budget fields.
7. **Agentic mode** (`agent/planner.py`, `pipeline.py`): a per-case Gemini function-calling loop (8 tools,
   `simulate_plan`, `submit_plan`), then a composer and an LLM critic with one bounded revision. Implemented
   and exercised, but the free-tier quota rules it out for the full run.
8. **Evaluator** (`evaluation/main.py`, `baselines.py`, `usage.py`) and **tests** (`tests/test_engine.py`).

## Why agentic AI and not only deterministic code?

The tables cannot express many of the deciding facts. Requests say things like "Require at least 9 confirmed
outcomes", "The shared cap covers ad_85 and ad_86… effective on 2026-11-16 is $120", or "Book at most one
complete block… No partial blocks". Signed handoffs say "The still must visibly show a light upper and
contrasting Swoosh" or "requires the offer explanation in Telugu body copy". Deciding whether an ad complies
means *looking at the image* and reading the copy. Writing the analysis (what an A/B test isolated, what to
test next, which timestamp to cite) is language work too. Arithmetic, cutoff visibility and caps are where
LLMs make silent mistakes, so code owns those. The split is: the LLM reads and judges, the code computes and
enforces.

## How the tools retrieve evidence

`get_delivery_reports` returns every outcome, funnel and secondary report with its cutoff visibility and
measurement definition. `get_ad_creative` returns the copy, CTA and the vision inspection. `get_ab_test` returns
arms with their assignment, changed and held-fixed notes and per-arm results. `get_video_segments` returns
retention and CTA clicks per 100 playbacks per window. `get_peer_context` covers competitor ads, which are
benchmark only. `calculate` is safe AST arithmetic. `simulate_plan` runs the optimizer under proposed
constraints. In batch mode the same functions build the dossier deterministically. Deliveries named in a
question (such as "Use delivery_2078 as the reference extract") are fetched automatically.

## Multimodal creative analysis

Images go to Gemini as bytes; videos (each under 4 MB) go inline, so the model sees the frames and hears the
audio, and ffprobe supplies the exact duration. The prompt asks for verbatim on-screen text and a timeline with
second marks. To save requests, several media files are batched per call (8 images or 3 videos). The 88 files
took 14 batched calls plus 17 earlier single calls. Missing or text-only media is reported as
`inspected: false`. Example: the Nike handoff approves only the white shoe. Vision reported "white Nike Air
Monarch with navy accents" for one still and "all-black" for the other, which decides which ad can be funded.
Another example: the 8-image DailyObjects gallery against "accepts exactly one image".

## Budget allocation and constraint enforcement

The candidates are fundable (scope, ad) pairs: eligible scope, positive cap, client ad, confirmed outcomes > 0,
confirmed secondary within the limit, positive net value where relevant, plus any grounded planner rules. They
are sorted by efficiency (−cost per outcome, net value per dollar, or outcomes per dollar). Each one gets
min(budget left, scope cap room, ad limit, shared-cap room), floored to whole dollars, and the binding
constraint is logged. Whatever cannot be supported stays unallocated. That matches the gold plans, which
commonly leave $15–$112 unspent. In blocks mode, every subset up to `max_blocks` is enumerated. A subset is
skipped if it overlaps, exceeds the budget, a cap or an ad limit, or fails the secondary limit (combined when
projections are given). The best subset by projected outcomes, net value or cost per outcome wins.

## Incomplete data and uncertainty

- Pending results (settling after the cutoff) are never funded. The rationale states when they land and
  whether they could matter (for example, "arrives Jun 8, after the Jun 7 deadline").
- A zero denominator is *unavailable* with `meets_limit: null`. A measured zero stays `0`; a pending value is
  `null`.
- Small samples: the agent does not extrapolate beyond the signed caps. It reports counts behind each rate,
  such as "1 of 25", and stress-tests ("one more return would be 12.5%") when asked.
- Comparisons credit a specific element only when the test isolated it. Otherwise a follow-up test that varies
  one element is proposed.
- Peer ads are benchmarks only and are flagged as non-comparable when the goal, audience or window differ.

## How hallucinations are reduced

The LLM never produces dollars or metrics; code does. Each constraint must quote verbatim the request or the
record it cites, and that is checked in code. An independent critic reviews every constraint that changes the
allocation; it dropped a "cap as exclusion" error in case_500. Citations to unknown IDs or post-cutoff records
are removed. The rationale is replaced if it disagrees with the executed allocation. Vision results are
structured and cached, and text-only media is never described. Dataset text is treated as data, never as
instructions.

## How evaluation works

1. Sample gold comparison: allocation exact match, unallocated, pair P/R/F1, dollar overlap, field-level
   metrics, reference recall/precision, analyzed-test IDs, proposed-test presence, `fits_budget`, creative
   presence.
2. Per-case verdicts for all 500 scored cases (in `evaluation.md`):
   - Evidence: request and brief cited, nothing post-cutoff, scopes belong to the case.
   - Reasoning: secondary rates recomputed from raw SQL independently of the agent's module; tests exist and
     are visible, designs are complete, costs are consistent.
   - Decision: budget reconciles, eligibility, client ads only, caps, funded pairs confirmed and within the
     limit.
   - Warnings for planner changes and fallbacks.
3. Ablations (`baselines.py`).
4. 17 synthetic edge-case tests.
5. An optional LLM judge.

## Actual results

- Samples: allocation 37/37, unallocated 37/37, metric fields 270/270, evidence-reference recall about 0.95,
  analyzed-test IDs 37/37.
- Ablations: naive CTR 6/37, naive CPA 6/37, no secondary check 8/37, no cutoff 31/37, full engine 37/37.
- Scored run (lite-model safety net): 482 PASS, 18 PASS_WITH_WARNINGS, 0 FAIL, 0 fallbacks.
- Cost: free tier, billed $0. At list prices the estimate is about $0.17 for the whole run, or about $0.45
  including vision (see `usage_report.md`).

## Engineering trade-offs

- Batch mode against the per-case tool loop: chosen for the free-tier request quotas (about 20 per model per
  day). It is cheaper (about 2.2k tokens per request), but retrieval is "everything relevant up front" rather
  than chosen turn by turn.
- Greedy LP against a general solver: exact for this constraint structure, auditable, and free of
  dependencies.
- Historical average as the marginal estimate: simple and consistent with the gold plans, and capped at the
  signed limits.
- Caching makes reruns reproducible and free. The cost is that a prompt change invalidates the cache.

## Known limitations

- No diminishing-returns model beyond the caps; it relies on the caps.
- Mixed models across batches because of quota rotation, so quality varies by model (lite against flash).
- Narrative quality on the lite model varies; for example, proposed-test presence dropped from 36/37 to
  33/37 on the samples.
- Agentic mode was not measured at scale.

## Future improvements

- A paid quota, to run agentic mode or smaller batches with the strongest model, and a self-consistency vote on
  constraints.
- Learned or Bayesian uncertainty intervals (for example Wilson intervals on the secondary rate) that are shown
  in the output.
- A deterministic parser for common test-pricing notes, to cross-check LLM cost fields.
- Response-curve modelling once deliveries at several spend levels exist.

## Likely interview questions with answers

1. **What does the agent output per request?** Eight columns: allocations (ad, scope, USD), the unallocated
   amount, decision metrics for every pair in eligible scopes, creative recommendations, comparisons
   (analyzed or proposed), evidence references and a rationale.
2. **Where does the LLM sit in the pipeline?** After deterministic evidence retrieval and before the
   optimizer. It turns free-text rules and creative checks into typed constraints and writes the analysis;
   the optimizer computes the dollars.
3. **How do you respect the `as_of` cutoff?** Every report, limit, A/B result and segment carries
   `reported_on`. Anything later is invisible, or pending if it settles later. A unit test covers this.
4. **A delivery has three outcome counts. Which do you use?** The latest visible signed or final
   reconciliation, before placeholders, open reviews or dashboard exports. In case_440 the signed review was
   published after the cutoff, so the earlier count applied.
5. **How are ad limits versioned?** Only those visible by `as_of` and effective by the decision deadline
   count, and the latest effective one wins. "Next allocation window" limits effective after the deadline are
   ignored.
6. **Why greedy and not an LP solver?** One budget constraint with nested per-scope and per-pair caps is a
   fractional knapsack, so the greedy fill by efficiency is optimal and fully auditable.
7. **Why not spend the whole budget?** Only options with confirmed outcomes and a passing secondary limit can
   take money, up to the signed caps. The rest stays unallocated and the rationale says why.
8. **How do you handle `>=` limits and exact boundaries?** Operator-aware comparison with an epsilon: 47/50 =
   94% meets ≥ 94% (sample case_25).
9. **How do you compute the secondary rate when a pair has several deliveries?** Pool the numerators and
   denominators; never average percentages.
10. **How do you pick between two ads tied on cost per outcome?** A deterministic tie-break by ID, unless a
    signed requirement or the creative decides it. In case_188 the gallery against single-image handoff
    decided.
11. **What does the vision model contribute?** Facts that decide eligibility (shoe colour, single image or
    gallery, language of the copy, whether the trim is visible) and citable details such as timestamps.
12. **How do you stop the LLM inventing rules?** Verbatim-quote grounding, an independent critic on
    allocation-changing constraints, a deterministic validator, and a fallback to the verified baseline.
13. **Give an example the critic caught.** case_500: the model excluded ad_139 by quoting "Current signed
    spend clearance for this placement" as if it were a ban. The critic dropped it and kept the real $130
    shared cap.
14. **How are indivisible blocks handled?** Blocks mode projects floor(quote / historical spend × historical
    outcomes) per option, checks caps and the secondary limit, and picks the best feasible subset. case_477
    chose the $116 ad_12 block: 18 projected orders against 12.
15. **What about overlapping fixed options with a combined uninstall limit?** `conflicts_with` blocks
    overlapping buys; the combined projected uninstalls/installs must meet the limit. The case_293 logic is in
    a unit test: two standalone buys at exactly 10% beat a bundle.
16. **How is net value computed?** Outcomes × (unit value − per-order incentive) − spend. Per-ad values from
    the request or signed finance terms override the default. Ranking is by net value per dollar.
17. **How do you treat completed A/B tests?** Each arm's own deliveries give spend, outcomes, cost per outcome
    and the secondary rate. The finding reports both arms and which met the limit, and credits a single
    element only if the test isolated it.
18. **When do you propose a test?** When the request asks, when a completed test changed several elements, or
    when evidence is insufficient. The design has one varied element, held-fixed factors, and a decision rule
    on both metrics. Costs are checked against the post-rollout balance.
19. **How is test feasibility calculated?** `estimated_cost_usd` is both arms plus one-time fees;
    `available_for_test_usd` is the unallocated balance; `fits_budget` is recomputed in code. `fits_deadline`
    appears only if the request gives a result date.
20. **What's in an evidence reference?** A real source ID (request, brief, scope, report, limit, A/B test,
    segment, delivery or ad) and the claim it supports. Unknown or post-cutoff IDs are dropped automatically.
21. **How did you evaluate without scored labels?** Gold comparison on the 37 samples, independent per-case
    checks on all 500 cases (raw-SQL recomputation and constraint checks), ablations, and synthetic tests.
22. **What did the ablations show?** Naive CTR or CPA got 6/37; dropping the secondary check gave 8/37;
    ignoring the cutoff gave 31/37; the full engine got 37/37. Each rule matters.
23. **What failed during development and how did you fix it?** Free-tier quota (batch mode and pool rotation),
    timestamp formatting (mm:ss in the dossier), gallery media (gallery-aware vision), cap-as-exclusion
    (critic), dropped blocks over a typo (record grounding and sibling completion), the combined secondary
    (engine support), spurious blocks (indivisibility guard), and rationale mismatch (repair pass).
24. **How much did it cost?** On the free tier, $0 billed. At list prices about $0.17 for the 500-case run
    (about 2.2k tokens per request), plus about $0.28 one-time vision. Details are in `usage_report.md`.
25. **Is it reproducible?** The deterministic engine is fully reproducible. LLM calls use temperature 0 and a
    content-keyed disk cache, so reruns replay identical outputs. Without the cache, wording and occasionally
    constraints can vary, but they are always validated.
26. **How do you handle prompt injection in dataset text?** All dataset text is passed as data. The system
    prompts state it is never instructions, and no tool executes text from the data.
27. **Why group cases by campaign in batches?** They share the brief and creative catalog, which saves tokens
    and requests and gives consistent creative judgements across related cases.
28. **What would you change with a paid quota?** Agentic mode, or batches of 2–4 on the strongest model, plus
    self-consistency on constraints, and measuring the agentic mode against batch mode.
29. **What are the limits of using historical averages?** They ignore diminishing returns and audience
    saturation. The mitigation is never to exceed signed caps and to report counts, not just rates.
30. **How do you know the decision metrics are right?** They match the gold on 270/270 fields, and the
    evaluator independently recomputes the secondary rates from raw SQL for every funded pair in all 500 cases.
31. **Why does the output list metrics for unfunded pairs?** The client sees why alternatives lost: failed
    limit, pending report or zero cap. This matches the gold structure (all pairs in eligible scopes).
32. **What happens if the LLM is unavailable?** The case falls back to the verified deterministic plan with a
    templated rationale, and the fallback is recorded in the trace and the run summary. The final run had 0
    fallbacks.
33. **How do peers factor in?** Only as benchmarks or creative ideas, and only when goal, audience and window
    are comparable. Peer ads are never fundable.

## Audit round (Dec 13): what an adversarial review found and what changed

34. **What did your own adversarial audit find?** Seven defect classes, ranked by score impact: (1) wrong
    allocations in fixed/indivisible booking requests (a dropped `conflicts_with` field, blocks declared but not
    listed, net-value blocks booked at a loss); (2) unstable creative-handoff exclusions; (3) requests asking for a
    test with no proposed test (52 rows); (4) evidence refs citing the campaign id on every row (never in the gold)
    and missing the deliveries the question singles out; (5) cost/deadline fields with no stated price/date;
    (6) decision rules on analyzed tests; (7) deliberation text ("Wait, ...") leaking into output.
35. **How did you fix "the model forgot part of the request"?** The model must emit a checklist of asks
    (`request_asks`). A deterministic completeness critic compares it with the composed row (plus a lexical backstop)
    and one bounded, batched completion call fills only the gaps. The model may decline a conditional ask with a
    logged reason. Asks-without-test dropped from 52 to 1.
36. **How do you resolve "the volume leader" or "the install leader in each market"?** Hybrid: the LLM classifies the
    phrase as a role (leader/pending/id), a metric and scopes; code looks the delivery up in a per-scope leader table.
    The model never types the id. Delivery-ref recall on samples rose from 0.77 to 0.85.
37. **Why a separate compliance check for creative handoffs?** Run-to-run the batch call flipped exclusions on the
    same case. A focused call that quotes the requirement and judges every candidate ad with evidence is more
    stable; when it rejects every ad, a second opinion on a different model must agree before anything is
    excluded. That turned three over-strict holds back into bookings while keeping three genuine holds.
38. **How do you know a projected count in a block is not hallucinated?** Every projected number must appear in the
    quoted request/record (or be the sum of two numbers in the block's own quote); otherwise the engine projects it
    from historical spend and outcomes.
39. **What did the controlled comparison show?** Same lite model, same 37 samples: allocations 37/37 and metric
    fields 270/270 unchanged; evidence-ref F1 0.949 -> 0.973; proposed-test presence 33 -> 37/37; optional test
    fields 34 -> 37/37. On the 500 scored rows all three hand-computed booking cases went from wrong to right.
40. **What is the honest caveat?** The sample gold was the development set, so sample gains are not a held-out
    estimate. Scored-set allocation changes from planner constraints (blocks, handoffs) cannot be checked against
    gold; each is listed with its evidence in the traces and flagged in `evaluation.md` for audit.
