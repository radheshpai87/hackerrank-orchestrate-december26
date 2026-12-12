# Token usage and cost report

Source: `code/traces/scored/_run_summary.json`, written by the final full-dataset run that produced the
submitted `output.csv` (500 requests, mode `batch`, 6 cases per batched call, wall time 3.4 s).

Provider: **Google Gemini API** (`google-genai` SDK). All calls used a free-tier key with per-model daily request quotas,
so the run rotated through a pool of Gemini models (see `GEMINI_MODEL_POOL` in `code/agent/llm.py`). The **billed** cost
was **$0**. The *estimated* cost below applies list prices for these models (USD per 1M input/output tokens,
configurable in `code/agent/llm.py`) to show what the same run would cost on a paid tier.

## Final run: per-model breakdown

| Provider | Model | Calls | of which cache hits | Input tokens | Output tokens | Total tokens | Est. cost (USD) |
|---|---|---|---|---|---|---|---|
| Google | `gemini-3.1-flash-lite` | 88 | 88 | 440,338 | 50,995 | 491,333 | 0.0644 |
| Google | `gemini-3.5-flash-lite` | 118 | 118 | 1,269,971 | 270,706 | 1,540,677 | 0.2353 |
| **Overall** | | **206** | | **1,710,309** | **321,701** | **2,032,010** | **0.2997** |

## Per-request averages (final run)

- Requests in the run: **500**
- Model calls: 206 in total, **0.412 per request** (each batched call covers several requests)
- Total tokens: 2,032,010; **average 4,064 tokens per request** (3,421 input + 643 output)
- Estimated cost: **$0.2997 total, $0.00060 per request** (billed: $0, free tier)
- Requests that fell back to the deterministic plan because no LLM output was available: 0

## One-time creative inspection (vision), reused by the run

The 88 media files (60 images, 28 videos) were inspected once with the vision model. The results are cached in
`code/.cache/creatives/` and read by every run without further calls. This cost is not part of the per-request
numbers above; it is listed separately for completeness.

| Model | Calls | Input tokens | Output tokens | Est. cost (USD) |
|---|---|---|---|---|
| `gemini-3.6-flash` | 14 | 98,872 | 54,758 | 0.2137 |
| `gemini-3.8-flash` | 17 | 22,325 | 18,343 | 0.0662 |
| **Total** | **31** | **121,197** | **73,101** | **0.2799** |

Including the vision preprocessing, the overall total is 2,226,308 tokens, with an estimated $0.5796 ($0.00116 per request).

## Notes

- Token counts come from the API's `usage_metadata`. Output tokens include the model's thinking tokens where reported.
- Cache hits replay a stored response and cost nothing; they are counted as calls with their original token counts so
  that totals reflect the work behind the submitted output.
- Per-request token figures in the traces (`code/traces/scored/<case>.json`) apportion each batched call evenly across
  the requests in its batch.
