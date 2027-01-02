# Agent Observability — production observability for an AI support agent

[![CI](https://github.com/dwvu0812/agent-observability/actions/workflows/ci.yml/badge.svg)](https://github.com/dwvu0812/agent-observability/actions/workflows/ci.yml)

**246 tests** in `tests/` - run with `pytest -q`, the CI gate.

> "The eval says 32/34, but production is blind: which question costs
> how much, which one is slow, which one broke after the last prompt
> change — and how would we even know?"

That is the gap this repo closes. It is a support chatbot for Cotopaxi
(a real outdoor-gear brand on Shopify) **with the observability layer
a production agent needs**: every request is traced, every token and
cent is accounted for, every prompt change is versioned and measured
against the eval set, and drift is flagged instead of discovered by
customers.

## What is new here vs the sibling repos

The agent core is **adapted from
[shopify-support-agent](https://github.com/dwvu0812/shopify-support-agent)**
(same hybrid Chroma + BM25 retrieval with RRF fusion, same
deterministic order lookup, same relevance threshold) on the same real
Cotopaxi data — the agent itself is not the new work. The new work is
everything around it:

| Capability | This repo | Sibling repos |
|---|---|---|
| Per-request trace (retrieve / LLM / tool / guardrail spans) | ✅ every `/chat` request | ❌ none |
| Token + cost + latency per request, p50/p95 | ✅ `GET /metrics` | ❌ none |
| Dashboard with trace drill-down + eval over time | ✅ `GET /dashboard` | ❌ none |
| Trace-based alerting (p95 latency / p95 TTFT / avg cost / error-rate / refusal-rate thresholds) | ✅ `GET /alerts` | ❌ none |
| Eval-as-dataset with run history | ✅ 34 cases, stored runs | script only, no history |
| LLM-as-judge for open-ended questions | ✅ `--judge` | ❌ none |
| Drift detection (prompt change → score change) | ✅ `scripts/drift.py` | ❌ none |
| Prompt registry / versioning | ✅ v1 + v2 ablation | ❌ none |
| Langfuse-compatible export (JSONL + SDK) | ✅ no account needed | ❌ none |
| Trace retention (age / row cap, opt-in) | ✅ `TRACE_RETENTION_DAYS` / `TRACE_MAX_TRACES` | ❌ none |

## Live demo

```bash
git clone <this-repo>
cd agent-observability
pip install -r requirements.txt
cp .env.example .env        # add ONE key: GEMINI_API_KEY (free) or OPENAI_API_KEY
python ingest.py            # index docs/ into Chroma (needs the key)
uvicorn main:app --reload
```

Then try it:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/dashboard        # HTML dashboard
curl http://127.0.0.1:8000/metrics          # JSON aggregates
curl http://127.0.0.1:8000/alerts           # threshold checks + flagged traces
curl http://127.0.0.1:8000/traces           # recent traces with spans
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is my order #1002?"}'
```

Multi-turn: `POST /chat` accepts an optional `history` (≤10
`{"role": "user"|"assistant", "content": ...}` turns). A follow-up
that names no product ("How much is it?") resolves its referent from
the most recent user turn for retrieval and catalog matching, and
the history reaches the prompt labelled context-only — never a
source of prices or policies. Order lookup stays
current-question-only (an order id is never guessed from history),
and the `retrieve`/`llm` spans record `history_turns` so a trace
shows when history drove the match. Single-turn requests are
unchanged.

Every `/chat` response carries its `trace_id`, `prompt_version`,
`tokens_in` / `tokens_out`, `cost_usd` and `latency_ms` — fetch the
full trace at `GET /traces/{trace_id}`. A decline is structured, not
text to parse: `refused: true` (below-threshold retrieval, or the
LLM's exact refusal sentence) with no citations or products, and the
trace status is `refused` so `/metrics` never counts it as a success.

Docker:

```bash
docker compose up --build
```

## What it does

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness, always cheap, no dependency checked. |
| `GET /ready` | Readiness: `status` is `ok` only when an LLM is configured AND retrieval is available; either half missing reports `degraded` (HTTP 200). |
| `POST /chat {"question": "...", "prompt_version": "v1"}` | Answers in English. Returns `answer`, `citations`, `model`, `retrieved`, plus `order` / `products` when relevant — and `trace_id`, `prompt_version`, `tokens_in/out`, `cost_usd`, `latency_ms`. |
| `POST /chat/stream` | Same body as `/chat`, Server-Sent Events: `token` events (`{"text": ...}`) as the LLM generates, then one `done` event with the full `/chat` response plus `ttft_ms` (time to first visible token, also on the `llm` span with `streamed` / `stream_chunks`). Order lookup and refusals emit only `done` — a refusal is held back until the structured event, never streamed as answer text. Failures after the stream opens arrive as an `error` event. Shares the `/chat` rate limit. |
| `GET /orders/{order_id}` | One order by id (`1001` or the display form `#1001`, padded/leading zeros ok), public view only: status, items, tracking, carrier, dates — no customer name or order total, since sequential ids are walkable and ownership is not verified (the `/chat` order field uses the same view). 404 when unknown; non-numeric or overlong ids 422 naming `order_id` instead of a misleading 404. |
| `GET /products` | The catalog: name, price, availability (`in_stock`), variants. |
| `GET /traces` | Most recent traces (newest first), each with its spans. `?status=error`, `?model=<id>`, `?prompt_version=v2` filter by exact match (AND-combined, applied before `limit`, echoed back as `filters`) so "the last 20 errors" is one call; an unknown `status` 422s instead of returning an empty list that looks like "no errors stored". Requires `X-Admin-Token` when `ADMIN_TOKEN` is set (traces carry the question and answer verbatim). |
| `GET /traces/{trace_id}` | One trace with all its spans. 404 when unknown. Requires `X-Admin-Token` when `ADMIN_TOKEN` is set (auth checked before existence, so ids cannot be probed). |
| `GET /metrics` | Aggregate token / cost / latency (p50/p95), counts by model / prompt version / status, streaming `ttft_ms` aggregate (`count`/`p50`/`p95`/`min`/`max` over streamed traces only — `count` is the sample size, so a p95 over 3 streams cannot masquerade as one over 3,000), per-model and per-prompt-version `breakdowns` (requests, refusal/error rate, tokens, total + avg cost, p50/p95 latency and TTFT — so a prompt change can be compared on cost vs refusals, not just counted), plus latest eval runs. `?window_hours=24` scopes every aggregate to the trailing window (response echoes `window_hours`/`window_start`); omitted = all stored traces. Requires `X-Admin-Token` when `ADMIN_TOKEN` is set (traffic volume and token spend are operator data). |
| `GET /alerts` | Aggregate p95-latency, p95-TTFT (streamed traces only), avg-cost/request, error-rate, and refusal-rate checks against thresholds (env defaults `ALERT_P95_LATENCY_MS=5000`, `ALERT_P95_TTFT_MS=2000`, `ALERT_AVG_COST_USD_PER_REQUEST=0.01`, `ALERT_ERROR_RATE=0.05`, `ALERT_REFUSAL_RATE=0.30`, `ALERT_MIN_SAMPLES=20`, overridable per call; rate checks cannot breach below the sample floor, and neither can the TTFT check -- its floor counts streamed traces only, so a p95 over 3 streams reports `evaluated: false` instead of paging), plus individual traces over a threshold or in error, worst first (flagged traces carry `ttft_ms` and reason `ttft` when the first token was slow). `?window_hours=24` scopes every check (and the sample floors) to the trailing window, so a fixed incident stops breaching once it ages out instead of waiting for retention to prune it. Requires `X-Admin-Token` when `ADMIN_TOKEN` is set (`flagged_traces` carry the customer's question verbatim). |
| `GET /dashboard` | Server-rendered HTML: totals, p50/p95, cost/request, eval score over time, recent traces with span drill-down. No build step, no JS framework.  Every stored trace/eval field is HTML-escaped before interpolation — traces carry client-supplied values verbatim (e.g. `prompt_version` as-requested), so the dashboard must not turn them into stored XSS. Requires `X-Admin-Token` when `ADMIN_TOKEN` is set. |
| `GET /export/traces` | Stored traces as JSONL in Langfuse ingestion-API format (one event per line). Same `status`/`model`/`prompt_version` filters as `GET /traces` (AND-combined, before `limit`, echoed as `filters`), so an incident export contains exactly the drilled-down set instead of the newest traces of any kind. Requires `X-Admin-Token` when `ADMIN_TOKEN` is set. |
| `GET /prompts` | The versioned prompt registry. |
| `POST /admin/docs` | Upload or replace a knowledge-base doc and re-index it. Requires `X-Admin-Token` (constant-time compare) when `ADMIN_TOKEN` is set. |

Example `/chat` response (RAG question):

```json
{
  "answer": "Free economy shipping on orders over $99.",
  "citations": [{ "source": "docs/shipping.md", "chunk": 2, "text": "..." }],
  "model": "gemini-3.5-flash-lite",
  "retrieved": true,
  "refused": false,
  "trace_id": "9f2c…",
  "prompt_version": "v1",
  "tokens_in": 812,
  "tokens_out": 18,
  "tokens_estimated": false,
  "cost_usd": 0.000289,
  "latency_ms": 2140.5
}
```

## How it works

```
customer question ──► order id? ──yes──► tool_call span ──► order data (deterministic, no LLM)
                      └─no──► retrieve span (vector top-10 + BM25 top-10, RRF k=60)
                              ──► guardrail span (best BM25 < 3.0 + no product named → refuse)
                              ──► llm span (model, prompt version, tokens in/out)
                              ──► trace saved (SQLite) + forwarded to Langfuse (if keys set)
```

- **Trace model** (`app/observability.py`): one `Trace` per `/chat`
  request, with timed `Span`s. `retrieve` records top-k, best BM25
  score and the ranked chunks (source, score); `llm` records model,
  prompt version and token counts; `tool_call` records the order id
  and whether it was found; `guardrail` records the threshold check
  and its refuse/pass decision. A trace is recorded for *every*
  request that reaches the handler — order lookup, RAG answer,
  refusal, unknown order, and provider errors (status `error`).
  Validation rejections (blank question, 422) happen in FastAPI
  before the handler and are logged with a request id, not stored.
- **Token / cost accounting:** token counts come from the provider's
  `usageMetadata` (Gemini) / `usage` (OpenAI) when present; otherwise
  the documented `len(text)/4` estimate, always labelled
  `tokens_estimated: true` in the trace and response. Cost is computed
  from public list prices — `gemini-3.5-flash-lite` $0.30/1M in,
  $2.50/1M out (Google list price, checked 2026-12-02); `gpt-4o-mini`
  $0.15/$0.60. Rates are overridable via env
  (`GEMINI_3_5_FLASH_LITE_INPUT_USD_PER_M`, …). Cost is an *estimate
  from list prices*, not a bill — and free-tier usage costs $0 in
  reality; the number answers "what would this cost at scale?".
- **Latency:** per-request total in the trace; p50/p95 over stored
  traces in `GET /metrics` (nearest-rank percentile), plus a
  `ttft_ms` aggregate (count/p50/p95/min/max) over streamed traces
  only — also on the dashboard when any streamed trace exists. The same
  endpoint's `breakdowns` split requests, refusal/error rate, tokens,
  cost and p50/p95 by model and by prompt version — the comparison an
  operator needs after a prompt or model change, which top-level
  averages hide.
- **Dashboard:** plain server-rendered HTML — totals, p50/p95, avg
  cost/request, token totals, eval score over time, and the 20 most
  recent traces, each expandable to its spans. No build step.
- **Alerting** (`GET /alerts`): five aggregate checks — p95 latency,
  p95 TTFT over streamed traces, average cost/request, error rate,
  and refusal rate — against env-configured thresholds
  (`ALERT_P95_LATENCY_MS`, `ALERT_P95_TTFT_MS`,
  `ALERT_AVG_COST_USD_PER_REQUEST`, `ALERT_ERROR_RATE`,
  `ALERT_REFUSAL_RATE`), overridable per call. The rate checks only
  breach once `ALERT_MIN_SAMPLES` (default 20) traces are stored,
  and the TTFT check only once that many *streamed* traces carry a
  TTFT (non-streamed traffic cannot make a 3-stream p95 look
  evaluated):
  1 error in 1 request is 100%, and paging on that teaches operators
  to ignore the alert — below the floor they report
  `evaluated: false` with the observed rate still shown. The
  response lists individual traces over a threshold or in error
  with their reasons (`latency` / `ttft` / `cost` / `error`; refusals are
  never flagged individually — refusing is often correct, only a
  rising rate is a signal), worst
  threshold ratio first, so an offender is visible before the
  aggregate breaches. Both endpoints accept `window_hours` to
  scope aggregates to a trailing window: all-time numbers cannot
  answer "healthy now" — a fixed incident keeps p95 breached and a
  fresh regression drowns in healthy history. It reports; it does not page anyone — wiring
  the `alert` status to a pager/webhook is the deployer's job.
- **Prompt registry** (`app/prompts.py`): v1 is the production prompt
  from shopify-support-agent (catalog lines authoritative for a named
  product's price/stock, accent-tolerant). v2 is a deliberate
  **ablation** — the catalog-grounding paragraph removed — so the
  effect of that paragraph is measurable: run the eval on v1, run it
  on v2, `scripts/drift.py` shows what changed. See "Eval results".
- **Eval** (`scripts/eval.py`): the same 34 realistic customer
  questions as shopify-support-agent (copied verbatim — same dataset,
  so the numbers are comparable), scored the same way (expected fact
  in the answer AND expected citation present; refusal cases on the
  answer only). Additions: `--prompt-version` (sent with live
  requests, stored with the run), `--judge` (LLM-as-judge for the 3
  open-ended cases where the substring scorer is wording-flaky: Q26
  chest 42", Q28 Brazil, Q32 ambiguous "How much is the Allpa?"),
  and run history — every run is saved to `eval-runs/<run_id>.json`
  and to the `eval_runs` table the dashboard reads. The judge verdict
  is reported separately and **never overrides** the substring score:
  the judge has run-to-run variance, and letting it rewrite scores
  would hide real regressions.
- **Drift** (`scripts/drift.py`): compares the two latest runs (or
  `--a` / `--b`). A regression is an accuracy drop OR any question
  that passed before and fails now (one fix hiding one break is still
  drift). Exit 1 on regression, 0 otherwise.
- **Langfuse** (`app/observability.py`, `LangfuseExporter`): traces
  are exportable as JSONL in Langfuse ingestion-API format
  (`trace-create` + `span-create` events — the same shape the SDK
  sends). With `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` /
  `LANGFUSE_HOST` set, the real Langfuse SDK (v5, lazy import) also
  sends each trace live as a trace with typed observations
  (retriever / generation / tool / guardrail). **Without keys the
  exporter is a no-op and nothing breaks** — no account is needed to
  run this repo. Any export failure is logged and swallowed:
  observability must never break the request path. (Known quirk: this
  VM's `NO_PROXY` contains bracketed IPv6 entries httpx cannot parse;
  the exporter strips them while constructing the Langfuse client.)

## What is real, what is still test

Same data as the sibling repos — see `REAL-DATA.md` and
`data/real-source/SOURCE.md` for the full provenance.

**Real now:** 30 real Cotopaxi products in `data/products.json`
(real names, prices, descriptions, variant options, Shopify ids —
27 in stock, 3 out of stock), and real policy facts in `docs/`
(7 files: 60-day returns, $6 return fee, free economy shipping over
$99, lifetime "Guaranteed for Good" warranty, size guide, Fuego care,
16 no-ship countries). The full 250-product catalog as fetched is kept
in `data/real-source/raw/products-full.json`.

**Still TEST (not real):** the 8 orders in `data/orders.json` — items
are real Cotopaxi products at real prices with recomputed totals, but
customers, dates, carriers and tracking numbers are fictional demo
values. Every order carries `"test_order": true`.

## Eval results

<!-- LIVE RESULTS — measured 2026-12-02, runs in eval-runs/. -->

| Run (2026-12-02, `gemini-3.5-flash-lite`) | Result |
|---|---|
| Offline, prompt v1 (BM25 half, no key) | **34/34 = 100%** |
| Live, full stack, prompt v1 | **34/34 = 100%** |
| Live, full stack, prompt v2 (ablation) | **33/34 = 97%** |

Drift demo (v1 → v2): `scripts/drift.py --a live_v1_20261202
--b live_v2_20261202` exits 1 and flags the regression — accuracy
**-2.9%**, exactly one flip, and it is the case the ablation
targeted:

- **Q34 — "How much is the Allpa 35L Travel Pack - Del Dia?"**
  (note: no accent on "Dia"): v1 answered *"The Allpa 35L Travel
  Pack is $157.50 and is out of stock."* v2 answered *"I don't know
  — the shop documents don't cover that."* Without the
  catalog-grounding paragraph ("a missing accent does not make it a
  different product"), the model refused the accent-less product name
  instead of answering from the catalog line. The ablation proves the
  paragraph earns its place — and the drift script catches the
  regression automatically.

LLM-as-judge (open cases Q26/Q28/Q32, both live runs): **3/3 PASS on
v1 and 3/3 PASS on v2** — the judge agrees the three wording-flaky
cases are answered correctly in both runs, including Q26 (chest 42"
→ size L) and Q28 (Brazil — "does not currently ship"), the two cases
that failed the sibling repo's 02/12 live run on wording variance
alone. Judge verdicts are advisory only and never change the scores
above.

Measured cost/latency (live runs, 34 questions each):

| | v1 run | v2 run |
|---|---|---|
| Total cost (list prices) | $0.007166 | $0.006480 |
| Avg cost / question | $0.000211 | $0.000191 |
| p50 latency | 1589 ms | 1488 ms |
| Max latency | 2223 ms | 2282 ms |

Dashboard aggregate after both live runs (70 requests traced):
p50 **1523 ms**, p95 **1973 ms**, avg cost **$0.000198/request**.
Token counts are provider-reported (`usageMetadata`), not estimated,
for every LLM request in these runs.

**Method notes (same as the sibling repo, plus the new parts):** the
offline run measures retrieval + order lookup, the parts this repo
owns — order questions go through the real `order_answer` code, RAG
questions through the BM25 half of the hybrid retriever (same index,
same heading boost, same relevance threshold) with an extractive
answer. The vector half needs an embedding key, so offline is
BM25-only; the live run (`--url`) measures the full stack including
the LLM. Offline mode is prompt-independent by construction (no LLM
is called): the prompt version is recorded with the run but cannot
change the offline score — offline measures retrieval, live measures
the full stack including the prompt. The live runs needed pacing
(`--delay 5`, default 5s): back-to-back questions hit the Gemini
free-tier per-minute limit, and the daily free-tier quota (500
generate requests/day) was exhausted mid-day more than once in the
sibling repos.

## Production features

- **Validation:** Pydantic request/response models, question length
  limits, whitespace-only questions rejected (422 even without a key).
  Request bodies are strict (`extra="forbid"`): an unknown field —
  a misspelled `histroy`, or `promptVersion` for `prompt_version` —
  422s naming it instead of being silently dropped, so a trace never
  records the default prompt for a request that meant to test v2.
  Query limits are strict the same way: `GET /traces?limit=` accepts
  1–200 and `GET /export/traces?limit=` 1–1000; out-of-range 422s
  instead of being silently clamped to a page size the client did
  not ask for.
- **Provider abstraction:** one `LLMProvider` interface, OpenAI
  (`gpt-4o-mini`) and Gemini (`gemini-3.5-flash-lite`, REST via
  `urllib`, no extra SDK) behind it, plus `generate_with_usage` for
  real token counts. Only one key is needed; OpenAI wins if both
  are set.
- **Retries + timeouts:** transient provider errors (429 / 5xx) are
  retried with exponential backoff, up to 3 attempts, bounded by
  `LLM_TIMEOUT_SECONDS` (default 60s, must be finite and positive —
  `nan`/`inf` fail at startup, embedding calls included).
  A 400 from the provider is not retried.
- **Observability:** structured JSON logs, `X-Request-ID` on every
  response (a client-supplied id is honoured only if it is a bounded
  `[A-Za-z0-9._:-]` token of at most 128 chars — it is stored on the
  trace row and in every log line, so anything else is replaced with a
  generated UUID instead of being echoed and persisted verbatim),
  `/health` + `/ready`, per-request traces in SQLite,
  Langfuse-compatible JSONL export.
- **Safety:** rate limit 60 req/min per IP on `/chat` + `/chat/stream`, plus a
  separate same-size bucket on `GET`/`HEAD /orders/{id}` (sequential
  unauthenticated ids are walkable for status/tracking; a probe there
  cannot lock out chat, and vice versa)
  (only POST counts — CORS preflight and wrong-method 405s are free,
  so a browser message costs one hit, not two; 429 with honest `Retry-After`; opt-in `TRUST_PROXY_HEADERS` keys the
  bucket on the rightmost `X-Forwarded-For` entry behind exactly one
  proxy hop — spoofed prefixes ignored, malformed header falls back to
  the peer, off by default so a directly exposed port cannot be
  spoofed into fresh buckets), request-body byte cap on `/chat` + `/chat/stream`
  derived from `MAX_QUESTION_LENGTH` (413 before JSON parsing,
  chunked bodies counted as streamed — the length caps alone run
  on parsed JSON, so an oversized body would otherwise be buffered
  and parsed without bound), `Cache-Control: no-store` +
  `X-Content-Type-Options: nosniff` + `Referrer-Policy: no-referrer`
  on every response incl. 413/429 (answers/traces carry order data
  and the conversation; a downstream-set header such as the SSE
  stream's `no-cache` is never overwritten), CORS allow-list via env (validated at startup — credentialed CORS, so `*` fails fast instead of breaking the frontend silently), generic 500
  handler that
  never leaks a stack trace, `.env`, `chroma_db/` and `traces.db`
  git-ignored. Set `ADMIN_TOKEN` in production so `/admin/docs`, the
  trace-bearing reads (`/traces`, `/traces/{id}`, `/export/traces`,
  `/dashboard`, `/alerts` — questions verbatim) and `/metrics`
  require a token.
- **Tests + CI:** `pytest` suite (**246 tests**) with fake LLM provider
  and fake retriever (no key, no Chroma needed): trace creation for
  every request type, cost math, p50/p95 math, alert thresholds + flagged traces,
  dashboard + metrics endpoints, eval scoring + judge (mocked LLM), drift detection
  (score drop → flag), prompt versioning, exporter no-op without keys.
  GitHub Actions runs compile check + ruff + mypy + tests on every
  push; the offline eval step has `continue-on-error: true` — pytest
  is the gate, the eval only prints its score (lesson from the sibling
  repos, whose CI went red because the eval demanded 100%).
  `ruff check` is clean; `mypy` is clean.
- **Deploy:** `Dockerfile` (Python 3.12-slim, non-root user,
  healthcheck, honours `$PORT`) and `docker-compose.yml` with
  persistent Chroma + traces volumes.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI key (priority if both set) |
| `GEMINI_API_KEY` | — | Gemini key, free tier at Google AI Studio |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `CHROMA_PATH` | `./chroma_db` | Chroma persistent directory |
| `DATA_DIR` | `./data` | Products + orders JSON |
| `DOCS_DIR` | `./docs` | Knowledge-base Markdown |
| `TRACE_DB_PATH` | `./traces.db` | SQLite trace + eval-run store |
| `PROMPT_VERSION` | `v1` | Default prompt version for `/chat` |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | — | Langfuse Cloud keys (optional; no-op without) |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host (Cloud or self-hosted) |
| `GEMINI_3_5_FLASH_LITE_INPUT_USD_PER_M` | `0.30` | Cost override, input $/1M tokens |
| `GEMINI_3_5_FLASH_LITE_OUTPUT_USD_PER_M` | `2.50` | Cost override, output $/1M tokens |
| `ADMIN_TOKEN` | — | If set, `/admin/docs` and the trace-bearing reads (`/traces`, `/traces/{id}`, `/export/traces`, `/dashboard`, `/alerts` — flagged traces carry the question verbatim) and `/metrics` require `X-Admin-Token` |
| `RETRIEVAL_TOP_K` | `3` | Chunks retrieved per question |
| `RETRIEVAL_MIN_BM25_SCORE` | `3.0` | Relevance threshold for refusal |
| `MAX_QUESTION_LENGTH` | `2000` | Max question length (chars) |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP limit on `/chat` + `/chat/stream` |
| `TRUST_PROXY_HEADERS` | `false` | Behind exactly one proxy hop, key the rate limit on the rightmost `X-Forwarded-For` entry instead of the proxy peer; leave off when directly exposed (header is then spoofable) |
| `LLM_TIMEOUT_SECONDS` | `60` | LLM request timeout |
| `LOG_LEVEL` | `INFO` | Log level (`DEBUG`/`INFO`/`WARNING`/`ERROR`/`CRITICAL`, case/space-insensitive); anything else fails at startup naming the variable instead of crashing in `logging` |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed frontend origins — exact origins only (`https://app.example.com`); `*`, paths, credentials and bad ports fail at startup naming the variable (credentialed CORS rejects `*` in browsers, so it used to boot and break the frontend silently); a trailing slash is normalized |

Notes: `gemini-2.5-flash-lite` is no longer available to new users (404);
`gemini-3.8-flash` was temporarily overloaded (503) when tested on
24 Nov 2026, so the default is `gemini-3.5-flash-lite`.

## Connecting Langfuse Cloud (optional)

1. Create a free account at https://cloud.langfuse.com (or run
   Langfuse self-hosted) — no account is needed to run this repo,
   this only adds the cloud backend.
2. In Langfuse: Settings → API Keys → create a key pair.
3. Add to `.env`:
   ```
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```
4. Restart the API. Every `/chat` trace now also appears in Langfuse
   as a trace with `retrieve` (retriever), `llm` (generation, with
   usage + cost), `tool_call` (tool) and `guardrail` (guardrail)
   observations. Check `GET /metrics` — `langfuse_enabled: true`.
5. Without keys, use `GET /export/traces` or
   `python scripts/export_traces.py` to get the same traces as JSONL
   in Langfuse ingestion-API format, replayable into Langfuse later.

## Project structure

```
main.py            # FastAPI app: settings, providers, retrieval, order tool,
                   #   tracing in /chat, /traces /metrics /alerts /dashboard /export
ingest.py          # chunk + embed docs/ into Chroma
app/observability.py  # Trace/Span model, SQLite TraceStore, cost + p50/p95,
                   #   Langfuse JSONL export + SDK exporter (no-op w/o keys)
app/prompts.py     # versioned prompt registry (v1 production, v2 ablation)
data/products.json # real Cotopaxi catalog snapshot, 30 products (2026-11-28)
data/orders.json   # TEST orders (8) — real products, fictional customers
data/real-source/  # raw fetches + SOURCE.md as evidence for the snapshot
docs/              # knowledge base: products, shipping, returns, warranty, faq, size-guide, care
REAL-DATA.md       # how the real data was fetched + dev-store setup guide
scripts/eval.py    # 34-question eval (offline/live) + LLM-as-judge + run history
scripts/eval_cases.json  # the 34 cases (verbatim copy from shopify-support-agent)
scripts/drift.py   # compare two eval runs, flag regressions
scripts/export_traces.py  # traces -> Langfuse JSONL (+ optional --send)
eval-runs/         # recorded eval runs (JSON, committed as evidence)
tests/             # 246 tests: traces, cost, percentiles, alerts, retention, dashboard, eval, drift, prompts, exporter, streaming, settings, product-name matching as customers type it
Dockerfile / docker-compose.yml
.github/workflows/ci.yml
```

## Limits that still exist (honest list)

- **Traces live in local SQLite.** That is a demo store: single file,
  no replication, no auth on `/traces`. Retention is opt-in
  (`TRACE_RETENTION_DAYS` / `TRACE_MAX_TRACES`, pruned on every save,
  spans included; off by default so `/metrics` history is never
  silently truncated, and eval runs are never pruned) — but a
  production deployment still needs Langfuse Cloud (or Postgres +
  OTLP) as the backend; the exporter is built for exactly that move.
- **Cost is an estimate from public list prices**, not a bill; token
  counts are provider-reported when available, otherwise the len/4
  estimate (labelled in every trace).
- **The LLM-as-judge has run-to-run variance** — that is why its
  verdict never overrides the substring score, and why it only judges
  3 open-ended cases.
- **TTFT alerting covers streamed traffic only**: `ttft_ms` is
  recorded per request on `/chat/stream`, aggregated in
  `GET /metrics`, and alerted on in `GET /alerts`
  (`ALERT_P95_TTFT_MS`, sample floor on streamed traces) — but
  it says nothing about non-streamed `/chat` first-token time,
  and it is only as representative as the streamed share of
  traffic (`samples`/`count` say how large that share is).
- **No reranker** (hybrid is vector + BM25 with RRF, no cross-encoder)
  and **no live Shopify connection** (local snapshot + TEST orders;
  the live Admin API client lives in shopify-support-agent).
- **The offline eval cannot measure prompt changes** (no LLM is
  called) — prompt drift is only measurable in live runs.
- **Eval scores fluctuate ±1–2 per live run** on wording variance
  (Q26/Q28 in particular) — the same flakiness the sibling repo
  documents; the judge exists to say whether a miss is a real error
  or a phrasing difference.

## Roadmap

1. Langfuse Cloud connected + a public dashboard link (needs the
   user's Langfuse account — keys are theirs to create).
2. Reranker (cross-encoder) as a `rerank` span, measured against the
   same 34-case eval.
