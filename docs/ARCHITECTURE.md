# Architecture

Consolidated design for the Policy QA Bot (portfolio MVP). Supersedes the near-duplicate diagrams and principle tables in `rough-plan/` (`architecture-design.md`, `design-priciples.md`, `simple-structure.md`) and incorporates the architecture review in `rough-plan/claude-architecture-review.md` + `claude-architecture-solution.md`. Decisions are recorded in `docs/adr/`; terms in `docs/GLOSSARY.md`.

## Scope

Portfolio/recruiter demo — not a production multi-tenant RAG system. Manually ingested fictional corpus; anonymous chat; single tenant (no tenant field at all). Everything hard is deferred deliberately (see Deferred).

## System diagram

```
Browser (Next.js on Vercel)
  │  POST /api/chat  {question, history[≤6]}   ← history from localStorage
  ▼
FastAPI (Vercel)
  • input sanitization (question ≤ 500 chars)
  • LangGraph conditional graph
  │
  ├─► Qdrant (Cloud free tier)   policy_chunks
  │      dense (Nemotron embed via OpenRouter) + BM25 sparse → separate queries,
  │      fused in Python (RRF) so raw cosine survives for gating
  │      version filter: doc_id IN valid_ids (in-memory manifest)
  │
  └─► OpenRouter (embeddings + generation, via config; credit limit set on the key)

GET /api/health  ──cheap Qdrant call──►  Qdrant   (keep-alive target)

Developer laptop
  backend/scripts/seed.py  ──parse/chunk/batch-embed via OpenRouter──►  Qdrant
  backend/data/sample_policies/ + manifest.yaml  (fictional MD/DOCX/PDF, in-repo)
```

Frontend never talks to Qdrant or OpenRouter directly — only through FastAPI.

## LangGraph flow (conditional)

```
START
  → validate_input        # code: length ≤ 500 chars, strip control chars, log suspicious patterns
  → rewrite_query         # LLM only if history exists AND question looks like a follow-up;
                          #   extracts as_of (regex + date parser; LLM only if date words
                          #   present and regex fails) and section refs (regex, e.g. "Article 7.2")
  → hybrid_retrieve       # one Qdrant dense query + in-memory BM25 over collection payloads,
                          #   RRF fused in Python (rank_bm25; docker-compose pins Qdrant
                          #   v1.14.0 < 1.20 so no native full-text BM25 `text` query);
                          #   filter doc_id IN valid_ids from manifest version resolution
  → grade_relevance       # score-based, NO LLM — gates on raw top-1 dense cosine:
        ├─ good (≥ TAU_HIGH)      → assemble_context → generate → verify_citations → END
        ├─ weak (< TAU_HIGH)      → broaden_query → hybrid_retrieve (one retry) → grade again
        ├─ ambiguous              → clarify (status=clarify, no answer) → END
        └─ nothing (< TAU_LOW)    → refusal (fixed string, no LLM call) → END
```

- **`broaden_query` (no LLM):** drop the section filter, raise k from 5 to 10, search on the original (unrewritten) question, then re-grade.
- **Ambiguity detection (no LLM):** among top-5, `close = {family_id where top1.score − score < DELTA and score ≥ TAU_LOW}`; if `len(close) ≥ 2` and the question has no section ref and names no family → clarify. `clarify_question` is a template built from the close families' titles. `DELTA` is `settings.ambiguity_delta` (default `0.05`) in `backend/api/core/config.py`; implemented in `backend/api/services/grader.py` (`grade_relevance`), with as-of/section extraction in `backend/api/services/query.py`.
- **Threshold calibration:** run the golden set in retrieval-only mode (no LLM, free), collect top-1 dense scores for answerable vs unanswerable questions, pick `TAU_LOW`/`TAU_HIGH` at the separation point, store them in config, commit the score plot to the README.

### State schema

`question`, `history`, `as_of?`, `section_ref?`, `docs[]` (chunk payloads), `scores[]`, `answer?`, `citations[]`, `status` (`answered | refused | clarify`), `clarify_question?`, `retry_count`.

### Guardrails (four layers, each maps to a branch or a test)

1. **Input limits** — question ≤ 500 chars, control characters stripped (`validate_input`).
2. **Relevance threshold** — raw dense cosine pre-fusion; `TAU_LOW`/`TAU_HIGH` calibrated on the golden set (score-based, no LLM).
3. **Grounded prompt** — context is delimited data, model has no tools; history is untrusted user text used only in `rewrite_query`.
4. **Citation check** — structured output + three cheap verifications before any answer is returned (buffered, not streamed).

Citation verification (code, no LLM):

- **Structured output.** Context blocks numbered `[1]..[k]` per request; the model must return JSON `{"claims":[{"text": "...", "cite":[1,2]}]}` with small integers only. The server maps indices to `chunk_id`; any claim with an empty `cite` fails coverage.
- **Existence check.** Every cited index ∈ `1..k`.
- **Number/date check.** Every number in a claim must appear in its cited text (high-precision guard against "20 days" vs "15 days").
- **On failure:** regenerate once with the failure reason appended to the prompt; if it fails again, return the fixed refusal. Never ship an unverified answer.

Honest limitation (state plainly in README): verifying citations proves no citation was *fabricated* — it does not prove the claim is *supported*. Support is measured offline as faithfulness via an LLM judge on the golden set.

## Retrieval

- **Collection:** `policy_chunks` (single shared collection; Qdrant kept deliberately — payload filtering + recognizable resume signal; in-memory `numpy` + `rank_bm25` noted as the zero-infra alternative in Risks).
- **Version resolution (in memory, not in Qdrant):** `manifest.yaml` loaded once at startup; per request compute `valid_doc_ids(manifest, as_of)` — for each family pick the version with the newest `effective_date ≤ as_of` (default `as_of = today`). Filter with `doc_id IN valid_ids`. If `as_of` predates a family's first version, that family drops out and the question lands in refusal. No `status` field exists anywhere.
- **Hybrid:** dense `nvidia/nemotron-3.5-embed-8b:free` via OpenRouter `/api/v1/embeddings` (32k-token window, 4096-dim vectors — ~1000 chunks × 4096 dims ≈ 16 MB, fine untruncated; `dimensions` truncation only if OpenRouter passes it through) + BM25 via **`rank_bm25` in memory** over the collection's payload rows (`HybridRetriever.from_collection` loads once per process). Chosen over fastembed sparse vectors because (a) the docker-compose image pins `qdrant/qdrant:v1.14.0` (< 1.20, no native full-text `text`-query BM25 scoring) and (b) at MVP corpus size (~25 chunks) an in-memory index needs no re-seed. Qdrant's native full-text index remains a *match filter*, not a ranker. Dense and BM25 are run as separate candidate lists and fused in Python (RRF, k=60, per `chunk_id`) so the raw cosine score of the top dense hit survives (`HybridResult.dense_top1`) for relevance gating; section refs re-order the fused list post-fusion without touching the grade.
- **As-of extraction:** regex + date parser for phrases like "in 2023" / "as of March 1"; call the LLM only when date words are present and regex fails.
- **Payload per chunk:**

```
chunk_id, doc_id, family_id, title, version, effective_date,
department, section, page?, text
```

`section` is the heading path minus the document title (e.g. `3. Onsite days`, `Article 6 — Receipts`); `page` is nullable and set for PDFs only; the frontend shows `section` when `page` is null.

- HNSW defaults; exact article refs boosted via `section` extracted in `rewrite_query`. Citations always include `version` + `effective_date` so users see which version answered.

## Chunking

Structure-aware split on Markdown headers / numbered sections. Target **~300–350 tokens** (kept from the review for context budget and coherent retrieval units; the embedding model's 32k window is not the binding constraint). `seed.py` checks chunk token counts against the target and fails loudly on outliers. Headings + article numbers prepended to each chunk.

**Query/document asymmetry:** the Nemotron model has a `query`/`passage` mode distinction (NIM docs: wrong mode causes large retrieval drops). Pass `input_type` through if OpenRouter's embeddings API accepts it; otherwise fall back to a query-prefix instruction (the old bge-style prefix). Verify against OpenRouter's embeddings docs at implementation time — thresholds are calibrated on the golden set either way.

## Models

| Role | Choice | Notes |
|---|---|---|
| Embeddings | `nvidia/nemotron-3.5-embed-8b:free` via OpenRouter `/api/v1/embeddings` (32k window, 4096-dim, $0 but rate-limited) | ADR-0007; same model for seed + query; batch many texts per request when seeding; `input_type` query/passage if supported, else query prefix (see Chunking) |
| Generation | OpenRouter (configurable model, e.g. gpt-4o-mini class) | single provider, no failover; credit limit set on the key |
| Tracing | LangSmith — **deferred** | LangGraph runs without it |

### LLM calls per request (target)

| Node | Implementation |
|---|---|
| validate | code |
| rewrite | LLM only if history exists *and* the question looks like a follow-up; section refs via regex |
| grade | score-based, no LLM |
| clarify | template from family titles, no LLM |
| generate | 1 LLM call |
| verify | code |

First-turn question = **1 LLM call**; follow-up = **2**. Every request also makes **1 embedding call** to OpenRouter `/embeddings` (batched inputs supported; free-tier cap applies — 20 req/min and 50 req/day on a fresh key, shared across all `:free` models, UTC reset).

### Context budget

- top-5 chunks ≈ 1.5–1.75k tokens
- history ≤ 6 turns ≈ 1k tokens (each turn capped at ~400 chars)
- `max_tokens=500` on output; question ≤ 500 chars

## API contract (buffered)

```
POST /api/chat
{ "question": string, "history": [{content}] }   // history ≤ 6, client-supplied, untrusted

200 {
  "answer": string | null,
  "citations": [{ "chunk_id", "doc_title", "version", "effective_date",
                  "section", "page" }],        // page nullable (PDF only)
  "status": "answered" | "refused" | "clarify",
  "clarify_question": string | null
}

403 reserved (unused in MVP)
429 only when the upstream provider rate-limits (no app-level per-IP limiting —
    unreliable on serverless and skipped for MVP)
503 upstream (OpenRouter/Qdrant) failure, or DEMO_PAUSED=1 (polite maintenance pause)

GET /api/health  → 200 { status: ok|paused|degraded, demo_paused, qdrant: ok|error }
                  (cheap Qdrant get_collections round-trip — keep-alive target;
                   never returns non-200 so free-tier cron stays green)
```

No streaming. Frontend shows a "searching policies…" state, then renders one bot turn per response; `clarify` renders `clarify_question` as the turn.

## Chat history (client-side only)

- History lives in **localStorage** (client-generated anonymous UUID keys the entry). No Supabase, no server persistence — see ADR-0006 (ADR-0004 superseded).
- Client sends the last ≤6 turns in the request body; `session_id` is not sent (nothing server-side to key).
- History is treated as **untrusted user text**: the server ignores client `role` fields, renders turns inside a delimited block labeled as user-provided, uses history **only in `rewrite_query`** (never as authoritative context in generation), and caps each turn at ~400 chars.

## Corpus design (drives the golden set)

10 fictional-company documents with deliberate traps:

1. Remote Work Policy **v1 (2022)** and **v2 (2024)** — As-of and version-conflict questions
2. Annual Leave, Sick Leave, Parental Leave — makes "leave policy" ambiguous (clarify tests)
3. Expense Reimbursement — numbered articles for exact-reference tests
4. Travel Policy — partly conflicts with Expenses (multi-hop)
5. Code of Conduct, Information Security, Onboarding, Equipment

Deliberately omit a topic (e.g. stock options) for refusal tests. Draft with an LLM from a spec, then hand-edit the planted conflicts.

**Manifest** (`backend/data/sample_policies/manifest.yaml`, one entry per document):

```yaml
doc_id: remote-work-v2
family_id: remote-work
title: Remote Work Policy
version: 2
effective_date: 2024-03-01
department: HR
```

## Ingestion (developer-side only)

`backend/scripts/seed.py`: read `backend/data/sample_policies/` + manifest → parse → chunk (tokenizer-checked) → embed → upsert to Qdrant with payload metadata. No `/ingest` API. Idempotent: `python backend/scripts/seed.py --recreate` rebuilds a deleted cluster in ~2 minutes. ADR-0005.

Parsing: corpus is authored in **MD/DOCX** with one or two PDFs to prove the path; simple PDFs parsed with `pymupdf4llm`; MinerU only if a PDF defeats it (it runs on the laptop, never in the Vercel bundle).

## Project layout (target)

```
README.md            portfolio landing page — required contents listed under Evaluation
backend/api/        FastAPI on Vercel
  graph/            state.py, nodes.py, builder.py
  routers/chat.py
  services/         errors.py, manifest.py, parsing.py, chunking.py, embeddings.py,
                    retrieval.py (search_dense + HybridRetriever), query.py, grader.py,
                    generation.py
  core/             config.py, vector_store.py
frontend/src/       Next.js App Router
  app/page.tsx      chat UI (localStorage history, "searching policies…" state)
backend/scripts/    seed.py + author_binary_docs.py (regenerates the DOCX/PDF sample docs)
backend/data/sample_policies/  *.md/*.docx/*.pdf + manifest.yaml
backend/evals/      golden set (JSONL) + runner (run.py) + plot_tau.py; results in `backend/evals/results/`
docs/               this file, GLOSSARY.md, adr/
backend/requirements.txt / requirements-dev.txt  runtime vs full dev deps
vercel.json         Vercel Services (frontend + backend)
.github/workflows/  CI + keep-alive cron (health every 3–4 days)
```

## Evaluation

Golden set of **~50 questions** in `backend/evals/` as JSONL with fields `id, type, question, expected_status, must_cite (doc/section), as_of, notes`:

| Type | Count |
|---|---|
| answerable | 15 |
| exact-reference | 8 |
| version / as-of | 6 |
| refusal | 6 |
| clarify | 5 |
| multi-hop | 4 |
| injection | 6 |

Metrics: **recall@5** (retrieval-only, free), **citation precision**, **refusal precision and recall**, **faithfulness** (LLM judge on the golden set — the number that proves the guardrails work).

**Run mode (settled):** local `python -m evals.run`, plus `--no-llm` for the free retrieval metrics. Results committed to `backend/evals/results/`, table pasted into the README. No CI runs unless CI exists; no paid LLM calls in CI by default.

Threshold calibration is part of evals: the retrieval-only pass writes `backend/evals/results/retrieval_no_llm_scores.csv` (`dense_top1_score` column); `python -m evals.plot_tau` turns that into `backend/evals/results/tau_separation.png` (scatter of dense top-1 cosine by `expected_status` with `TAU_LOW`/`TAU_HIGH` guide lines) — commit the plot to the README.

**README deliverables** (all three are required, per the architecture review):

1. The citation-verification limitation stated plainly: verifying citations proves no citation was *fabricated*, not that the claim is *supported* — support is measured by faithfulness in evals.
2. The eval results table (from `backend/evals/results/`) pasted in.
3. The `TAU_LOW`/`TAU_HIGH` calibration plot from the retrieval-only pass.

## Build order

1. Write the corpus + manifest, then the golden set.
2. `seed.py`: chunk (~300–350 tokens), batch-embed via OpenRouter `/embeddings` (array inputs), upsert.
3. Retrieval with manifest version resolution; calibrate thresholds (retrieval-only evals).
4. Graph with the four guardrail layers.
5. Evals end-to-end; put the numbers in the README.

## Operational protection

- **Keep-alive:** Qdrant Cloud free clusters suspend after ~1 week idle and delete after ~4 weeks — a `/api/health` endpoint plus a GitHub Actions cron hitting it every 3–4 days keeps the demo alive; `seed.py --recreate` makes a deleted cluster a two-minute rebuild.
- **Spend:** credit limit set on the OpenRouter key itself (not just reactive rotation); input ≤ 500 chars and `max_tokens=500` caps; `DEMO_PAUSED=1` env var makes `/api/chat` return a polite 503. No in-memory per-IP rate limiting (unreliable on serverless). Embeddings are $0 (`:free` model) but share the free-tier **rate limits** — 20 req/min and 50 req/day on a fresh key (1000 req/day after ≥10 credits purchased; shared across all `:free` models, UTC reset; 429s carry `X-RateLimit-*` headers, current usage via `GET /api/v1/key`). Batch embedding inputs and handle 429s with backoff (failed attempts count toward the cap); if the cap bites, switch the config to a paid embedding slug.

## Deferred (considered, not building)

- LangSmith tracing / OpenTelemetry
- Streaming responses
- Multi-provider LLM failover
- Real auth, per-IP rate limits, server-side history (Supabase)
- Upload pipeline, document lifecycle UI, audit log
- Reranker (cross-encoder / API)
- OCR beyond `pymupdf4llm`/MinerU, multilingual support
- Blue-green re-indexing, malware scanning

## Risks

- **Free tiers go idle:** Qdrant Cloud suspend/delete on inactivity → keep-alive cron + idempotent seed (Operational protection).
- **No auth:** OpenRouter key abuse → credit limit on the key + caps; rotate as last resort (ADR-0002).
- **Free-tier rate limits on embeddings:** `:free` OpenRouter models are capped at 20 req/min and 50 req/day (1000/day once ≥10 credits are purchased), shared across all `:free` models, and can 429 under seeding or chat load → batch inputs into array requests, back off on 429, keep the golden-set `--no-llm` pass in mind (it still needs query embeddings). Fallback: paid embedding slug in config (no code change). Cold-start concern from the old ONNX plan is gone — nothing heavy ships in the Vercel bundle; perceived latency still argues against streaming (hence the "searching policies…" state).
- **Qdrant vs in-memory:** with a few hundred chunks, `numpy` + `rank_bm25` would work; Qdrant is kept deliberately (payload filtering, resume signal) — revisit only if the free tier becomes a liability.
- **Anonymous history** is unauthenticated-by-design; PII in questions is the user's responsibility.
