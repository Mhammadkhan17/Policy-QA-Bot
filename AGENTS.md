# AGENTS.md

Policy Q&A bot: vendors/admins upload corporate policies, SEC filings, state laws, and vendor contracts; documents are chunked into a vector store; employees ask natural-language questions and get answers grounded in the uploaded documents with citations.

## Project status

Steps 0–4 complete (scaffold, corpus, seed, retrieval, LangGraph chat, health). Thresholds calibrated (`TAU_LOW=0.31`, `TAU_HIGH=0.45`). Chat UI, README, and keep-alive cron landed. Monorepo split (`frontend/`, `backend/`), Vercel Services `vercel.json`, and GitHub Actions CI are in place; the first Vercel link/preview and project env vars are still pending. Full end-to-end eval (`evals.run` without `--no-llm`) needs Gemini API quota.

**Source of truth: `docs/`** (not `rough-plan/`, which is superseded drafts):

- `docs/ARCHITECTURE.md` — consolidated design: graph, retrieval, API contract, layout, deferred list
- `docs/GLOSSARY.md` — canonical terms (Document Family, Chunk, As-of Query, Refusal, Session, …)
- `docs/adr/` — hard-to-reverse decisions (LangGraph buffered, no auth, embeddings via Gemini, client-side chat history, manual ingestion)
- `rough-plan/` — historical drafts only; do not treat as current (exception: `claude-architecture-review.md` / `claude-architecture-solution.md` were the review input folded into `docs/`)

## Planned structure

```
frontend/     Next.js App Router (chat UI)
backend/api/  FastAPI gateway, LangGraph chat graph (`graph/{state,nodes,builder}.py`),
              routers/chat.py only (ADR-0005 — no ingest/upload route),
              services (ingestion: manifest/parsing/chunking/embeddings;
                        retrieval: retrieval/query/grader;
                        llm: generation + llm client)
backend/data/ fictional corpus + manifest.yaml
backend/scripts/  seed.py + author_binary_docs.py
backend/tests/    pytest suite
backend/evals/    golden set, runner, results
backend/requirements.txt       runtime only (Vercel)
backend/requirements-dev.txt   runtime + ingestion + eval/dev
vercel.json   Vercel Services (frontend + backend)
docker-compose.yml   optional local Qdrant fallback (demo uses Qdrant Cloud by default)
```

When scaffolding `backend/api/` and `frontend/src/`, follow `rough-plan/project-structure.md`. Do not invent additional top-level directories.

## Skills (`.agents/skills/`)

Load the matching skill before working in its area. Frontmatter descriptions are abbreviated; read the skill for full triggers.

### Frontend — Next.js, React, Vercel (`frontend/src/`)

- `nextjs-app-router-patterns` — App Router: Server Components, streaming, parallel routes, data fetching
- `nextjs-turbopack` — Next.js 16+/Turbopack: dev startup, HMR, bundler tradeoffs, `middleware.ts` → `proxy.ts`
- `vercel-react-best-practices` — React/Next.js performance: rendering, bundle optimization, data fetching
- `vercel-composition-patterns` — component architecture: compound components, context providers, React 19
- `clerk-nextjs-patterns` — auth: middleware, Server Actions, caching with Clerk (note: needs Clerk env keys)
- `deploy-to-vercel` — deploy/preview when asked to push live

### Backend — FastAPI (`backend/api/`)

- `fastapi` — FastAPI/Pydantic, dependencies, SSE streaming, serving the frontend
- `fastapi-templates` — scaffolding: async patterns, DI, error handling for new services
- `architecture-patterns` — Clean/Hexagonal/DDD when designing service boundaries

### RAG / LLM pipeline

- `langgraph-fundamentals` — INVOKE for any LangGraph code: StateGraph, state schemas, nodes/edges, streaming, error handling
- `langchain-rag` — primary RAG skill: loaders, splitters, embeddings, vector stores
- `rag-implementation` — knowledge-grounded QA systems and document Q&A
- `langchain-fundamentals` — agents, tools, middleware
- `langchain-python-quickstart` — minimal local LangChain scaffolding
- `qdrant-clients-sdk` — Qdrant client SDK integration (collections, upsert, search) for `backend/api/core/vector_store.py`
- `qdrant-search-quality` — hybrid/sparse search, fusion, reranking, retrieval-quality diagnosis
- `vector-index-tuning` — HNSW/quantization tuning for Qdrant recall and latency
- `mineru` — fallback parser for PDFs that `pymupdf4llm` can't handle; corpus is authored mostly in MD/DOCX (see ingestion in `docs/ARCHITECTURE.md`)
- `rag-blueprint` — NVIDIA RAG Blueprint deploy/ops only; not our stack by default, use if self-hosting NVIDIA tooling

### Testing & debugging

- `python-testing-patterns` — pytest fixtures, mocking, TDD for `backend/api/`
- `javascript-testing-patterns` — Jest/Vitest/Testing Library for `frontend/src/` frontend tests
- `systematic-debugging` — use before proposing fixes for any bug or test failure
- `code-review` — review since a commit/branch: standards vs spec

### Planning & design (manual — invoke only when the user asks)

- `grill-me`, `grill-with-docs` — interview to sharpen a plan (`disable-model-invocation`)
- `prototype` — throwaway prototype for a design question
- `codebase-design` — deep-module vocabulary for interface design
- `improve-codebase-architecture` — architecture scan + HTML report (`disable-model-invocation`)
- `find-skills` — discover/install additional skills

## Commands

First setup: `python3 -m venv .venv` **before** installing packages, then `.venv/bin/pip install -r backend/requirements-dev.txt` and `(cd frontend && npm install)`.

```
- Backend tests: .venv/bin/pytest backend/tests -q
- Backend lint: .venv/bin/ruff check backend
- Backend dev: .venv/bin/uvicorn --app-dir backend/api index:app --reload   (health: curl localhost:8000/api/health)
- Chat smoke (backend up + keys in .env): curl -s localhost:8000/api/chat -H 'content-type: application/json' -d '{"question":"Remote Work Policy: can I work remotely?","history":[]}'
- Frontend dev: (cd frontend && npm run dev)   (proxies /api/* to 127.0.0.1:8000 — backend must be running)
- Frontend build: (cd frontend && npm run build)
- Frontend tests: (cd frontend && npm test)   (vitest + Testing Library; `npm run test:watch` to watch)
- Qdrant (default): Qdrant Cloud via QDRANT_URL/QDRANT_API_KEY in .env — or local fallback: docker compose up -d   (localhost:6333, empty key)
- Seed corpus: .venv/bin/python backend/scripts/seed.py [--recreate|--dry-run]  (Qdrant reachable; needs GEMINI_API_KEY for real runs)
- Eval (retrieval-only): PYTHONPATH=backend .venv/bin/python -m evals.run --no-llm   (writes backend/evals/results/; needs Qdrant + GEMINI_API_KEY; `--limit N` for smoke runs)
- Eval (end-to-end chat): PYTHONPATH=backend .venv/bin/python -m evals.run [--limit N] [--no-judge]   (status/refusal/citation/faithfulness → backend/evals/results/chat_e2e.*; needs Gemini API quota)
- Tau plot: PYTHONPATH=backend .venv/bin/python -m evals.plot_tau   (reads backend/evals/results/retrieval_no_llm_scores.csv → tau_separation.png; Agg, no key needed once CSV exists)
```

## Boundaries

- Frontend (`frontend/src/`) never talks to Qdrant or LLM APIs directly — all calls go through the FastAPI gateway.
- LLM API keys and Qdrant credentials live only in server-side config (`backend/api/core/config.py`); never expose them to the client bundle or commit `.env`.
- Ingestion is a developer-side seed script (`backend/scripts/seed.py`); there is no upload endpoint.
- Runtime-only deploy dependencies live in `backend/requirements.txt`; `backend/requirements-dev.txt` adds ingestion/eval/dev via `-r requirements.txt` (no ingestion/eval/dev packages in the runtime file).
- Answers must be grounded: every factual claim cites a source document + section; when retrieval context is insufficient, the bot says it doesn't know rather than guessing (guardrails in `docs/ARCHITECTURE.md`).
- Prefer the newest version of each Document Family by default; historical versions only via As-of Queries (resolved from `backend/data/sample_policies/manifest.yaml`, metadata: `family_id`, `version`, `effective_date`; no status/tenant fields). See `docs/GLOSSARY.md`.

## Before you finish

1. New behavior has a test.
2. No secrets in the diff (`.env`, API keys, credentials).
3. RAG/generation changes preserve citation enforcement and the fallback "I don't know" path.
4. Update this file if you add commands, directories, or conventions.
5. Do not commit unless asked.
