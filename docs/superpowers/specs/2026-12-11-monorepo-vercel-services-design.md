# Monorepo + Vercel Services deployment and CI/CD — design

Status: approved; implemented on `deploy/monorepo-services` (uncommitted).

## Intent

Ship the Policy Q&A bot as a public demo: Next.js chat UI and a FastAPI RAG
backend on Vercel, with GitHub Actions CI. The repo already works as a
root-level Next.js app plus a file-based `/api` Python function. This change
moves the two halves into `frontend/` and `backend/` so Vercel **Services** can
build each independently and route `/api/*` to FastAPI, then adds CI. RAG
behavior, citations, refusals, thresholds, and the seed/eval scripts stay the
same.

## Goals

- One Vercel project, two services, same-origin `/api` (no CORS).
- Backend installs runtime-only deps and ships `data/sample_policies/` inside
  its service root.
- Frontend builds and tests independently (`frontend/package.json`).
- CI on every PR and push to `main`: backend lint + tests, frontend tests +
  build.
- Preview deploys by default; production on `main` after a green preview and a
  manual smoke test.
- Local dev still works without Vercel.

## Non-goals

- No auth, no upload/ingest endpoint, no database.
- No paid LLM calls in CI (retrieval/eval end-to-end stays manual).
- No container backend on this pass.
- No RAG logic or threshold changes.
- Not a JS workspace (no Turborepo/pnpm workspaces); plain directory split.

## Anti-goals

- Breaking citation enforcement or the "I don't know" path.
- Committing secrets (`.env`, keys) or exposing them to the client bundle.
- Drifting local commands and docs from the new layout.
- Making local development depend on Vercel Services.

## Constraints and facts

- Vercel Services is beta and requires a root `vercel.json` with `services`
  and `rewrites`; a monorepo alone does not make Vercel pick up both.
- Vercel Python bundle limit is 500 MB uncompressed; Hobby max duration is
  300 s. Runtime-only deps keep the bundle small.
- Python function bundles include all files under the service root by default
  (no tree-shaking), so `backend/data/` ships with the backend service. The
  preview smoke must still confirm the manifest is present.
- Hobby has no Password Protection. Preview URLs are public, so Preview
  defaults to `DEMO_PAUSED=1` to avoid spending Gemini quota from previews.
  The Qdrant collection is read-only for the app, so previews cannot mutate
  data.
- Current path invariants:
  - `api/graph/builder.py` uses `ROOT = parents[2]` and reads
    `ROOT/data/sample_policies/manifest.yaml`.
  - `scripts/seed.py`, `tests/conftest.py`, `evals/run.py` use
    `ROOT = parents[1]` and add `ROOT/api` to `sys.path`.
- Keeping `backend/api/...`, `backend/scripts/...`, `backend/tests/...`,
  `backend/evals/...`, and `backend/data/...` preserves every invariant:
  - `backend/api/graph/builder.py` → `parents[2] == backend` → `backend/data`.
  - `backend/scripts/seed.py` → `parents[1] == backend` → `backend/api` and
    `backend/data`.
  - `backend/tests/conftest.py` → `parents[1] == backend` → adds `backend`,
    `backend/api`, `backend/scripts`; data at `backend/data`.
  - `backend/evals/run.py` → `parents[1] == backend` → `backend/api`,
    `backend/evals`, `backend/data`.
  Result: no Python path logic changes (one exception: `.env` resolution).
- `frontend/next.config.ts` proxies `/api/*` to `127.0.0.1:8000` only in
  development; production builds return no rewrite so Vercel Services routing
  handles `/api`.
- Vercel CLI is authenticated as `mhammadkhan17`; remote is
  `git@github.com:Mhammadkhan17/Policy-QA-Bot.git`; no `gh` CLI.
- `.gitignore` patterns are unanchored, so `.next/`, `node_modules/`,
  `__pycache__/`, `.venv/`, `.vercel/` keep working after the move.

## Approaches considered

**A1 — stay at root, file-based `/api`.** No move. Make root
`requirements.txt` runtime-only, add
`functions: { "api/index.py": { "includeFiles": "data/sample_policies/**" } }`.
Smallest diff, but leaves the legacy mixed layout and relies on Vercel's
file-based function conventions and includeFiles behavior.

**A2 — monorepo + Vercel Services (chosen).** `frontend/` and `backend/` as
independent service roots. Matches Vercel's documented path for a Python
backend alongside another framework, keeps data inside the backend bundle,
and makes the CI split natural. Cost: file moves, docs/command updates,
Services beta risk.

**B — Vercel frontend + container backend.** Most control, but two platforms
and more ops. Deferred; fallback if Services fails.

## Chosen design

### Layout after the move

```
frontend/
  src/
  package.json
  package-lock.json
  next.config.ts
  next-env.d.ts
  postcss.config.mjs
  tsconfig.json
  vitest.config.mts
  components.json

backend/
  api/
    index.py
    core/  graph/  routers/  services/
  data/sample_policies/
  scripts/
  tests/
  evals/            # includes golden.jsonl and results/
  requirements.txt  # runtime only (chat + retrieval)
  requirements-dev.txt
  .python-version   # 3.12

.github/
docs/
docker-compose.yml  # Qdrant local fallback, stays at root
vercel.json         # Services config
README.md
AGENTS.md
CHANGELOG.md
.env.example        # stays at root
.gitignore
```

- Move with `git mv` so history follows; exclude caches from the move.
- Delete `requirements-api.txt`; its contents become
  `backend/requirements.txt` (the 8 runtime packages).
- `backend/requirements-dev.txt`:
  `-r requirements.txt` plus `tiktoken`, `python-docx`, `pymupdf4llm`,
  `matplotlib`, `pytest`, `ruff`.
- Keep `.env` at the repo root (ignored) and change
  `backend/api/core/config.py` `env_file` from `".env"` to a path computed
  from `__file__` (`parents[3] / ".env"` = repo root) so cwd does not matter.
  In Vercel, dashboard env vars win and a missing file is ignored.
- Set `backend/.python-version` to `3.12`; CI uses Python 3.12 (local venv is
  3.14, tests pass there; CI is the compat gate).
- Add a `CHANGELOG.md` entry.

### Vercel configuration

Root `vercel.json`:

```json
{
  "$schema": "https://openapi.vercel.sh/vercel.json",
  "services": {
    "frontend": { "root": "frontend/" },
    "backend": { "root": "backend/", "entrypoint": "api.index:app" }
  },
  "rewrites": [
    { "source": "/api/(.*)", "destination": { "service": "backend" } },
    { "source": "/(.*)", "destination": { "service": "frontend" } }
  ]
}
```

- `entrypoint` is a `module:attribute` value relative to the service root, so
  `api.index:app` resolves `backend/api/index.py::app` (confirmed in Vercel's
  Python entrypoint docs). If the service cannot import it, add a
  `backend/index.py` shim that puts `backend/api` on `sys.path` and re-exports
  `app`.
- Python function bundles include all files under the service root by default
  (no tree-shaking), so `backend/data/` should ship. The manifest is verified
  during the preview smoke. If it is ever missing, add `includeFiles` for
  `backend/data/**` at the level Vercel accepts for the service.
- Env vars by environment:
  - Production: `DEMO_PAUSED=0`; chat live.
  - Preview: `DEMO_PAUSED=1`; chat returns the paused response. A public
    preview URL cannot spend Gemini quota, and Qdrant is read-only.
  - Shared across both: `GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`,
    `QDRANT_COLLECTION`, `TAU_LOW`, `TAU_HIGH`. No secrets in the repo.
- No `maxDuration` initially; Hobby's 300 s covers chat. Add only if logs show
  timeouts.
- `frontend/next.config.ts` keeps the development proxy; production builds
  return no rewrite. Same-origin `/api` means no CORS.

### CI/CD

New `.github/workflows/ci.yml`:

- Triggers: `pull_request`, `push` to `main`. `permissions: contents: read`.
- `backend` job: `working-directory: backend`, `setup-python@v5` 3.12 with pip
  cache keyed on `backend/requirements-dev.txt`, then
  `pip install -r requirements-dev.txt`, `ruff check .`, `pytest -q`.
- `frontend` job: `working-directory: frontend`, `setup-node@v4` 22 with npm
  cache keyed on `frontend/package-lock.json`, then `npm ci`, `npm test`,
  `npm run build`.
- No LLM/Qdrant keys in CI; tests are unit-level.
- Vercel Git integration produces preview deploys and the production deploy on
  `main`. We do not add a deploy token to GitHub Actions on this pass.
- `keep-alive.yml` stays as-is; set repo variable `DEMO_BASE_URL` after the
  first production deploy.

### Local commands (docs updated)

- Setup: `python3 -m venv .venv` then
  `.venv/bin/pip install -r backend/requirements-dev.txt`;
  `cd frontend && npm install`.
- Backend dev: `.venv/bin/uvicorn --app-dir backend/api index:app --reload`
  (health: `curl localhost:8000/api/health`).
- Seed: `.venv/bin/python backend/scripts/seed.py`.
- Eval: `PYTHONPATH=backend .venv/bin/python -m evals.run --no-llm`.
- Tests: `.venv/bin/pytest backend/tests`; lint: `.venv/bin/ruff check backend`.
- Frontend: `cd frontend && npm run dev` (proxy to `127.0.0.1:8000`).
- Update `README.md`, `AGENTS.md`, `docs/ARCHITECTURE.md` layout, and
  `CHANGELOG.md` in the same change.

## Verification

1. Work on a branch (e.g. `deploy/monorepo-services`), not `main`.
2. After the move: `ruff check backend`, `pytest -q` (expect 142),
   `npm test` (expect 7), `npm run build`.
3. Confirm `backend/requirements.txt` has no ingestion/eval/dev packages and
   no `.env`/secrets are tracked.
4. `vercel link --repo`, push the branch, let Vercel build a preview.
5. Smoke the preview: `/api/health` (chat is paused by default). To exercise
   chat, temporarily set Preview `DEMO_PAUSED=0`, redeploy, test a known-answer
   citation and an unknown-question refusal, then restore `DEMO_PAUSED=1`.
6. Check build logs for bundle size, function duration, and whether
   `backend/data/sample_policies/manifest.yaml` is present.
7. Merge to `main`; production uses `DEMO_PAUSED=0`. Smoke a known-answer
   citation and an unknown-question refusal, set `DEMO_BASE_URL`, and run
   keep-alive manually once.

## Risks and fallbacks

- **Services beta / entrypoint syntax.** Validate early; fallbacks above; if
  Services blocks us, split into two Vercel projects (add narrow CORS) or use
  a container backend (approach B).
- **Python 3.12 incompatibility.** CI catches it; adjust `.python-version` to a
  supported version if needed.
- **Bundle > 500 MB.** Runtime-only requirements and data inside the backend
  root; ingestion deps are absent. Large Functions remains an option.
- **Manifest not bundled.** Default Python bundling should include
  `backend/data`; if the smoke shows it missing, add `includeFiles`.
- **Public previews / Gemini quota.** Preview defaults to `DEMO_PAUSED=1`;
  Hobby has no password protection, so live previews would be public and share
  the production key.
- **Path regressions.** Preserved `ROOT` invariants plus existing tests catch
  breaks.
- **Env resolution.** Computed root `.env` for local; Vercel dashboard for
  deploys.
- **Vercel deploy auth.** CLI is authenticated; fallback is the dashboard.

## Left to the builder

- Node 22 vs 20 (choose 22).
- Whether to add `maxDuration` after observing logs.
- Where `includeFiles` goes if the manifest is not bundled.
