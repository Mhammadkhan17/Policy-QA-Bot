# 0002 — No authentication or access pin

The MVP has no user accounts, no login, and no shared access pin. Anyone with the URL can chat against the demo corpus. Abuse mitigation is operational and proactive: a **credit limit set on the OpenRouter key itself** (one-minute dashboard setting), input capped at 500 characters, output capped at `max_tokens=500`, and a `DEMO_PAUSED=1` env var that makes `/api/chat` return a polite 503. Rotating the key remains the last resort. App-level per-IP rate limiting is skipped — in-memory counters are unreliable on serverless.

Why: the product is a portfolio demo, not a multi-tenant production system; document ingestion is manual (developer-side), so there is nothing to protect on the upload side. An auth layer would dominate implementation time for zero portfolio value. A hard credit limit on the key bounds spend reactively *and* proactively, unlike rotation alone.

Rejected: Clerk/Supabase Auth/Better Auth (overhead); shared access pin (theater — the frontend would still hold the secret); per-IP throttle (unreliable on serverless, deferred nicety, not MVP); rotation-only spend control (reactive — fixed by the key credit limit).
