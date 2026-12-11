# 0006 — Chat history is client-side only (localStorage)

Chat history lives entirely in the browser: a client-generated anonymous UUID keys the entry in localStorage, and the last ≤6 turns are sent in the `POST /api/chat` body. The server has no persistence and no `session_id` parameter. Because history crosses the wire unauthenticated, it is treated as **untrusted user text**: the server ignores client `role` fields, renders turns inside a delimited block labeled as user-provided, uses history only in `rewrite_query` (never as authoritative context in generation), and caps each turn at ~400 characters.

Why: the previous design (ADR-0004) was half-built — the server wrote to Supabase but never read history back, so persistence bought nothing while client-supplied `role` fields could forge assistant turns. localStorage is consistent with "no accounts," removes a dependency, removes a write on every request, and avoids a free tier that pauses when idle. Follow-up quality depends only on the ≤6 turns the client already has.

Rejected: keeping Supabase properly (server-side read by `session_id`, `history` off the body, RLS, server-only service key) — a fine resume signal but a second moving part for a portfolio MVP; server-ignored roles with client `role` field kept (dead weight); no history at all (follow-ups break).
