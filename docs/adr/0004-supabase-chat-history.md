# 0004 — Supabase only for anonymous chat history

**Status: Superseded by [0006](0006-client-side-chat-history.md).** Supabase was planned solely to persist anonymous chat history (`sessions`, `messages` tables keyed by client-generated `session_id`), with no other application database. The architecture review flagged the half-built design (server wrote history but never read it back; client-supplied `role` fields could be forged) and the idle-pausing free tier; history moved to localStorage for the MVP.

Retained rationale: the original argument — no document registry, no users, no jobs, no audit log; the corpus lives in `backend/data/` plus Qdrant payloads — still holds and carried over into 0006.
