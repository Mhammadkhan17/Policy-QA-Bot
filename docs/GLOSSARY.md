# Policy QA Bot

A portfolio RAG chatbot that answers questions from a manually ingested corpus of corporate-policy documents, with citations and graceful refusal.

## Language

**Document**:
An ingested policy file (PDF/DOCX/MD) in the corpus.
_Avoid_: file, upload, source

**Document Family**:
The set of all versions of one logical policy (e.g. "Remote Work Policy"). Identified by `family_id`. New versions join the same family.
_Avoid_: document group, lineage

**Chunk**:
A structure-aware slice of a Document (target ~300–350 tokens, checked by `seed.py`; not window-bound since embeddings moved to a 32k-context hosted model) with headings/article numbers prepended; the unit stored in Qdrant and retrieved.
_Avoid_: segment, block

**Manifest**:
The in-repo YAML list of documents (`doc_id`, `family_id`, `title`, `version`, `effective_date`, `department`) loaded into memory at startup. Version resolution and As-of Queries are computed from it — never from vector metadata.
_Avoid_: registry, catalog, index

**As-of Query**:
A question that asks about historical rules, answered by resolving the Manifest: for each family pick the version with the newest `effective_date ≤ as_of` (default today), then filter retrieval on `doc_id IN valid_ids`. No status field involved.
_Avoid_: historical query, time travel

**Citation**:
A reference from an answer claim to the Chunk(s) it came from (`chunk_id`, title, version, effective date, section, nullable page), emitted as structured `cite` indices and verified (existence + number/date checks) before display. Verification proves no fabricated citation; claim support is measured separately as faithfulness in evals.
_Avoid_: source, reference, footnote

**Relevance Gate**:
The decision point after retrieval that routes a question to answered, refused, or clarify. The primary implementation is an LLM judge over the top-5 full chunk texts; it returns `answer`, `refuse`, or `clarify` as JSON. The deterministic dense-score grader (`TAU_LOW`, `TAU_HIGH`, `AMBIGUITY_DELTA`) is used only when the judge is unavailable or returns invalid output.
_Avoid_: threshold gate, score gate (those describe only the fallback)

**Refusal**:
The fixed response "I don't have that information in the current policies" when the Relevance Gate decides the passages do not contain the requested fact or the question is a prompt attack. The fallback grader refuses when the raw top-1 dense cosine is below `TAU_LOW`.
_Avoid_: fallback, empty answer, "I don't know" branch

**Clarify**:
A status where the question is ambiguous — the Relevance Gate finds relevant material for more than one Document Family and no concrete scenario, amount, or fact identifies the intended one (e.g. "how much leave do I get?"). The bot asks a template follow-up built from family titles instead of answering.
_Avoid_: clarification question (use as the message type only)

**Session**:
An anonymous browser identity: a client-generated UUID keying history in localStorage only. Never sent to the server; no account, no PII, no server-side persistence.
_Avoid_: user, account, visitor

**Tenant**:
Removed. Single-tenant demo; no `tenant_id` field is stored on Chunks or used in retrieval filters.
_Avoid_: org, organization, workspace

**Status** (document lifecycle):
Removed. Ingestion is a manual script, so runtime lifecycle states (`pending`, `failed`) cannot exist; versions supersede each other purely via Manifest `effective_date`.
_Avoid_: state, phase

**Access Pin**:
Removed. No authentication or pin exists; abuse mitigation is rotating the Gemini API key.
_Avoid_: password, invite code, token (for users)
