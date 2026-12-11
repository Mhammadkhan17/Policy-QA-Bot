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

**Refusal**:
The fixed response "I don't have that information in the current policies" when the raw top-1 dense cosine score falls below `TAU_LOW`. No LLM call is made for this path.
_Avoid_: fallback, empty answer, "I don't know" branch

**Clarify**:
A status where the question is ambiguous — top results span ≥2 Document Families within `DELTA` of each other with no section ref and no family named (e.g. "leave policy"); the bot asks a template follow-up built from family titles instead of answering. No LLM call.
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
Removed. No authentication or pin exists; abuse mitigation is rotating the OpenRouter API key.
_Avoid_: password, invite code, token (for users)
