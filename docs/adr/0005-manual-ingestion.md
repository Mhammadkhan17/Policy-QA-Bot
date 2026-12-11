# 0005 — Manual ingestion via seed script

There is no upload endpoint, no ingestion service, and no document-management UI. A developer runs `backend/scripts/seed.py` locally: parse MD/DOCX/PDF (corpus is authored mostly in MD/DOCX with one or two PDFs to prove the parser path; simple PDFs via `pymupdf4llm`, MinerU only if a PDF defeats it), structure-aware chunk with tokenizer-checked target sizes (~300–350 tokens), batch-embed via OpenRouter (`nvidia/nemotron-3.5-embed-8b:free`, array inputs, retry on 429), upsert to Qdrant with full payload metadata from `manifest.yaml`. The corpus is a deliberately tricky fictional policy set (versioned documents, planted conflicts, an omitted topic for refusal tests) committed under `backend/data/sample_policies/`. The script is idempotent: `--recreate` rebuilds a deleted cluster in ~2 minutes.

Why: user-side ingestion was the source of most plan complexity (background jobs, file scanning, versioning UI, job status). For a portfolio QA bot, the interesting system is the query path; ingestion is a one-time developer action. MinerU is kept optional because it is a heavy dependency and the PDFs are ones we author ourselves.

Rejected: `/ingest` API + background jobs on Vercel (doesn't fit serverless); admin upload UI (scope); document lifecycle in a DB (no uploader = no lifecycle transitions at runtime — metadata is static in the manifest); MinerU as the default parser (heavy; brings in only when `pymupdf4llm` fails).

Consequence: versioning/as-of features are driven by manifest metadata only; adding real uploads later means building the pipeline this ADR removed.
