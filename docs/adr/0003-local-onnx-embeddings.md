# 0003 — Local ONNX embeddings bundled with the API

**Status: Superseded by [0007](0007-gemini-embeddings.md).** The local `bge-small-en-v1.5` ONNX plan was replaced by hosted embeddings via the Gemini API (`gemini-embedding-001`) before any implementation — the review's original alternative ("hosted embedding API") won out.

Embeddings use `bge-small-en-v1.5` running locally in the FastAPI function via ONNX Runtime (quantized int8, 384 dimensions, 512-token window), bundled into the Vercel deploy. Both ingestion (seed script) and query-time embedding use the same model; queries are prefixed with `"Represent this sentence for searching relevant passages: "` (documents are not prefixed). Chunks target ~300–350 tokens and `seed.py` fails loudly if any chunk exceeds the model's window. Generation uses OpenRouter (model chosen via config; no multi-provider failover).

Why: keeps embedding quality/cost under our control with no per-query embedding API bill; fits Vercel's bundle limit when quantized (Python bundles can reach 500 MB; Hobby functions default to 300s); one model version everywhere avoids re-index drift. `bge-small` over the originally planned `all-MiniLM-L6-v2`: MiniLM truncates at 256 tokens, which silently embeds only the first half of a ~500-token chunk; bge has a 512-token window at the same 384-dim (so the Qdrant schema is unchanged) and has ONNX builds. Verify the quantized ONNX size before committing.

Rejected: hosted embedding API (extra dependency, cost, version drift); client-side embedding (breaks the rule that the frontend never does ML); heavy `sentence-transformers`/torch stack (bundle/cold-start killer — ONNX only); keeping MiniLM with ~200-token chunks (acceptable fallback: parent-document pattern — embed small child chunks, store the full parent section in the payload, send the parent to the LLM).

Consequence: cold starts grow; measure once. Fallback if ugly: same model via a hosted inference endpoint.
