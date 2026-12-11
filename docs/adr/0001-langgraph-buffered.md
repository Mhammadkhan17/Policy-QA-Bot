# 0001 — LangGraph conditional graph with buffered responses

The chat path was planned as a linear pipeline, but the design calls for branching on relevance (answer, retry, clarify, refuse). We use a LangGraph conditional graph for the RAG flow, and we do **not** stream: the full pipeline (rewrite → retrieve → grade → generate → verify citations) runs to completion server-side, then the response is returned as one buffered JSON payload.

Why: branching is the only reason to use LangGraph over a plain chain; streaming would contradict output/citation validation (you cannot un-send a bad citation). For a portfolio demo, a single-shot response is simpler and still shows the graph shape.

Rejected: linear chain (no branching showcase); token streaming with mid-flight validation (complexity, contradiction with guardrails).
