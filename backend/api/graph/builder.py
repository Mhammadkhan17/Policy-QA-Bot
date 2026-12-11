"""Compile the conditional chat graph (ARCHITECTURE, LangGraph flow)."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from graph import nodes
from graph.nodes import GraphDeps
from graph.state import ChatState, initial_state

ROOT = Path(__file__).resolve().parents[2]


def build_graph(deps: GraphDeps):
    graph: StateGraph = StateGraph(ChatState)

    graph.add_node("validate_input", nodes.validate_input)
    graph.add_node("rewrite_query", partial(nodes.rewrite_query, deps=deps))
    graph.add_node("hybrid_retrieve", partial(nodes.hybrid_retrieve, deps=deps))
    graph.add_node("grade_relevance", partial(nodes.grade_relevance_node, deps=deps))
    graph.add_node("broaden_query", nodes.broaden_query)
    graph.add_node("assemble_context", nodes.assemble_context)
    graph.add_node("generate", partial(nodes.generate, deps=deps))
    graph.add_node("verify_citations", nodes.verify_citations)
    graph.add_node("refusal", nodes.refusal)
    graph.add_node("clarify", partial(nodes.clarify, deps=deps))

    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "rewrite_query")
    graph.add_edge("rewrite_query", "hybrid_retrieve")
    graph.add_edge("hybrid_retrieve", "grade_relevance")
    graph.add_conditional_edges(
        "grade_relevance",
        nodes.route_after_grade,
        ["assemble_context", "broaden_query", "clarify", "refusal"],
    )
    graph.add_edge("broaden_query", "hybrid_retrieve")
    graph.add_edge("assemble_context", "generate")
    graph.add_edge("generate", "verify_citations")
    graph.add_conditional_edges(
        "verify_citations",
        nodes.route_after_verify,
        ["generate", "refusal", END],
    )
    graph.add_edge("refusal", END)
    graph.add_edge("clarify", END)

    return graph.compile()


def build_deps_from_settings(settings=None) -> GraphDeps:
    from core.config import settings as default_settings
    from core.vector_store import client_from_settings
    from services.embeddings import EmbeddingClient
    from services.manifest import load_manifest
    from services.retrieval import HybridRetriever

    cfg = settings or default_settings
    manifest_path = ROOT / "data" / "sample_policies" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    client = client_from_settings(cfg)
    embedder = EmbeddingClient(
        api_key=cfg.gemini_api_key,
        model=cfg.embedding_model,
        max_retries=cfg.embedding_max_retries,
    )
    retriever = HybridRetriever.from_collection(client, embedder, cfg.qdrant_collection)

    llm = None
    if cfg.gemini_api_key:
        from services.llm import LLMClient

        llm = LLMClient(
            api_key=cfg.gemini_api_key,
            model=cfg.generation_model,
            max_retries=cfg.embedding_max_retries,
        )

    return GraphDeps(
        manifest=manifest,
        retriever=retriever,
        llm=llm,
        tau_low=cfg.tau_low,
        tau_high=cfg.tau_high,
        ambiguity_delta=cfg.ambiguity_delta,
        data_dir=manifest_path.parent,
    )


def invoke_chat(deps: GraphDeps, question: str, history: list[dict] | None = None) -> ChatState:
    graph = build_graph(deps)
    return graph.invoke(initial_state(question, history))
