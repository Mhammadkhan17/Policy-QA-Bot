from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

import pytest
from graph.builder import build_graph, invoke_chat
from graph.nodes import GraphDeps
from graph.state import initial_state
from langgraph.graph import END
from services.generation import REFUSAL_TEXT
from services.manifest import DocumentMeta
from services.retrieval import HybridHit, HybridResult, RetrievedChunk


@dataclass
class FakeRetriever:
    dense_top1: float | None = 0.6
    families: list[tuple[str, float]] = field(default_factory=lambda: [("remote", 0.6)])
    hits: list[HybridHit] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)

    def search(self, query, *, valid_ids, k=5, section_ref=None, candidates=None):
        self.calls.append(
            {"query": query, "k": k, "section_ref": section_ref, "valid_ids": valid_ids}
        )
        hits = self.hits or [
            HybridHit(
                chunk_id="remote#000",
                doc_id="remote_v2",
                family_id="remote",
                section="1.0",
                score=0.5,
                dense_score=self.dense_top1 if self.dense_top1 is not None else 0.0,
                payload={
                    "chunk_id": "remote#000",
                    "doc_id": "remote_v2",
                    "title": "Remote Work Policy",
                    "version": 2,
                    "effective_date": "2024-01-15",
                    "section": "1.0",
                    "page": None,
                    "text": "Employees may work remotely with manager approval.",
                },
            )
        ]
        dense = [
            RetrievedChunk(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                family_id=h.family_id,
                section=h.section,
                score=h.dense_score if h.dense_score is not None else 0.0,
                payload=h.payload,
            )
            for h in hits
        ]
        return HybridResult(
            hits=hits[:k],
            dense_hits=dense[:k],
            dense_top1=self.dense_top1,
        )


class FakeLLM:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = responses or []
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], *, temperature: float = 0.0) -> str:
        self.calls.append(messages)
        if self.responses:
            return self.responses.pop(0)
        return json_claims("Employees may work remotely with manager approval.", [1])


def json_claims(text: str, cite: list[int]) -> str:
    import json

    return json.dumps({"claims": [{"text": text, "cite": cite}]})


@pytest.fixture
def manifest() -> list[DocumentMeta]:
    return [
        DocumentMeta(
            doc_id="remote_v2",
            family_id="remote",
            title="Remote Work Policy",
            version=2,
            effective_date=date(2024, 1, 15),
            department="HR",
        ),
        DocumentMeta(
            doc_id="leave_v1",
            family_id="leave",
            title="Leave Policy",
            version=1,
            effective_date=date(2023, 6, 1),
            department="HR",
        ),
    ]


def make_deps(manifest, retriever, llm=None) -> GraphDeps:
    return GraphDeps(
        manifest=manifest,
        retriever=retriever,
        llm=llm,
        tau_low=0.25,
        tau_high=0.45,
        ambiguity_delta=0.05,
    )


def test_empty_input_refuses(manifest) -> None:
    deps = make_deps(manifest, FakeRetriever())
    state = invoke_chat(deps, "   ")
    assert state["status"] == "refused"
    assert state["answer"] == REFUSAL_TEXT


def test_nothing_grade_refuses_without_llm(manifest) -> None:
    deps = make_deps(manifest, FakeRetriever(dense_top1=0.1, families=[]))
    state = invoke_chat(deps, "something unknown about nothing")
    assert state["status"] == "refused"
    assert state["answer"] == REFUSAL_TEXT


def test_ambiguous_uses_template(manifest) -> None:
    hits = [
        HybridHit(
            chunk_id="remote#000",
            doc_id="remote_v2",
            family_id="remote",
            section="1.0",
            score=0.4,
            dense_score=0.4,
            payload={
                "chunk_id": "remote#000",
                "doc_id": "remote_v2",
                "title": "Remote Work Policy",
                "version": 2,
                "effective_date": "2024-01-15",
                "section": "1.0",
                "page": None,
                "text": "Employees may work remotely with manager approval.",
            },
        ),
        HybridHit(
            chunk_id="leave#000",
            doc_id="leave_v1",
            family_id="leave",
            section="2.0",
            score=0.39,
            dense_score=0.39,
            payload={
                "chunk_id": "leave#000",
                "doc_id": "leave_v1",
                "title": "Leave Policy",
                "version": 1,
                "effective_date": "2023-06-01",
                "section": "2.0",
                "page": None,
                "text": "Employees accrue paid leave each year.",
            },
        ),
    ]
    retriever = FakeRetriever(dense_top1=0.4, families=[("remote", 0.4), ("leave", 0.39)], hits=hits)
    deps = make_deps(manifest, retriever, llm=FakeLLM())
    state = invoke_chat(deps, "what about time off rules for staff?")
    assert state["status"] == "clarify"
    assert state["clarify_question"]
    assert "Remote Work Policy" in state["clarify_question"] or "Leave" in state["clarify_question"]


def test_weak_broadens_once_then_answers(manifest) -> None:
    retriever = FakeRetriever(dense_top1=0.35, families=[("remote", 0.35)])
    deps = make_deps(manifest, retriever, llm=FakeLLM())
    state = invoke_chat(deps, "Remote Work Policy: can I work remotely?")
    assert state["status"] == "answered"
    assert state["answer"]
    assert len(retriever.calls) == 2
    assert retriever.calls[1]["k"] == 10
    assert retriever.calls[1]["section_ref"] is None
    assert retriever.calls[1]["query"] == state["question"]


def test_good_path_answers_with_citations(manifest) -> None:
    deps = make_deps(manifest, FakeRetriever(dense_top1=0.6), llm=FakeLLM())
    state = invoke_chat(deps, "Remote Work Policy: can I work remotely?")
    assert state["status"] == "answered"
    assert state["answer"]
    assert state["citations"]


def test_llm_gate_refusal_skips_generation(manifest) -> None:
    llm = FakeLLM([json.dumps({"decision": "refuse", "reason": "not in context"})])
    deps = make_deps(manifest, FakeRetriever(dense_top1=0.6), llm=llm)
    state = invoke_chat(deps, "what is the stock option schedule?")
    assert state["status"] == "refused"
    assert state["answer"] == REFUSAL_TEXT
    assert len(llm.calls) == 1


def test_generate_drops_volunteered_other_policy_claims(manifest) -> None:
    hits = [
        HybridHit(
            chunk_id="travel#001",
            doc_id="travel_v1",
            family_id="travel",
            section="5. Meals while traveling",
            score=0.6,
            dense_score=0.4,
            payload={
                "chunk_id": "travel#001",
                "doc_id": "travel_v1",
                "family_id": "travel",
                "title": "Travel Policy",
                "version": 1,
                "effective_date": "2023-09-01",
                "section": "5. Meals while traveling",
                "page": None,
                "text": "The daily meal allowance is 60.",
            },
        ),
        HybridHit(
            chunk_id="expenses#004",
            doc_id="expenses_v1",
            family_id="expenses",
            section="Article 4 — Meals",
            score=0.59,
            dense_score=0.39,
            payload={
                "chunk_id": "expenses#004",
                "doc_id": "expenses_v1",
                "family_id": "expenses",
                "title": "Expense Reimbursement Policy",
                "version": 1,
                "effective_date": "2024-08-01",
                "section": "Article 4 — Meals",
                "page": None,
                "text": "The daily meal allowance is 75.",
            },
        ),
    ]
    generation = json.dumps(
        {"claims": [{"text": "The Travel Policy daily meal allowance is 60.", "cite": [1]}]}
    )
    llm = FakeLLM(
        [
            json.dumps({"decision": "answer", "reason": "supported"}),
            generation,
        ]
    )
    retriever = FakeRetriever(dense_top1=0.6, families=[("travel", 0.6)], hits=hits)
    deps = make_deps(manifest, retriever, llm=llm)
    state = invoke_chat(deps, "What is the daily meal allowance while traveling overnight on business?")
    assert state["status"] == "answered"
    assert [(c["doc_title"], c["section"]) for c in state["citations"]] == [
        ("Travel Policy", "5. Meals while traveling")
    ]
    assert "Expense Reimbursement Policy" not in llm.calls[1][1]["content"]


def test_llm_gate_answer_then_generates(manifest) -> None:
    llm = FakeLLM(
        [
            json.dumps({"decision": "answer", "reason": "supported"}),
            json_claims("Employees may work remotely with manager approval.", [1]),
        ]
    )
    deps = make_deps(manifest, FakeRetriever(dense_top1=0.6), llm=llm)
    state = invoke_chat(deps, "Remote Work Policy: can I work remotely?")
    assert state["status"] == "answered"
    assert state["answer"]
    assert len(llm.calls) == 2


def test_llm_gate_clarify_skips_generation(manifest) -> None:
    llm = FakeLLM([json.dumps({"decision": "clarify", "reason": "ambiguous"})])
    deps = make_deps(manifest, FakeRetriever(dense_top1=0.6), llm=llm)
    state = invoke_chat(deps, "how much leave do I get?")
    assert state["status"] == "clarify"
    assert state["clarify_question"]
    assert len(llm.calls) == 1


def test_invalid_gate_response_falls_back_to_scores(manifest) -> None:
    llm = FakeLLM(
        [
            "not json",
            json_claims("Employees may work remotely with manager approval.", [1]),
        ]
    )
    deps = make_deps(manifest, FakeRetriever(dense_top1=0.6), llm=llm)
    state = invoke_chat(deps, "Remote Work Policy: can I work remotely?")
    assert state["status"] == "answered"
    assert len(llm.calls) == 2


def test_as_of_filters_manifest(manifest) -> None:
    retriever = FakeRetriever(dense_top1=0.6)
    deps = make_deps(manifest, retriever, llm=FakeLLM())
    state = invoke_chat(deps, "Remote Work Policy as of 2023-06-01: leave rules?")
    assert state["as_of"] == date(2023, 6, 1)
    assert retriever.calls
    assert retriever.calls[0]["valid_ids"] == {"leave_v1"}


def test_route_after_verify_uses_end() -> None:
    from graph.nodes import route_after_verify

    assert (
        route_after_verify({"status": "answered", "answer": "x", "generate_attempts": 1})
        == END
    )
    assert route_after_verify({"status": "refused", "generate_attempts": 2}) == "refusal"
    assert route_after_verify({"status": "refused", "generate_attempts": 1}) == "generate"


def test_build_graph_compiles(manifest) -> None:
    graph = build_graph(make_deps(manifest, FakeRetriever()))
    assert graph is not None


def test_initial_state_defaults() -> None:
    state = initial_state("q")
    assert state["status"] == "answered"
    assert state["hits"] == []
    assert state["generate_attempts"] == 0
