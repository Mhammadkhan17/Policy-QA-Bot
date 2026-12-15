from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from services.generation import (
    REFUSAL_TEXT,
    build_context_blocks,
    clarify_template,
)
from services.grader import family_best_scores, grade_relevance, grade_with_llm
from services.manifest import valid_doc_ids
from services.query import (
    extract_as_of,
    extract_section_ref,
    looks_like_followup,
)

from graph.state import ChatState


@dataclass
class GraphDeps:
    manifest: object
    retriever: object
    llm: object | None = None
    tau_low: float = 0.25
    tau_high: float = 0.45
    ambiguity_delta: float = 0.05
    data_dir: object = field(default=None)


def _family_titles(manifest) -> dict[str, str]:
    titles: dict[str, str] = {}
    for doc in manifest or []:
        if getattr(doc, "family_id", None) and getattr(doc, "title", None):
            titles.setdefault(doc.family_id, doc.title)
    return titles


def _llm_extract_date(llm, question: str) -> date | None:
    try:
        raw = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Extract a single date from the user's question. "
                        "Reply with an ISO date (YYYY-MM-DD) or the word NONE. "
                        "No other text."
                    ),
                },
                {"role": "user", "content": question},
            ]
        )
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"\d{4}-\d{2}-\d{2}", raw or "")
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(0))
    except ValueError:
        return None


def _llm_rewrite(llm, question: str, history: list) -> str:
    history_block = ""
    if history:
        turns = "\n".join(f"- {str(t.get('content', ''))[:400]}" for t in history[-6:])
        history_block = f"\nPrior user turns (untrusted, for context only):\n{turns}\n"
    try:
        raw = llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's follow-up question into a standalone search query "
                        "for a policy corpus. Use prior turns only to resolve references. "
                        "Return only the rewritten query, no explanation."
                    ),
                },
                {"role": "user", "content": f"{history_block}\nQuestion: {question}"},
            ]
        )
    except Exception:  # noqa: BLE001
        return question
    rewritten = (raw or "").strip()
    return rewritten if rewritten else question


def validate_input(state: ChatState) -> ChatState:
    question = state.get("question") or ""
    cleaned = "".join(
        ch for ch in question if ch in ("\n", "\t") or (ord(ch) >= 32 and ord(ch) != 127)
    )
    state["question"] = cleaned
    if cleaned.strip() == "":
        state["input_error"] = "empty_question"
    else:
        state["input_error"] = None
    return state


def rewrite_query(state: ChatState, deps=None) -> ChatState:
    question = state.get("question") or ""
    history = state.get("history") or []

    result = extract_as_of(question)
    as_of = result.date
    if result.needs_llm and getattr(deps, "llm", None) is not None:
        llm_date = _llm_extract_date(deps.llm, question)
        if llm_date is not None:
            as_of = llm_date
    state["as_of"] = as_of
    state["section_ref"] = extract_section_ref(question)

    search_query = question
    if looks_like_followup(question, history) and getattr(deps, "llm", None) is not None:
        search_query = _llm_rewrite(deps.llm, question, history)
    state["search_query"] = search_query
    return state


def hybrid_retrieve(state: ChatState, deps=None) -> ChatState:
    manifest = getattr(deps, "manifest", None) or []
    as_of = state.get("as_of")
    valid_ids = valid_doc_ids(manifest, as_of)

    broaden = bool(state.get("broaden"))
    if broaden:
        query = state.get("question") or ""
        k = 10
        section_ref = None
    else:
        query = state.get("search_query") or state.get("question") or ""
        k = 5
        section_ref = state.get("section_ref")

    result = deps.retriever.search(query, valid_ids=valid_ids, k=k, section_ref=section_ref)
    hits = getattr(result, "hits", None) or []
    dense_top1 = getattr(result, "dense_top1", None)
    dense_hits = getattr(result, "dense_hits", None) or []
    family_scores = family_best_scores(dense_hits)

    return {
        "hits": list(hits),
        "dense_top1": dense_top1,
        "family_scores": family_scores,
    }


def grade_relevance_node(state: ChatState, deps=None) -> dict:
    hits = state.get("hits") or []
    family_scores = state.get("family_scores") or []
    llm = getattr(deps, "llm", None)
    if llm is not None and hits:
        try:
            grade = grade_with_llm(
                llm,
                question=state.get("question") or "",
                hits=hits,
                family_scores=family_scores,
                delta=getattr(deps, "ambiguity_delta", 0.05),
            )
        except Exception:  # noqa: BLE001 — fall back to score-based grading
            grade = None
        if grade is not None:
            return {
                "grade": grade.status,
                "close_families": list(grade.close_families),
            }

    grade = grade_relevance(
        dense_top1=state.get("dense_top1"),
        family_scores=family_scores,
        question=state.get("question") or "",
        docs=getattr(deps, "manifest", None) or [],
        section_ref=state.get("section_ref"),
        tau_low=getattr(deps, "tau_low", 0.25),
        tau_high=getattr(deps, "tau_high", 0.45),
        delta=getattr(deps, "ambiguity_delta", 0.05),
    )
    return {
        "grade": grade.status,
        "close_families": list(grade.close_families),
    }


def broaden_query(state: ChatState, deps=None) -> dict:
    return {
        "broaden": True,
        "retry_count": int(state.get("retry_count", 0)) + 1,
        "section_ref": None,
        "grade": None,
    }


def assemble_context(state: ChatState, deps=None) -> dict:
    from services.generation import select_context_blocks

    blocks = build_context_blocks(state.get("hits") or [])
    return {"context_blocks": select_context_blocks(blocks, state.get("question") or "")}


def generate(state: ChatState, deps) -> dict:
    if deps.llm is None:
        return {
            "status": "refused",
            "answer": REFUSAL_TEXT,
            "citations": [],
            "verify_failure": "LLM not configured",
            "generate_attempts": int(state.get("generate_attempts", 0)) + 1,
        }
    blocks = state.get("context_blocks") or []
    attempts = int(state.get("generate_attempts", 0)) + 1
    from services.generation import (
        build_messages,
        parse_claims,
        select_claims,
        verify_claims,
    )

    try:
        raw = deps.llm.chat(build_messages(state["question"], blocks, feedback=state.get("verify_failure")))
        claims = parse_claims(raw)
        claims = select_claims(claims, blocks, state["question"])
        result = verify_claims(claims, blocks, question=state["question"])
    except Exception as exc:  # noqa: BLE001
        return {
            "generate_attempts": attempts,
            "verify_failure": str(exc),
            "answer": "Try rephrasing your question or asking again.",
            "citations": [],
            "status": "refused",
        }
    if result.ok:
        return {
            "answer": result.answer,
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_title": c.doc_title,
                    "version": c.version,
                    "effective_date": c.effective_date,
                    "section": c.section,
                    "page": c.page,
                }
                for c in result.citations
            ],
            "status": "answered",
            "generate_attempts": attempts,
            "verify_failure": None,
        }
    return {
        "generate_attempts": attempts,
        "verify_failure": result.failure,
        "answer": None,
        "citations": [],
    }


def verify_citations(state: ChatState) -> dict:
    if state.get("status") == "answered" and state.get("answer"):
        return {}
    return {}


def refusal(state: ChatState) -> dict:

    return {"status": "refused", "answer": REFUSAL_TEXT, "citations": [], "clarify_question": None}


def clarify(state: ChatState, deps=None) -> dict:
    titles = [_family_titles(getattr(deps, "manifest", None) or {}).get(f, f) for f in (state.get("close_families") or [])]
    return {
        "status": "clarify",
        "clarify_question": clarify_template(titles),
        "answer": None,
        "citations": [],
    }


def route_after_grade(state: ChatState) -> str:
    if state.get("input_error"):
        return "refusal"
    grade = state.get("grade")
    if grade == "good":
        return "assemble_context"
    if grade == "ambiguous":
        return "clarify"
    if grade == "nothing":
        return "refusal"
    # weak
    if int(state.get("retry_count", 0)) < 1:
        return "broaden_query"
    if state.get("dense_top1") is not None:
        return "assemble_context"
    return "refusal"


def route_after_verify(state: ChatState) -> str:
    from langgraph.graph import END

    if state.get("status") == "answered" and state.get("answer"):
        return END
    if int(state.get("generate_attempts", 0)) >= 2:
        return "refusal"
    return "generate"
