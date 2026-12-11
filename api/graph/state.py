"""Chat path state schema (ARCHITECTURE, State schema)."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal, NotRequired, TypedDict

Status = Literal["answered", "refused", "clarify"]
GradeName = Literal["good", "weak", "ambiguous", "nothing"]


class HistoryTurn(TypedDict):
    content: str


class ChatState(TypedDict):
    question: str
    history: list[HistoryTurn]
    search_query: str
    as_of: date | None
    section_ref: tuple[str, str] | None
    hits: list[Any]
    dense_top1: float | None
    family_scores: list[tuple[str, float]]
    grade: GradeName | None
    close_families: list[str]
    context_blocks: list[dict]
    answer: str | None
    citations: list[dict]
    status: Status
    clarify_question: str | None
    retry_count: int
    broaden: bool
    generate_attempts: int
    verify_failure: NotRequired[str | None]
    input_error: NotRequired[str | None]


def initial_state(question: str, history: list[HistoryTurn] | None = None) -> ChatState:
    return {
        "question": question,
        "history": history or [],
        "search_query": question,
        "as_of": None,
        "section_ref": None,
        "hits": [],
        "dense_top1": None,
        "family_scores": [],
        "grade": None,
        "close_families": [],
        "context_blocks": [],
        "answer": None,
        "citations": [],
        "status": "answered",
        "clarify_question": None,
        "retry_count": 0,
        "broaden": False,
        "generate_attempts": 0,
        "verify_failure": None,
        "input_error": None,
    }
