"""POST /api/chat — buffered LangGraph chat path (ADR-0001, ADR-0006)."""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from core.config import settings
from fastapi import APIRouter, Depends, HTTPException
from graph.builder import build_deps_from_settings, invoke_chat
from pydantic import BaseModel, Field

logger = logging.getLogger("policy_qa.chat")

router = APIRouter(prefix="/api", tags=["chat"])

_deps_cache: object | None = None


def get_deps():
    global _deps_cache
    if _deps_cache is None:
        try:
            _deps_cache = build_deps_from_settings(settings)
        except Exception as exc:
            logger.exception("failed to build chat deps")
            raise HTTPException(
                status_code=503,
                detail=f"upstream unavailable: {exc}",
            ) from exc
    return _deps_cache


def reset_deps() -> None:
    """Test hook — drop the cached graph dependencies."""
    global _deps_cache
    _deps_cache = None


class HistoryItem(BaseModel):
    content: str = Field(min_length=0, max_length=400)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[HistoryItem] = Field(default_factory=list, max_length=6)


class CitationModel(BaseModel):
    chunk_id: str
    doc_title: str
    version: int | str | None = None
    effective_date: str
    section: str
    page: int | None = None


class ChatResponse(BaseModel):
    answer: str | None
    citations: list[CitationModel]
    status: Literal["answered", "refused", "clarify"]
    clarify_question: str | None = None


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, deps: Annotated[Any, Depends(get_deps)]) -> ChatResponse:
    if settings.demo_paused:
        raise HTTPException(status_code=503, detail="The demo is paused for maintenance.")
    try:
        history = [{"content": item.content} for item in payload.history]
        state = invoke_chat(deps, payload.question, history)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("chat pipeline failed")
        raise HTTPException(status_code=503, detail=f"upstream unavailable: {exc}") from exc

    status = state.get("status", "refused")
    if status not in ("answered", "refused", "clarify"):
        status = "refused"
    return ChatResponse(
        answer=state.get("answer"),
        citations=state.get("citations") or [],
        status=status,
        clarify_question=state.get("clarify_question"),
    )
