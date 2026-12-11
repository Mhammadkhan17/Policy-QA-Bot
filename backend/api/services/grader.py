"""Relevance grading: score-based guardrail, no LLM (ARCHITECTURE, grade_relevance).

Statuses map onto the graph's branches:
  nothing    -> refusal (fixed string, no LLM call)
  ambiguous  -> clarify (template from close families)
  good       -> generate
  weak       -> broaden_query once, then re-grade
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from services.query import family_named_in

Status = Literal["good", "weak", "ambiguous", "nothing"]


@dataclass(frozen=True)
class Grade:
    status: Status
    close_families: tuple[str, ...] = ()


def family_best_scores(dense_hits) -> list[tuple[str, float]]:
    """Best raw dense score per family_id from the dense top-k hits."""
    best: dict[str, float] = {}
    for hit in dense_hits:
        family = getattr(hit, "family_id", None) or (hit.get("family_id") if isinstance(hit, dict) else "")
        score = getattr(hit, "score", None) if not isinstance(hit, dict) else hit.get("score")
        if not family or score is None:
            continue
        if family not in best or score > best[family]:
            best[family] = float(score)
    return sorted(best.items(), key=lambda pair: pair[1], reverse=True)


def grade_relevance(
    dense_top1: float | None,
    family_scores: list[tuple[str, float]],
    *,
    question: str,
    docs,
    section_ref: tuple[str, str] | None,
    tau_low: float,
    tau_high: float,
    delta: float,
) -> Grade:
    if dense_top1 is None or dense_top1 < tau_low:
        return Grade("nothing")

    if section_ref is None and not family_named_in(question, docs):
        close = sorted(
            (
                (family, score)
                for family, score in family_scores
                if score >= tau_low and (dense_top1 - score) < delta
            ),
            key=lambda pair: (-pair[1], pair[0]),
        )
        if len(close) >= 2:
            return Grade("ambiguous", tuple(family for family, _ in close))

    if dense_top1 >= tau_high:
        return Grade("good")
    return Grade("weak")
