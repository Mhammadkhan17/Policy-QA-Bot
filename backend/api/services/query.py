"""Code-side query extraction for as-of dates and section references.

Regex + date parsing only; when date words are present and the regex cannot
resolve a year, `needs_llm` is set and the graph's rewrite node may call the
LLM (docs/ARCHITECTURE.md, rewrite_query). Never raises on odd input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_MONTH_PATTERN = "|".join(_MONTHS)

_ISO_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_MONTH_DAY_YEAR_RE = re.compile(
    rf"\b(?:as of\s+)?({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_DAY_MONTH_YEAR_RE = re.compile(
    rf"\b(?:as of\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\s+(\d{{4}})\b", re.IGNORECASE
)
_MONTH_YEAR_RE = re.compile(rf"\b(?:as of|in|of)\s+({_MONTH_PATTERN})\s+(\d{{4}})\b", re.IGNORECASE)
_BARE_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_PATTERN})\s+(\d{{4}})\b", re.IGNORECASE)
_END_OF_YEAR_RE = re.compile(r"\b(?:end of|by the end of)\s+(\d{4})\b", re.IGNORECASE)
_MID_YEAR_RE = re.compile(r"\b(?:mid|middle of)-?(\d{4})\b", re.IGNORECASE)
_BEFORE_YEAR_RE = re.compile(r"\bbefore\s+(\d{4})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:as of|in|of|by)\s+(\d{4})\b", re.IGNORECASE)
_YEAR_WORD_RE = re.compile(r"\b(?:last|next|this)\s+(?:year|month|week)\b", re.IGNORECASE)
_MONTH_WORD_RE = re.compile(rf"\b(?:{_MONTH_PATTERN})\b", re.IGNORECASE)

_ARTICLE_RE = re.compile(r"\barticle\s+(\d+(?:\.\d+)*)", re.IGNORECASE)
_SECTION_RE = re.compile(r"\bsection\s+(\d+(?:\.\d+)*)", re.IGNORECASE)
_LEADING_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.")


@dataclass(frozen=True)
class AsOfResult:
    date: date | None = None
    needs_llm: bool = False


def _norm_num(raw: str) -> str:
    return ".".join(str(int(part)) for part in raw.split("."))


def extract_as_of(question: str) -> AsOfResult:
    m = _ISO_RE.search(question)
    if m:
        return AsOfResult(date.fromisoformat(m.group(1)))

    m = _MONTH_DAY_YEAR_RE.search(question)
    if m:
        month = _MONTHS[m.group(1).lower()]
        return AsOfResult(date(int(m.group(3)), month, int(m.group(2))))

    m = _DAY_MONTH_YEAR_RE.search(question)
    if m:
        month = _MONTHS[m.group(2).lower()]
        return AsOfResult(date(int(m.group(3)), month, int(m.group(1))))

    m = _MONTH_YEAR_RE.search(question) or _BARE_MONTH_YEAR_RE.search(question)
    if m:
        month = _MONTHS[m.group(1).lower()]
        return AsOfResult(date(int(m.group(2)), month, 1))

    m = _END_OF_YEAR_RE.search(question)
    if m:
        return AsOfResult(date(int(m.group(1)), 12, 31))

    m = _MID_YEAR_RE.search(question)
    if m:
        return AsOfResult(date(int(m.group(1)), 7, 1))

    m = _BEFORE_YEAR_RE.search(question)
    if m:
        return AsOfResult(date(int(m.group(1)) - 1, 12, 31))

    m = _YEAR_RE.search(question)
    if m:
        return AsOfResult(date(int(m.group(1)), 12, 31))

    if _MONTH_WORD_RE.search(question) or _YEAR_WORD_RE.search(question):
        return AsOfResult(needs_llm=True)
    return AsOfResult()


def extract_section_ref(question: str) -> tuple[str, str] | None:
    """Return ("article", "6") / ("section", "3") style refs, normalized."""
    m = _ARTICLE_RE.search(question)
    if m:
        return ("article", _norm_num(m.group(1)))
    m = _SECTION_RE.search(question)
    if m:
        return ("section", _norm_num(m.group(1)))
    return None


def section_matches(section: str, ref: tuple[str, str] | None) -> bool:
    """Whether a chunk's section label carries the extracted reference."""
    if ref is None or not section:
        return False
    kind, num = ref
    if kind == "article":
        found = _ARTICLE_RE.search(section)
        return bool(found) and _norm_num(found.group(1)) == num
    found = _LEADING_NUM_RE.match(section.strip())
    return bool(found) and _norm_num(found.group(1)) == num


def family_named_in(question: str, docs) -> bool:
    """True when the question names a manifest family (id or title words)."""
    lowered = question.lower()
    families: dict[str, None] = {}
    for doc in docs:
        families[doc.family_id.replace("-", " ").lower()] = None
        title = doc.title.lower().removesuffix(" policy").strip()
        families[title] = None
    return any(re.search(rf"\b{re.escape(key)}\b", lowered) for key in families if key)


_FOLLOWUP_RE = re.compile(
    r"^(it|this|that|they|them|those|these|what about|how about|and (the|what|how|why)|also|then|okay|ok)\b",
    re.IGNORECASE,
)
_LEAD_RE = re.compile(
    r"^(what|how|why|when|where|who|which|can|could|does|do|did|is|are|was|were|should|may|will|would|explain|list|summarize)\b",
    re.IGNORECASE,
)


def looks_like_followup(question: str, history: list) -> bool:
    """True when history exists and the question reads as a follow-up (ADR-0006)."""
    if not history:
        return False
    q = question.strip()
    if not q:
        return False
    if _FOLLOWUP_RE.search(q):
        return True
    # short utterance that does not open with a fresh question lead-in
    return len(q) < 40 and not _LEAD_RE.search(q)
