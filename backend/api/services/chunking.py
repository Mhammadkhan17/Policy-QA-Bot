from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from services.errors import IngestionError
from services.parsing import Section

TARGET_MIN = 300
TARGET_MAX = 350
HARD_MIN = 200
HARD_MAX = 450

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    section: str
    chunk_index: int


@lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text, disallowed_special=()))


def _breadcrumb(section: Section) -> str:
    path = [part for part in section.heading_path if part]
    return " > ".join(path) if path else ""


def _payload_section(section: Section) -> str:
    path = [part for part in section.heading_path if part]
    return " > ".join(path[1:]) if len(path) > 1 else ""


def _split_long_body(text: str, doc_id: str, heading: str) -> list[str]:
    pieces: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for para in paragraphs:
        if count_tokens(para) <= HARD_MAX:
            pieces.append(para)
            continue
        sentences = [s for s in _SENTENCE_RE.split(para) if s.strip()]
        current = ""
        for sentence in sentences:
            candidate = f"{current} {sentence}".strip()
            if current and count_tokens(candidate) > TARGET_MAX:
                pieces.append(current)
                current = sentence
            else:
                current = candidate
            if count_tokens(current) > TARGET_MAX:
                raise IngestionError(
                    f"{doc_id}: unsplittable text in section {heading!r} exceeds {TARGET_MAX} tokens"
                )
        if current:
            pieces.append(current)
    return pieces


def _attach_intro(sections: list[Section]) -> list[Section]:
    """Fold a title-only section's body into the first child section so chunks
    start at a real section and citations get a meaningful `section` value."""
    if len(sections) >= 2:
        first = sections[0]
        first_path = [p for p in first.heading_path if p]
        second = sections[1]
        if len(first_path) == 1 and len([p for p in second.heading_path if p]) > 1:
            child = Section(
                level=second.level,
                heading=second.heading,
                heading_path=list(second.heading_path),
                text=f"{first.text}\n\n{second.text}",
            )
            return [child, *sections[2:]]
    return sections


def chunk_document(doc_id: str, sections: list[Section]) -> list[Chunk]:
    sections = _attach_intro(sections)
    segments: list[tuple[Section, str]] = []
    for section in sections:
        if count_tokens(section.text) > HARD_MAX:
            for piece in _split_long_body(section.text, doc_id, section.heading):
                segments.append((section, piece))
        else:
            segments.append((section, section.text))

    def segment_text(section: Section, body: str) -> str:
        crumb = _breadcrumb(section)
        return f"{crumb}\n\n{body}" if crumb else body

    def _group_text(group: list[tuple[Section, str]]) -> str:
        return "\n\n".join(segment_text(s, b) for s, b in group)

    groups: list[list[tuple[Section, str]]] = []
    current: list[tuple[Section, str]] = []
    for segment in segments:
        if current:
            candidate = _group_text([*current, segment])
            if count_tokens(candidate) <= TARGET_MAX:
                current.append(segment)
                continue
        if current:
            groups.append(current)
            current = []
        current.append(segment)
    if current:
        groups.append(current)

    merged: list[list[tuple[Section, str]]] = []
    for group in groups:
        if merged and count_tokens(_group_text(group)) < HARD_MIN:
            combined = _group_text(merged[-1]) + "\n\n" + _group_text(group)
            if count_tokens(combined) <= HARD_MAX:
                merged[-1].extend(group)
                continue
        merged.append(group)

    for i in range(len(merged) - 1, 0, -1):
        while count_tokens(_group_text(merged[i])) < HARD_MIN and len(merged[i - 1]) > 1:
            candidate_current = [merged[i - 1][-1], *merged[i]]
            if count_tokens(_group_text(candidate_current)) > HARD_MAX:
                break
            if count_tokens(_group_text(merged[i - 1][:-1])) < HARD_MIN:
                break
            merged[i - 1] = merged[i - 1][:-1]
            merged[i] = candidate_current

    chunks: list[Chunk] = []
    problems: list[str] = []
    for idx, group in enumerate(merged):
        text = _group_text(group)
        tokens = count_tokens(text)
        if tokens < HARD_MIN or tokens > HARD_MAX:
            problems.append(f"chunk {idx}: {tokens} tokens (allowed {HARD_MIN}-{HARD_MAX})")
        chunks.append(Chunk(text=text, section=_payload_section(group[0][0]), chunk_index=idx))
    if problems:
        raise IngestionError(f"{doc_id}: chunk(s) outside {HARD_MIN}-{HARD_MAX} token bounds — " + "; ".join(problems))
    return chunks
