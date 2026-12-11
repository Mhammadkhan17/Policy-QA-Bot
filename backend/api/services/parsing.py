from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from services.errors import IngestionError

_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_DECOR_RE = re.compile(r"[*_`]")


@dataclass
class Section:
    level: int
    heading: str
    heading_path: list[str] = field(default_factory=list)
    text: str = ""


def parse_document(path: Path) -> list[Section]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return _parse_markdown(path.read_text(encoding="utf-8"))
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix == ".pdf":
        return _parse_pdf(path)
    raise IngestionError(f"unsupported document type: {path.name}")


def _clean_heading(raw: str) -> str:
    return _MD_DECOR_RE.sub("", raw).strip()


def _parse_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[str] = []
    current_heading = ""
    current_level = 0
    current_path: list[str] = []
    body_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            sections.append(
                Section(level=current_level, heading=current_heading, heading_path=list(current_path), text=body)
            )
        body_lines.clear()

    for line in text.splitlines():
        match = _ATX_RE.match(line)
        if match:
            flush()
            current_level = len(match.group(1))
            current_heading = _clean_heading(match.group(2))
            del stack[current_level - 1 :]
            stack.append(current_heading)
            current_path = list(stack)
        else:
            body_lines.append(line.rstrip())
    flush()

    if not sections:
        raise IngestionError("document produced no sections")
    return sections


def _parse_docx(path: Path) -> list[Section]:
    from docx import Document

    doc = Document(path)
    heading_marks: list[tuple[int, str]] = []
    bodies: list[list[str]] = []
    preamble: list[str] = []

    for para in doc.paragraphs:
        style = para.style.name if para.style is not None else ""
        text = para.text.strip()
        if style in {"Title", "Heading 1"}:
            heading_marks.append((1, text))
            bodies.append([])
        elif re.fullmatch(r"Heading \d+", style):
            heading_marks.append((int(style.split()[1]), text))
            bodies.append([])
        elif text:
            if heading_marks:
                bodies[-1].append(text)
            else:
                preamble.append(text)

    if not heading_marks:
        raise IngestionError(f"no headings found in {path.name}")
    if preamble:
        bodies[0] = ["\n".join(preamble), *bodies[0]]
    return _assemble(heading_marks, bodies)


def _parse_pdf(path: Path) -> list[Section]:
    import contextlib
    import io

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        import pymupdf4llm

        markdown = pymupdf4llm.to_markdown(str(path))
    return _parse_markdown(markdown)


def _assemble(heading_marks: list[tuple[int, str]], bodies: list[list[str]]) -> list[Section]:
    sections: list[Section] = []
    stack: list[str] = []
    for idx, (level, heading) in enumerate(heading_marks):
        del stack[level - 1 :]
        if heading:
            stack.append(heading)
        body = "\n".join(bodies[idx]).strip()
        if body:
            sections.append(Section(level=level, heading=heading, heading_path=list(stack), text=body))
    if not sections:
        raise IngestionError("document produced no sections")
    return sections
