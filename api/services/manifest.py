from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import yaml

from services.errors import IngestionError

DOC_SUFFIXES = (".md", ".docx", ".pdf")


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    family_id: str
    title: str
    version: int
    effective_date: date
    department: str


def load_manifest(path: Path) -> list[DocumentMeta]:
    if not path.exists():
        raise IngestionError(f"manifest not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise IngestionError(f"manifest must be a non-empty YAML list: {path}")

    docs: list[DocumentMeta] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise IngestionError(f"manifest entry {i} is not a mapping")
        missing = {"doc_id", "family_id", "title", "version", "effective_date", "department"} - item.keys()
        if missing:
            raise IngestionError(f"manifest entry {i} missing fields: {sorted(missing)}")
        doc_id = str(item["doc_id"])
        if doc_id in seen:
            raise IngestionError(f"duplicate doc_id in manifest: {doc_id}")
        seen.add(doc_id)

        raw_date = item["effective_date"]
        if isinstance(raw_date, datetime):
            effective = raw_date.date()
        elif isinstance(raw_date, date):
            effective = raw_date
        elif isinstance(raw_date, str):
            try:
                effective = date.fromisoformat(raw_date)
            except ValueError as exc:
                raise IngestionError(f"{doc_id}: invalid effective_date {raw_date!r}") from exc
        else:
            raise IngestionError(f"{doc_id}: invalid effective_date {raw_date!r}")

        version = item["version"]
        if not isinstance(version, int) or version < 1:
            raise IngestionError(f"{doc_id}: version must be a positive integer, got {version!r}")

        docs.append(
            DocumentMeta(
                doc_id=doc_id,
                family_id=str(item["family_id"]),
                title=str(item["title"]),
                version=version,
                effective_date=effective,
                department=str(item["department"]),
            )
        )
    return docs


def find_doc_file(data_dir: Path, doc_id: str) -> Path:
    matches = [data_dir / f"{doc_id}{suffix}" for suffix in DOC_SUFFIXES]
    existing = [p for p in matches if p.exists()]
    if not existing:
        raise IngestionError(f"no corpus file found for doc_id {doc_id!r} in {data_dir}")
    if len(existing) > 1:
        raise IngestionError(f"multiple corpus files for doc_id {doc_id!r}: {[p.name for p in existing]}")
    return existing[0]


def valid_doc_ids(docs: list[DocumentMeta], as_of: date | None = None) -> set[str]:
    reference = as_of if as_of is not None else date.today()
    newest: dict[str, DocumentMeta] = {}
    for doc in docs:
        if doc.effective_date > reference:
            continue
        current = newest.get(doc.family_id)
        if current is None or (doc.effective_date, doc.version) > (current.effective_date, current.version):
            newest[doc.family_id] = doc
    return {doc.doc_id for doc in newest.values()}
