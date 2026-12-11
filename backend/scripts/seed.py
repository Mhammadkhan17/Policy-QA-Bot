from __future__ import annotations

import argparse
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "api") not in sys.path:
    sys.path.insert(0, str(ROOT / "api"))

from core.config import Settings
from core.vector_store import (
    VECTOR_SIZE,
    client_from_settings,
    count_points,
    ensure_collection,
    upsert_points,
)
from qdrant_client.http.models import PointStruct
from services.chunking import Chunk, chunk_document, count_tokens
from services.embeddings import EmbeddingClient, EmbeddingError
from services.errors import IngestionError
from services.manifest import DocumentMeta, find_doc_file, load_manifest
from services.parsing import parse_document

UUID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "meridian-labs/policy-chunks")


@dataclass
class SeedReport:
    documents: int = 0
    chunks: int = 0
    token_counts: list[int] = field(default_factory=list)
    per_doc: list[str] = field(default_factory=list)
    dry_run: bool = False

    def summary(self) -> str:
        mode = "dry-run, nothing embedded or written" if self.dry_run else "upserted to Qdrant"
        if not self.token_counts:
            return f"{self.documents} documents, {self.chunks} chunks ({mode})"
        lo, hi = min(self.token_counts), max(self.token_counts)
        return (
            f"{self.documents} documents, {self.chunks} chunks, "
            f"tokens min/median/max {lo}/{sorted(self.token_counts)[len(self.token_counts) // 2]}/{hi} ({mode})"
        )


@dataclass
class PreparedChunk:
    text: str
    section: str
    meta: DocumentMeta


def prepare_chunks(data_dir: Path, manifest_path: Path) -> tuple[list[DocumentMeta], list[PreparedChunk], list[str]]:
    docs = load_manifest(manifest_path)
    prepared: list[PreparedChunk] = []
    per_doc: list[str] = []
    for meta in docs:
        path = find_doc_file(data_dir, meta.doc_id)
        sections = parse_document(path)
        chunks: list[Chunk] = chunk_document(meta.doc_id, sections)
        prepared.extend(PreparedChunk(text=c.text, section=c.section, meta=meta) for c in chunks)
        tokens = [count_tokens(c.text) for c in chunks]
        per_doc.append(
            f"  {meta.doc_id:<18} {len(chunks):>3} chunks  tokens {min(tokens)}-{max(tokens)}  ({path.name})"
        )
    return docs, prepared, per_doc


def build_points(prepared: list[PreparedChunk], vectors: list[list[float]]) -> list[PointStruct]:
    points: list[PointStruct] = []
    per_doc_counter: dict[str, int] = {}
    for item, vector in zip(prepared, vectors, strict=True):
        index = per_doc_counter.get(item.meta.doc_id, 0)
        per_doc_counter[item.meta.doc_id] = index + 1
        chunk_id = f"{item.meta.doc_id}#{index:03d}"
        payload = {
            "chunk_id": chunk_id,
            "doc_id": item.meta.doc_id,
            "family_id": item.meta.family_id,
            "title": item.meta.title,
            "version": item.meta.version,
            "effective_date": item.meta.effective_date.isoformat(),
            "department": item.meta.department,
            "section": item.section,
            "page": None,
            "text": item.text,
        }
        points.append(PointStruct(id=str(uuid.uuid5(UUID_NAMESPACE, chunk_id)), vector=vector, payload=payload))
    return points


def run_seed(
    settings: Settings,
    data_dir: Path,
    manifest_path: Path,
    *,
    recreate: bool = False,
    dry_run: bool = False,
    client=None,
    embedder: EmbeddingClient | None = None,
) -> SeedReport:
    docs, prepared, per_doc = prepare_chunks(data_dir, manifest_path)
    report = SeedReport(
        documents=len(docs),
        chunks=len(prepared),
        token_counts=[count_tokens(item.text) for item in prepared],
        per_doc=per_doc,
        dry_run=dry_run,
    )
    if dry_run:
        return report

    if client is None:
        client = client_from_settings(settings)
    ensure_collection(client, settings.qdrant_collection, size=VECTOR_SIZE, recreate=recreate)

    if embedder is None:
        embedder = EmbeddingClient(
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            max_retries=settings.embedding_max_retries,
        )
    vectors = embedder.embed_documents([item.text for item in prepared])
    if len(vectors) != len(prepared):
        raise EmbeddingError(f"got {len(vectors)} vectors for {len(prepared)} chunks")

    points = build_points(prepared, vectors)
    upsert_points(client, settings.qdrant_collection, points)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed Qdrant from data/sample_policies + manifest.yaml")
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    parser.add_argument("--dry-run", action="store_true", help="parse and chunk only; no network writes")
    args = parser.parse_args(argv)

    settings = Settings()
    data_dir = ROOT / "data" / "sample_policies"
    manifest_path = data_dir / "manifest.yaml"

    client = None
    try:
        if not args.dry_run and not settings.gemini_api_key:
            raise IngestionError("GEMINI_API_KEY is not set (use --dry-run to parse/chunk without it)")
        if not args.dry_run:
            client = client_from_settings(settings)
        report = run_seed(
            settings,
            data_dir,
            manifest_path,
            recreate=args.recreate,
            dry_run=args.dry_run,
            client=client,
        )
    except (IngestionError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for line in report.per_doc:
        print(line)
    if client is not None:
        total = count_points(client, settings.qdrant_collection)
        print(f"  collection {settings.qdrant_collection}: {total} points")
    print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
