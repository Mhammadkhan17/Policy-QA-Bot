import json

import httpx
import pytest
from core.config import Settings
from core.vector_store import count_points
from qdrant_client import QdrantClient
from services.embeddings import EmbeddingClient

DIM = 3072


@pytest.fixture
def settings() -> Settings:
    return Settings(gemini_api_key="test-key", qdrant_url=":memory:", qdrant_collection="policy_chunks")


@pytest.fixture
def recording_embedder():
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        inputs = body["input"]
        calls.append(list(inputs))
        # input_type check removed for Gemini API format
        data = [{"index": i, "embedding": [0.0] * DIM} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data})

    embedder = EmbeddingClient(
        api_key="test-key",
        model="test/model:free",
        transport=httpx.MockTransport(handler),
    )
    return embedder, calls


def test_seed_upserts_every_chunk(settings, data_dir, manifest_path, recording_embedder):
    from seed import run_seed

    embedder, calls = recording_embedder
    client = QdrantClient(location=":memory:")
    report = run_seed(settings, data_dir, manifest_path, client=client, embedder=embedder)

    assert report.documents == 11
    assert report.chunks >= 20
    assert count_points(client, "policy_chunks") == report.chunks
    assert sum(len(c) for c in calls) == report.chunks
    assert all(len(c) <= settings.embedding_batch_size for c in calls)

    points, _ = client.scroll("policy_chunks", limit=1, with_payload=True)
    payload = points[0].payload
    assert set(payload) == {
        "chunk_id",
        "doc_id",
        "family_id",
        "title",
        "version",
        "effective_date",
        "department",
        "section",
        "page",
        "text",
    }
    assert payload["chunk_id"].startswith(payload["doc_id"])
    assert payload["page"] is None
    assert payload["text"]
    assert isinstance(payload["version"], int)


def test_seed_is_idempotent(settings, data_dir, manifest_path, recording_embedder):
    from seed import run_seed

    embedder, _ = recording_embedder
    client = QdrantClient(location=":memory:")
    first = run_seed(settings, data_dir, manifest_path, client=client, embedder=embedder)
    second = run_seed(settings, data_dir, manifest_path, client=client, embedder=embedder)
    assert count_points(client, "policy_chunks") == first.chunks == second.chunks

    ids_first = {p.id for p in client.scroll("policy_chunks", limit=10_000)[0]}
    run_seed(settings, data_dir, manifest_path, client=client, embedder=embedder, recreate=True)
    ids_recreated = {p.id for p in client.scroll("policy_chunks", limit=10_000)[0]}
    assert ids_first == ids_recreated


def test_dry_run_makes_no_network_writes(settings, data_dir, manifest_path, recording_embedder):
    from seed import run_seed

    embedder, calls = recording_embedder
    client = QdrantClient(location=":memory:")
    report = run_seed(settings, data_dir, manifest_path, dry_run=True, client=client, embedder=embedder)
    assert report.dry_run is True
    assert report.chunks >= 20
    assert calls == []
    assert not client.collection_exists("policy_chunks")


def test_both_remote_work_versions_are_ingested(settings, data_dir, manifest_path, recording_embedder):
    from seed import run_seed

    embedder, _ = recording_embedder
    client = QdrantClient(location=":memory:")
    run_seed(settings, data_dir, manifest_path, client=client, embedder=embedder)
    points, _ = client.scroll("policy_chunks", limit=10_000, with_payload=True)
    versions = {p.payload["doc_id"] for p in points}
    assert "remote-work-v1" in versions
    assert "remote-work-v2" in versions
