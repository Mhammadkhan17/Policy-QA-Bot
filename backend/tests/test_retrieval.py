import json
import math

import httpx
import pytest
from core.config import Settings
from core.vector_store import ensure_collection
from qdrant_client import QdrantClient
from qdrant_client.http import models
from services.embeddings import EmbeddingClient
from services.retrieval import HybridRetriever, RetrievedChunk, rrf_fuse, search_dense

DIM = 4096
COLLECTION = "policy_chunks"


def _unit(*values: float) -> list[float]:
    vec = [0.0] * DIM
    for i, v in enumerate(values):
        vec[i] = v
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _point(pid: int, vec: list[float], chunk_id: str, doc_id: str, section: str, text: str = "") -> models.PointStruct:
    return models.PointStruct(
        id=pid,
        vector=vec,
        payload={
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "family_id": doc_id.rsplit("-", 1)[0],
            "section": section,
            "text": text or f"text for {chunk_id}",
        },
    )


@pytest.fixture
def seeded_client():
    client = QdrantClient(location=":memory:")
    ensure_collection(client, COLLECTION, size=DIM)
    points = [
        _point(1, _unit(1.0), "a#000", "doc-a", "1. One", "alpha shared term"),
        _point(2, _unit(0.0, 1.0), "b#000", "doc-b", "2. Two", "shared term beta"),
        _point(3, _unit(0.7, 0.7), "c#000", "doc-c", "3. Three", "gamma"),
        _point(4, _unit(0.9, 0.1), "a#001", "doc-a", "Article 6 — Receipts", "shared term receipts"),
        _point(
            5,
            _unit(0.1, 0.1, 0.9),
            "d#000",
            "doc-d",
            "Article 4 — Meals",
            "Doc D > Article 4 — Meals\n\nshared term\n\nDoc D > Article 6 — Receipts\n\nreceipts",
        ),
    ]
    client.upsert(collection_name=COLLECTION, points=points, wait=True)
    return client


@pytest.fixture
def embedder():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        n = len(body["input"])
        # input_type check removed for Gemini API format
        return httpx.Response(200, json={"data": [{"index": i, "embedding": _unit(1.0)} for i in range(n)]})

    return EmbeddingClient(api_key="test-key", model="test/model:free", transport=httpx.MockTransport(handler))


@pytest.fixture
def retriever(seeded_client, embedder):
    return HybridRetriever.from_collection(seeded_client, embedder, COLLECTION)


# --- dense search (unchanged contract) ---------------------------------------


def test_search_filters_by_valid_doc_ids(seeded_client, embedder):
    hits = search_dense(seeded_client, embedder, "anything", collection=COLLECTION, valid_ids={"doc-b"}, k=5)
    assert [h.doc_id for h in hits] == ["doc-b"]
    assert hits[0].section == "2. Two"
    assert hits[0].chunk_id == "b#000"
    assert hits[0].family_id == "doc"
    assert hits[0].score == pytest.approx(0.0, abs=1e-5)


def test_search_orders_by_score(seeded_client, embedder):
    hits = search_dense(seeded_client, embedder, "q", collection=COLLECTION, valid_ids={"doc-a", "doc-b", "doc-c"}, k=5)
    assert [h.doc_id for h in hits] == ["doc-a", "doc-a", "doc-c", "doc-b"]
    assert hits[0].score >= hits[1].score >= hits[2].score >= hits[3].score


def test_search_respects_k(seeded_client, embedder):
    hits = search_dense(seeded_client, embedder, "q", collection=COLLECTION, valid_ids={"doc-a", "doc-b", "doc-c"}, k=2)
    assert len(hits) == 2


def test_search_empty_valid_ids_returns_nothing(seeded_client, embedder):
    assert search_dense(seeded_client, embedder, "q", collection=COLLECTION, valid_ids=set(), k=5) == []


def test_search_missing_collection_returns_nothing(embedder):
    client = QdrantClient(location=":memory:")
    assert search_dense(client, embedder, "q", collection="nope", valid_ids={"doc-a"}, k=5) == []


def test_search_empty_valid_ids_makes_no_embedding_call(embedder):
    calls = {"n": 0}
    original = embedder.embed_query

    def counting(query: str) -> list[float]:
        calls["n"] += 1
        return original(query)

    embedder.embed_query = counting  # type: ignore[method-assign]
    client = QdrantClient(location=":memory:")
    search_dense(client, embedder, "q", collection=COLLECTION, valid_ids=set(), k=5)
    assert calls["n"] == 0


def test_settings_collection_name_is_used():
    settings = Settings(openrouter_api_key="k")
    assert settings.qdrant_collection == "policy_chunks"


# --- RRF ---------------------------------------------------------------------


def test_rrf_prefers_ids_in_both_lists():
    ordered, scores = rrf_fuse([["a", "b"], ["b", "c"]])
    assert ordered[0] == "b"
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]


def test_rrf_tie_breaks_by_best_rank_then_id():
    ordered, _ = rrf_fuse([["x"], ["y"]])
    assert ordered == ["x", "y"]


# --- hybrid retrieval --------------------------------------------------------


def test_hybrid_fuses_dense_and_bm25(retriever, embedder):
    # query embedding is unit(1,0...) -> dense prefers doc-a; BM25 matches "shared term"
    result = retriever.search("shared term", valid_ids={"doc-a", "doc-b", "doc-c"}, k=5)
    ids = [h.chunk_id for h in result.hits]
    assert "b#000" in ids  # BM25-only candidate
    assert "a#000" in ids  # dense candidate
    assert result.dense_top1 is not None
    assert [h.chunk_id for h in result.dense_hits] == [h.chunk_id for h in result.dense_hits]


def test_hybrid_dense_top1_is_raw_dense(retriever):
    result = retriever.search("shared term", valid_ids={"doc-a", "doc-b", "doc-c"}, k=3)
    assert result.dense_top1 == result.dense_hits[0].score
    dense_only = {h.chunk_id: h.dense_score for h in result.hits if h.dense_score is not None}
    assert dense_only["a#000"] == result.dense_hits[0].score


def test_hybrid_filters_both_sides_by_valid_ids(retriever):
    result = retriever.search("shared term", valid_ids={"doc-c"}, k=5)
    assert {h.doc_id for h in result.hits} <= {"doc-c"}
    assert {h.doc_id for h in result.dense_hits} <= {"doc-c"}


def test_hybrid_section_ref_boosts_matching_chunks(retriever):
    without = retriever.search("shared term", valid_ids={"doc-a", "doc-b"}, k=2)
    boosted = retriever.search("shared term", valid_ids={"doc-a", "doc-b"}, k=2, section_ref=("article", "6"))
    assert boosted.hits[0].section == "Article 6 — Receipts"
    assert without.hits[0].section != "Article 6 — Receipts"


def test_hybrid_section_ref_matches_embedded_breadcrumb(retriever):
    result = retriever.search(
        "shared term", valid_ids={"doc-d"}, k=2, section_ref=("article", "6")
    )
    assert result.hits[0].chunk_id == "d#000"


def test_hybrid_empty_valid_ids_returns_nothing(retriever):
    result = retriever.search("shared term", valid_ids=set(), k=5)
    assert result.hits == []
    assert result.dense_hits == []
    assert result.dense_top1 is None


def test_hybrid_respects_k(retriever):
    result = retriever.search("shared term", valid_ids={"doc-a", "doc-b", "doc-c"}, k=2)
    assert len(result.hits) == 2
    assert len(result.dense_hits) == 2


def test_hybrid_from_collection_empty():
    client = QdrantClient(location=":memory:")
    embedder = EmbeddingClient(api_key="k", model="m")
    retriever = HybridRetriever.from_collection(client, embedder, "missing")
    result = retriever.search("q", valid_ids={"doc-a"}, k=3)
    assert result.hits == []
    assert result.dense_top1 is None


def test_hybrid_hit_carries_family_and_dense_fields(retriever):
    result = retriever.search("shared term", valid_ids={"doc-a", "doc-b"}, k=5)
    for hit in result.hits:
        assert hit.chunk_id and hit.doc_id and hit.family_id
        assert isinstance(hit.score, float)
        assert hit.dense_score is None or isinstance(hit.dense_score, float)


def test_dense_hits_are_retrieved_chunk_type(retriever):
    result = retriever.search("q", valid_ids={"doc-a"}, k=1)
    assert all(isinstance(h, RetrievedChunk) for h in result.dense_hits)
