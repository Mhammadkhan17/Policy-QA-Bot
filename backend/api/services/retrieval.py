from __future__ import annotations

import re
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models

from services.query import section_matches

RRF_K = 60
_DEFAULT_CANDIDATES = 10
_TOKEN_RE = re.compile(r"[a-z0-9$]+")

PAYLOAD_FIELDS = [
    "chunk_id",
    "doc_id",
    "family_id",
    "section",
    "title",
    "version",
    "effective_date",
    "department",
    "page",
    "text",
]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    family_id: str
    section: str
    score: float
    payload: dict = field(default_factory=dict)


@dataclass(frozen=True)
class HybridHit:
    chunk_id: str
    doc_id: str
    family_id: str
    section: str
    score: float  # fused RRF score (ranking only)
    dense_score: float | None  # raw dense cosine when the chunk was a dense candidate
    payload: dict = field(default_factory=dict)


@dataclass(frozen=True)
class HybridResult:
    hits: list[HybridHit]  # fused ranking: context assembly + recall
    dense_hits: list[RetrievedChunk]  # raw dense top-k: relevance grading
    dense_top1: float | None


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def search_dense(
    client: QdrantClient,
    embedder,
    query: str,
    *,
    collection: str,
    valid_ids: set[str],
    k: int = 5,
) -> list[RetrievedChunk]:
    """Dense top-k over the corpus, filtered to the version-resolved doc set.

    Empty `valid_ids` (e.g. an as_of that predates every family) returns no
    hits, which the grading layer turns into a refusal.
    """
    if not valid_ids:
        return []
    if not client.collection_exists(collection):
        return []
    vector = embedder.embed_query(query)
    response = client.query_points(
        collection_name=collection,
        query=vector,
        limit=k,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=sorted(valid_ids)))]
        ),
        with_payload=PAYLOAD_FIELDS,
    )
    return [
        RetrievedChunk(
            chunk_id=str(point.payload.get("chunk_id", "")),
            doc_id=str(point.payload.get("doc_id", "")),
            family_id=str(point.payload.get("family_id", "")),
            section=str(point.payload.get("section", "")),
            score=float(point.score),
            payload=dict(point.payload or {}),
        )
        for point in response.points
    ]


def _matches_section_ref(hit: HybridHit, section_ref: tuple[str, str] | None) -> bool:
    if section_matches(hit.section, section_ref):
        return True
    if section_ref is None:
        return False
    text = str((hit.payload or {}).get("text", "") or "")
    return any(section_matches(line, section_ref) for line in text.splitlines() if " > " in line)


def rrf_fuse(candidates: list[list[str]], k: int = RRF_K) -> tuple[list[str], dict[str, float]]:
    """Reciprocal-Rank-Fusion over chunk-id lists (best rank first each).

    Returns (fused ids in rank order, rrf score per id).
    """
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in candidates:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in best_rank or rank < best_rank[chunk_id]:
                best_rank[chunk_id] = rank
    ordered = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))
    return ordered, scores


class HybridRetriever:
    """Dense (Qdrant) + BM25 (rank_bm25 over collection payloads) fused with RRF.

    The BM25 side is built once from the collection's own rows — the MVP-scale
    choice recorded in ARCHITECTURE (fastembed sparse vectors deferred until
    the corpus outgrows an in-memory index). Version resolution filters both
    sides by `valid_ids` at query time.
    """

    def __init__(self, client: QdrantClient, embedder, collection: str, rows: list[dict]):
        self._client = client
        self._embedder = embedder
        self._collection = collection
        self._rows = rows
        self._bm25 = None
        if rows:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(row["text"]) for row in rows])

    @classmethod
    def from_collection(cls, client: QdrantClient, embedder, collection: str) -> HybridRetriever:
        rows: list[dict] = []
        if client.collection_exists(collection):
            offset = None
            while True:
                points, offset = client.scroll(
                    collection_name=collection,
                    limit=256,
                    offset=offset,
                    with_payload=PAYLOAD_FIELDS,
                    with_vectors=False,
                )
                for point in points:
                    payload = dict(point.payload or {})
                    payload.setdefault("chunk_id", "")
                    payload.setdefault("text", "")
                    rows.append(payload)
                if offset is None:
                    break
        return cls(client, embedder, collection, rows)

    def _bm25_candidates(self, query: str, valid_ids: set[str], limit: int) -> list[dict]:
        if self._bm25 is None or not valid_ids:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            (
                (float(score), row)
                for score, row in zip(scores, self._rows, strict=True)
                if row.get("doc_id") in valid_ids and score > 0
            ),
            key=lambda pair: (-pair[0], str(pair[1].get("chunk_id", ""))),
        )
        return [row for _, row in ranked[:limit]]

    def search(
        self,
        query: str,
        *,
        valid_ids: set[str],
        k: int = 5,
        candidates: int | None = None,
        section_ref: tuple[str, str] | None = None,
    ) -> HybridResult:
        candidates = max(k, _DEFAULT_CANDIDATES) if candidates is None else candidates
        dense_hits = search_dense(
            self._client,
            self._embedder,
            query,
            collection=self._collection,
            valid_ids=valid_ids,
            k=candidates,
        )
        bm25_rows = self._bm25_candidates(query, valid_ids, candidates)

        dense_ids = [hit.chunk_id for hit in dense_hits]
        bm25_ids = [str(row.get("chunk_id", "")) for row in bm25_rows]
        fused_ids, rrf_scores = rrf_fuse([dense_ids, bm25_ids])

        by_id: dict[str, dict] = {}
        for hit in dense_hits:
            by_id[hit.chunk_id] = {
                "chunk_id": hit.chunk_id,
                "doc_id": hit.doc_id,
                "family_id": hit.family_id,
                "section": hit.section,
                "dense_score": hit.score,
                "payload": hit.payload,
            }
        for row in bm25_rows:
            cid = str(row.get("chunk_id", ""))
            by_id.setdefault(
                cid,
                {
                    "chunk_id": cid,
                    "doc_id": str(row.get("doc_id", "")),
                    "family_id": str(row.get("family_id", "")),
                    "section": str(row.get("section", "")),
                    "dense_score": None,
                    "payload": dict(row),
                },
            )

        hits = [
            HybridHit(
                chunk_id=cid,
                doc_id=by_id[cid]["doc_id"],
                family_id=by_id[cid]["family_id"],
                section=by_id[cid]["section"],
                score=rrf_scores.get(cid, 0.0),
                dense_score=by_id[cid]["dense_score"],
                payload=by_id[cid]["payload"],
            )
            for cid in fused_ids
            if cid in by_id
        ]

        if section_ref is not None:
            matching = [h for h in hits if _matches_section_ref(h, section_ref)]
            rest = [h for h in hits if not _matches_section_ref(h, section_ref)]
            hits = matching + rest

        return HybridResult(
            hits=hits[:k],
            dense_hits=dense_hits[:k],
            dense_top1=dense_hits[0].score if dense_hits else None,
        )
