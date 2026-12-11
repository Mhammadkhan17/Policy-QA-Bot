from __future__ import annotations

from qdrant_client import QdrantClient, models
from qdrant_client.http.models import PointStruct

from core.config import settings

VECTOR_SIZE = 3072


def client_from_settings(settings) -> QdrantClient:
    """Connect from settings. `:memory` (tests), localhost, or Qdrant Cloud URL."""
    url = (settings.qdrant_url or "").strip()
    if not url or url.startswith(":memory"):
        return QdrantClient(location=":memory:")
    return QdrantClient(
        url=url,
        api_key=settings.qdrant_api_key or None,
    )


def ensure_collection(
    client: QdrantClient,
    name: str,
    size: int = VECTOR_SIZE,
    recreate: bool = False,
) -> None:
    exists = client.collection_exists(name)
    if recreate and exists:
        client.delete_collection(name)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
        )
    # Cloud rejects payload filters without a matching index (local Qdrant does not).
    client.create_payload_index(
        collection_name=name,
        field_name="doc_id",
        field_schema="keyword",
        wait=True,
    )


def upsert_points(client: QdrantClient, collection_name: str, points: list[PointStruct]) -> None:
    for start in range(0, len(points), 100):
        client.upsert(collection_name=collection_name, points=points[start : start + 100], wait=True)


def count_points(client: QdrantClient, collection_name: str) -> int:
    if not client.collection_exists(collection_name):
        return 0
    info = client.get_collection(collection_name)
    return int(info.points_count or 0)


def ping_qdrant(client: QdrantClient | None = None) -> bool:
    """Cheap round-trip for /api/health (keep-alive target for Qdrant Cloud)."""
    try:
        target = client if client is not None else client_from_settings(settings)
        target.get_collections()
        return True
    except Exception:  # noqa: BLE001 — health must never raise
        return False
