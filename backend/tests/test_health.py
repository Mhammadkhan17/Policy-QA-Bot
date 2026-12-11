from fastapi.testclient import TestClient
from index import app

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "paused", "degraded"}
    assert body["demo_paused"] in {"true", "false"}
    assert body["qdrant"] in {"ok", "error"}
