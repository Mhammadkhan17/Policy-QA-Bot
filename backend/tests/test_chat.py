from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient
from index import app
from routers.chat import get_deps, reset_deps
from services.generation import REFUSAL_TEXT
from services.manifest import DocumentMeta
from test_graph import FakeLLM, FakeRetriever, make_deps

client = TestClient(app)


def _doc(
    family_id: str = "remote",
    doc_id: str = "remote_v2",
    title: str = "Remote Work Policy",
    effective_date: date = date(2024, 1, 15),
) -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        family_id=family_id,
        title=title,
        version=2,
        effective_date=effective_date,
        department="HR",
    )


@pytest.fixture
def fake_deps():
    deps = make_deps(
        [_doc()],
        FakeRetriever(dense_top1=0.7, families=[("remote", 0.7)]),
        llm=FakeLLM(),
    )
    app.dependency_overrides[get_deps] = lambda: deps
    reset_deps()
    yield deps
    app.dependency_overrides.pop(get_deps, None)
    reset_deps()


@pytest.fixture(autouse=True)
def stub_deps_for_validation():
    """Ensure body validation tests never build real OpenRouter clients."""
    if get_deps not in app.dependency_overrides:
        app.dependency_overrides[get_deps] = lambda: make_deps(
            [_doc()], FakeRetriever(), llm=None
        )
        yield
        app.dependency_overrides.pop(get_deps, None)
        reset_deps()
    else:
        yield



def test_chat_validation_rejects_long_question(stub_deps_for_validation) -> None:
    resp = client.post("/api/chat", json={"question": "x" * 501})
    assert resp.status_code == 422


def test_chat_validation_rejects_empty(stub_deps_for_validation) -> None:
    resp = client.post("/api/chat", json={"question": ""})
    assert resp.status_code == 422


def test_chat_history_capped(fake_deps) -> None:
    history = [{"content": "a"}] * 7
    resp = client.post(
        "/api/chat",
        json={"question": "Remote Work Policy: can I work remotely?", "history": history},
    )
    assert resp.status_code == 422


def test_chat_upstream_failure_maps_to_503() -> None:
    def boom(deps, question, history=None):
        raise RuntimeError("qdrant down")

    app.dependency_overrides[get_deps] = lambda: make_deps(
        [_doc()], FakeRetriever(), llm=None
    )
    import routers.chat as chat_mod

    original = chat_mod.invoke_chat
    chat_mod.invoke_chat = boom
    try:
        resp = client.post("/api/chat", json={"question": "hello world"})
        assert resp.status_code == 503
    finally:
        chat_mod.invoke_chat = original
        app.dependency_overrides.pop(get_deps, None)
        reset_deps()


def test_chat_demo_paused_returns_503(fake_deps, monkeypatch) -> None:
    from core.config import settings

    monkeypatch.setattr(settings, "demo_paused", True)
    resp = client.post("/api/chat", json={"question": "hello"})
    assert resp.status_code == 503


def test_chat_refusal_status() -> None:
    deps = make_deps(
        [_doc()],
        FakeRetriever(dense_top1=0.05, families=[]),
        llm=None,
    )
    app.dependency_overrides[get_deps] = lambda: deps
    try:
        resp = client.post("/api/chat", json={"question": "zzz unknown thing"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "refused"
        assert body["answer"] == REFUSAL_TEXT
        assert body["citations"] == []
    finally:
        app.dependency_overrides.pop(get_deps, None)
        reset_deps()


def test_chat_contract_answered(fake_deps) -> None:
    resp = client.post(
        "/api/chat",
        json={"question": "Remote Work Policy: can I work remotely?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["answer"]
    assert body["citations"]
    assert body["clarify_question"] is None
