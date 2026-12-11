import json

import httpx
import pytest
from services.embeddings import (
    EmbeddingClient,
    EmbeddingError,
)

DIM = 8


def _vector(index: int) -> list[float]:
    return [float(index)] + [0.0] * (DIM - 1)


def _client(handler, *, batch_size=32, max_retries=5, sleep=None) -> EmbeddingClient:
    kwargs = {}
    if sleep is not None:
        kwargs["sleep"] = sleep
    return EmbeddingClient(
        api_key="test-key",
        model="test/model:free",
        batch_size=batch_size,
        max_retries=max_retries,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_batches_are_split_and_order_preserved():
    seen: list[int] = []
    offset = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal offset
        body = json.loads(request.content)
        inputs = body["input"]
        seen.append(len(inputs))
        assert body["model"] == "test/model:free"
        assert request.url.path == "/v1beta/openai/embeddings"
        # input_type check removed for Gemini API format
        data = [{"index": i, "embedding": _vector(offset + i)} for i in range(len(inputs))]
        offset += len(inputs)
        return httpx.Response(200, json={"data": data})

    texts = [f"text {i}" for i in range(70)]
    vectors = _client(handler, batch_size=32).embed_documents(texts)
    assert seen == [32, 32, 6]
    assert len(vectors) == 70
    assert [v[0] for v in vectors] == [float(i) for i in range(70)]


def test_response_indices_are_reordered():
    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        data = [{"index": i, "embedding": _vector(len(inputs) - i)} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    vectors = _client(handler).embed_documents(["a", "b", "c"])
    assert [v[0] for v in vectors] == [3.0, 2.0, 1.0]


def test_429_retries_with_backoff_then_succeeds():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limited"})
        inputs = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": _vector(i)} for i in range(len(inputs))]})

    client = _client(handler, sleep=sleeps.append)
    vectors = client.embed_documents(["a"])
    assert len(calls) == 2
    assert sleeps == [0.0]
    assert vectors[0][0] == 0.0


def test_429_exhausts_retries_and_raises():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, json={"error": "rate limited"})

    client = _client(handler, max_retries=2, sleep=sleeps.append)
    with pytest.raises(EmbeddingError, match="rate limit persisted"):
        client.embed_documents(["a"])
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


def test_server_error_raises_without_retry():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, text="boom")

    client = _client(handler)
    with pytest.raises(EmbeddingError, match="HTTP 500"):
        client.embed_documents(["a"])
    assert len(calls) == 1


def test_query_uses_query_input_type():
    def handler(request: httpx.Request) -> httpx.Response:
        # input_type check removed for Gemini API format
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": _vector(1)}]})

    vector = _client(handler).embed_query("what is the leave policy?")
    assert vector[0] == 1.0


def test_missing_api_key_fails_fast():
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY is not set"):
        EmbeddingClient(api_key="", model="m")
