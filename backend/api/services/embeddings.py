from __future__ import annotations

import time

import httpx

INPUT_TYPE_DOCUMENT = "document"
INPUT_TYPE_QUERY = "query"


class EmbeddingError(RuntimeError):
    pass


class EmbeddingClient:
    """Embeddings via Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
        batch_size: int = 32,
        max_retries: int = 5,
        transport: httpx.BaseTransport | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        sleep=time.sleep,
    ) -> None:
        if not api_key:
            raise EmbeddingError("GEMINI_API_KEY is not set")
        self.model = model
        self.batch_size = max(1, batch_size)
        self.max_retries = max_retries
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
            timeout=60.0,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        attempt = 0
        while True:
            json_payload = {"model": self.model, "input": batch}
            response = self._http.post(
                "/embeddings",
                json=json_payload,
            )
            if response.status_code == 429 and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = min(float(retry_after), 60.0) if retry_after is not None else float(2**attempt)
                except ValueError:
                    delay = float(2**attempt)
                self._sleep(delay)
                attempt += 1
                continue
            if response.status_code == 429:
                raise EmbeddingError(f"Gemini rate limit persisted after {attempt} retries")
            if response.status_code != 200:
                raise EmbeddingError(
                    f"Gemini Embeddings failed: HTTP {response.status_code} {response.text[:300]}"
                )
            return self._parse_response(response, len(batch))

    @staticmethod
    def _parse_response(response: httpx.Response, expected: int) -> list[list[float]]:
        try:
            data = response.json()["data"]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"malformed embeddings response: {response.text[:300]}") from exc
        if len(data) != expected:
            raise EmbeddingError(f"expected {expected} embeddings, got {len(data)}")
        data = sorted(data, key=lambda item: item.get("index", 0))
        vectors = [item["embedding"] for item in data]
        if any(not isinstance(vec, list) or not vec for vec in vectors):
            raise EmbeddingError("embeddings response contained an empty vector")
        return vectors