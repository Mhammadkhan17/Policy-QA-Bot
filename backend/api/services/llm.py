from __future__ import annotations

import time

import httpx


class LLMError(RuntimeError):
    pass


class LLMClient:
    """Chat completions via Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        max_tokens: int = 500,
        max_retries: int = 5,
        transport=None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        sleep=time.sleep,
    ) -> None:
        if not api_key:
            api_key = ""
        self.model = model
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
            timeout=60.0,
        )

    def chat(self, messages: list[dict], *, temperature: float = 0.0) -> str:
        attempt = 0
        while True:
            response = self._http.post(
                "/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": self.max_tokens,
                    "temperature": temperature,
                },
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
                raise LLMError(f"Gemini rate limit persisted after {attempt} retries")
            if response.status_code != 200:
                raise LLMError(f"Gemini chat failed: HTTP {response.status_code} {response.text[:300]}")
            try:
                content = response.json()["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError(f"malformed chat response: {response.text[:300]}") from exc
            if not isinstance(content, str) or not content.strip():
                raise LLMError("empty chat completion content")
            return content
