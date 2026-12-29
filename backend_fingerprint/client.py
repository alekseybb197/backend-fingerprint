"""Асинхронный клиент OpenAI-совместимого Chat Completions API.

Работает напрямую через httpx, а не через openai SDK: нужен полный контроль над
сырым JSON (у провайдеров разный формат logprobs/usage) и возможность подменить
транспорт в тестах.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}


class APIError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status


def sanitize_url(url: str) -> str:
    """Убирает userinfo, query и fragment, чтобы секреты не попадали в отпечатки и отчёты."""
    p = urlsplit(url)
    host = p.hostname or ""
    if ":" in host:  # IPv6
        host = f"[{host}]"
    if p.port:
        host = f"{host}:{p.port}"
    return urlunsplit((p.scheme, host, p.path.rstrip("/"), "", ""))


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


@dataclass
class ChatResult:
    data: dict[str, Any]
    latency_s: float

    @property
    def choices(self) -> list[dict[str, Any]]:
        return self.data.get("choices") or []

    @property
    def text(self) -> str:
        return choice_text(self.choices[0]) if self.choices else ""

    @property
    def usage(self) -> dict[str, Any]:
        return self.data.get("usage") or {}


def choice_text(choice: dict[str, Any]) -> str:
    msg = choice.get("message") or {}
    return msg.get("content") or ""


def reasoning_text(part: dict[str, Any]) -> str:
    """Рассуждение из message/delta. vLLM переименовал reasoning_content в reasoning;
    шлюзы встречаются с любым из имён и с обоими сразу, поэтому берётся первое непустое."""
    return part.get("reasoning") or part.get("reasoning_content") or ""


@dataclass
class StreamResult:
    text: str
    ttft_s: float | None
    total_s: float
    chunks: int
    completion_tokens: int | None


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        http: httpx.AsyncClient | None = None,
        own_http: bool | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 4,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.extra_body = dict(extra_body or {})
        self.extra_headers = dict(extra_headers or {})
        self._http = http or httpx.AsyncClient(timeout=timeout_s)
        self._own_http = (http is None) if own_http is None else own_http

    async def __aenter__(self) -> "ChatClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._own_http:
            await self._http.aclose()

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _body(self, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
        body = dict(self.extra_body)
        body.update(params)
        body["model"] = self.model
        body["messages"] = messages
        return body

    async def _backoff(self, attempt: int, retry_after: str | None) -> None:
        delay: float
        try:
            delay = min(float(retry_after), 60.0) if retry_after else -1.0
        except ValueError:
            delay = -1.0
        if delay < 0:
            delay = min(30.0, 0.5 * 2**attempt) * (0.5 + random.random())
        await asyncio.sleep(delay)

    async def chat(self, messages: list[dict[str, Any]], **params: Any) -> ChatResult:
        body = self._body(messages, params)
        url = f"{self.base_url}/chat/completions"
        last: APIError = APIError(None, "no attempts made")
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = await self._http.post(url, json=body, headers=self._headers(), timeout=self.timeout_s)
            except httpx.TransportError as e:
                last = APIError(None, f"transport error: {type(e).__name__}")
                if attempt < self.max_retries:
                    await self._backoff(attempt, None)
                continue
            dt = time.perf_counter() - t0
            if r.status_code in RETRY_STATUSES and attempt < self.max_retries:
                last = APIError(r.status_code, _short(r.text))
                await self._backoff(attempt, r.headers.get("retry-after"))
                continue
            if r.status_code >= 400:
                raise APIError(r.status_code, _short(r.text))
            try:
                data = r.json()
            except ValueError:
                raise APIError(r.status_code, "invalid JSON in response") from None
            if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
                raise APIError(r.status_code, "unexpected response shape (no choices)")
            return ChatResult(data, dt)
        raise last

    async def chat_stream(self, messages: list[dict[str, Any]], **params: Any) -> StreamResult:
        body = self._body(messages, params)
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
        try:
            return await self._stream_once(body)
        except APIError as e:
            # Часть провайдеров не знает stream_options и отвечает 400.
            if e.status in (400, 422) and "stream_options" in body:
                body.pop("stream_options")
                return await self._stream_once(body)
            raise

    async def _stream_once(self, body: dict[str, Any]) -> StreamResult:
        url = f"{self.base_url}/chat/completions"
        parts: list[str] = []
        ttft: float | None = None
        chunks = 0
        completion_tokens: int | None = None
        t0 = time.perf_counter()
        try:
            async with self._http.stream("POST", url, json=body, headers=self._headers(), timeout=self.timeout_s) as r:
                if r.status_code >= 400:
                    await r.aread()
                    raise APIError(r.status_code, _short(r.text))
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    usage = obj.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    for ch in obj.get("choices") or []:
                        delta = ch.get("delta") or {}
                        piece = reasoning_text(delta) + (delta.get("content") or "")
                        if piece:
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            parts.append(piece)
                            chunks += 1
        except httpx.TransportError as e:
            raise APIError(None, f"transport error: {type(e).__name__}") from None
        return StreamResult("".join(parts), ttft, time.perf_counter() - t0, chunks, completion_tokens)
