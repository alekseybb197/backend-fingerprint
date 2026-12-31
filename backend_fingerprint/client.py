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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar
from urllib.parse import urlsplit, urlunsplit

import httpx

from backend_fingerprint.ratelimit import RateGate, default_delay, retry_after_s

T = TypeVar("T")
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}


class APIError(RuntimeError):
    def __init__(self, status: int | None, message: str, *, retry_after: float | None = None,
                 quota: bool = False, transport: bool = False, response_info: dict[str, Any] | None = None):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status
        self.message = message
        self.retry_after = retry_after
        self.quota = quota          # исчерпан баланс или квота: ждать бесполезно
        self.transport = transport
        # Структура неожиданного ответа, без значений сгенерированного содержимого.
        self.response_info = response_info


def _http_error(r: httpx.Response) -> APIError:
    return APIError(r.status_code, _short(r.text), retry_after=retry_after_s(r.headers),
                    quota=r.status_code == 429 and "insufficient_quota" in r.text)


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


def _json_shape(value: Any, depth: int = 0) -> Any:
    """Структура JSON без скалярных значений: ключи, типы, длины массивов."""
    if isinstance(value, dict):
        if depth >= 5:
            return "object"
        return {str(k): _json_shape(value[k], depth + 1) for k in sorted(value, key=str)[:50]}
    if isinstance(value, list):
        out = {"type": "array", "length": len(value)}
        if value and depth < 5:
            out["item"] = _json_shape(value[0], depth + 1)
        return out
    return type(value).__name__


def _response_info(r: httpx.Response, data: Any = None, *, parsed: bool) -> dict[str, Any]:
    """Диагностика неожиданного ответа; сгенерированный текст не сохраняется."""
    info: dict[str, Any] = {"status": r.status_code, "content_type": r.headers.get("content-type", ""),
                            "body_bytes": len(r.content)}
    if not parsed:
        # Для не-JSON нужен небольшой фрагмент: иначе HTML-страницу шлюза не отличить от пустого ответа.
        info["body_excerpt"] = _short(r.text)
        return info
    info["shape"] = _json_shape(data)
    if not isinstance(data, dict):
        return info
    for key in ("id", "object", "model", "system_fingerprint", "created"):
        value = data.get(key)
        if isinstance(value, (str, int, float, bool)):
            info[key] = _short(str(value), 160) if isinstance(value, str) else value
    usage = data.get("usage")
    if isinstance(usage, dict):
        info["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                         if isinstance(usage.get(k), int)}
    error = data.get("error")
    if isinstance(error, str):
        info["error"] = _short(error)
    elif isinstance(error, dict):
        info["error"] = {k: _short(str(error[k])) for k in ("type", "code", "message")
                         if isinstance(error.get(k), (str, int, float))}
    return info


@dataclass
class Activity:
    """Признаки жизни клиента для строки состояния (progress.py)."""
    in_flight: int = 0
    retries: int = 0
    last_reply: float | None = None  # time.monotonic() последнего ответа сервера, в том числе с ошибкой

    def touch(self) -> None:
        self.last_reply = time.monotonic()

    async def watch(self, send: Callable[[], Awaitable[T]]) -> T:
        self.in_flight += 1
        try:
            result = await send()
        except APIError as e:
            if not e.transport:
                self.touch()
            raise
        finally:
            self.in_flight -= 1
        self.touch()
        return result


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
        rpm: float | None = None,
        rate_limit_wait_s: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.gate = RateGate(rpm)
        self.activity = Activity()  # общий для копий клиента, как и gate
        self.rate_limit_wait_s = rate_limit_wait_s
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

    async def _backoff(self, attempt: int, retry_after: float | None) -> None:
        delay = min(retry_after, 60.0) if retry_after is not None else (
            min(30.0, 0.5 * 2**attempt) * (0.5 + random.random()))
        await asyncio.sleep(delay)

    async def _with_retries(self, send: Callable[[], Awaitable[T]]) -> T:
        """Общая политика повторов. 429 считается отдельно от сбоев: это не поломка,
        и ограничен он временем ожидания, а не числом попыток."""
        failures = throttled = 0
        waited = 0.0  # только паузы из-за 429: долгий ответ модели в предел ожидания не входит
        while True:
            queued_at = time.monotonic()
            sent_at = await self.gate.wait()
            if throttled:
                waited += time.monotonic() - queued_at
            try:
                result = await self.activity.watch(send)
            except APIError as e:
                if self.max_retries == 0:
                    raise
                if e.status == 429 and not e.quota:
                    delay = e.retry_after if e.retry_after is not None else default_delay(throttled)
                    if waited + delay > self.rate_limit_wait_s:
                        raise APIError(429, f"{e.message} (ожидание {waited:.0f} с, нужно ещё {delay:.0f} с, "
                                            f"предел {self.rate_limit_wait_s:.0f} с)") from None
                    throttled += 1
                    self.gate.penalize(sent_at, delay)
                    continue
                retryable = e.transport or (e.status in RETRY_STATUSES and not e.quota)
                if not retryable or failures >= self.max_retries:
                    raise
                self.activity.retries += 1
                await self._backoff(failures, e.retry_after)
                failures += 1
                continue
            self.gate.success()
            return result

    async def chat(self, messages: list[dict[str, Any]], *, min_timeout_s: float = 0.0, **params: Any) -> ChatResult:
        """min_timeout_s — нижняя граница таймаута для заведомо длинных ответов."""
        body = self._body(messages, params)
        timeout = max(self.timeout_s, min_timeout_s)
        return await self._with_retries(lambda: self._chat_once(body, timeout))

    async def _chat_once(self, body: dict[str, Any], timeout: float) -> ChatResult:
        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        try:
            r = await self._http.post(url, json=body, headers=self._headers(), timeout=timeout)
        except httpx.TransportError as e:
            raise APIError(None, f"transport error: {type(e).__name__}", transport=True) from None
        dt = time.perf_counter() - t0
        if r.status_code >= 400:
            raise _http_error(r)
        try:
            data = r.json()
        except ValueError:
            raise APIError(r.status_code, "invalid JSON in response",
                           response_info=_response_info(r, parsed=False)) from None
        if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
            raise APIError(r.status_code, "unexpected response shape (no choices)",
                           response_info=_response_info(r, data, parsed=True))
        return ChatResult(data, dt)

    async def chat_stream(self, messages: list[dict[str, Any]], **params: Any) -> StreamResult:
        body = self._body(messages, params)
        body["stream"] = True
        body.setdefault("stream_options", {"include_usage": True})
        try:
            return await self._with_retries(lambda: self._stream_once(body))
        except APIError as e:
            # Часть провайдеров не знает stream_options и отвечает 400.
            if e.status in (400, 422) and "stream_options" in body:
                body.pop("stream_options")
                return await self._with_retries(lambda: self._stream_once(body))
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
                    raise _http_error(r)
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
                            self.activity.touch()
                            parts.append(piece)
                            chunks += 1
        except httpx.TransportError as e:
            raise APIError(None, f"transport error: {type(e).__name__}", transport=True) from None
        return StreamResult("".join(parts), ttft, time.perf_counter() - t0, chunks, completion_tokens)
