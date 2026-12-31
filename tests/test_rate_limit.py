"""429 не теряет пробы: общая пауза, снижение темпа, повторы и для потока. Время виртуальное."""
from __future__ import annotations

import asyncio
import json
import random
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from backend_fingerprint import ratelimit
from backend_fingerprint.client import APIError, ChatClient
from backend_fingerprint.collector import collect
from conftest import FAKE_BASE


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    real_sleep = asyncio.sleep
    waiting: list[float] = []

    async def sleep(delay, *_):
        # Часы идут к ближайшему сроку, когда все задачи дошли до ожидания.
        due = now[0] + max(delay, 1e-6)
        waiting.append(due)
        while now[0] < due:
            for _ in range(30):
                await real_sleep(0)
            now[0] = max(now[0], min(waiting))
        waiting.remove(due)

    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ratelimit.asyncio, "sleep", sleep)
    return now


def limited(clock, limit=60, window=60.0, headers=None):
    hits: list[float] = []
    stats = {"429": 0, "ok": 0}

    def handler(req):
        hits[:] = [t for t in hits if t > clock[0] - window]
        if len(hits) >= limit:
            stats["429"] += 1
            return httpx.Response(429, text="Rate limit exceeded", headers=headers or {})
        hits.append(clock[0])
        stats["ok"] += 1
        b = json.loads(req.content)
        if b.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: [DONE]\n\n')
        c = {"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}
        if b.get("logprobs"):
            c["logprobs"] = {"content": [{"token": "a", "top_logprobs": [{"token": "a", "logprob": -0.1}]}]}
        return httpx.Response(200, json={"choices": [c], "usage": {"prompt_tokens": 3}})
    return handler, stats


def client(handler, **kw):
    return ChatClient(FAKE_BASE, "m", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)), own_http=True, **kw)


def run(suite, handler, **kw):
    async def go():
        async with client(handler, **kw) as c:
            return await collect(c, suite, label="x", rng=random.Random(0))
    return asyncio.run(go())


def test_collection_survives_minute_limit(suite, clock):
    handler, stats = limited(clock)
    fp = run(suite, handler)
    assert fp.errors == [] and stats["429"] > 0
    assert all(len(v) == suite.sampling.n for v in fp.samples.values())
    assert len(fp.latency.ttft_ms) == suite.latency.runs
    assert fp.collection["rate_limited"] == stats["429"]
    print("429:", stats["429"], "ok:", stats["ok"], "virtual s:", round(clock[0] - 1000))


def test_rpm_avoids_429(suite, clock):
    handler, stats = limited(clock)
    fp = run(suite, handler, rpm=55)
    assert stats["429"] == 0 and fp.errors == [] and "rate_limited" not in fp.collection


def one(handler, **kw):
    async def go():
        async with client(handler, **kw) as c:
            return await c.chat([{"role": "user", "content": "x"}])
    return asyncio.run(go())


def test_retry_after_is_respected(clock):
    handler, stats = limited(clock, limit=1, window=90, headers={"retry-after": "90"})
    one(handler)
    one(handler)
    assert stats == {"429": 1, "ok": 2} and clock[0] - 1000 >= 90


@pytest.mark.parametrize("headers,body", [({"retry-after": "7200"}, "Rate limit exceeded"),
                                          ({}, '{"error":{"code":"insufficient_quota"}}')])
def test_hopeless_429_fails_at_once(clock, headers, body):
    calls = []
    def handler(req):
        calls.append(1)
        return httpx.Response(429, text=body, headers=headers)
    with pytest.raises(APIError, match="429"):
        one(handler)
    assert len(calls) == 1 and clock[0] == 1000


def test_endless_429_stops_by_budget(clock):
    with pytest.raises(APIError, match="предел 300"):
        one(lambda req: httpx.Response(429, text="Rate limit exceeded"))
    assert clock[0] - 1000 <= 300


def test_slow_answer_does_not_spend_the_429_budget(clock):
    """Запрос висел 600 с и оборвался, затем пришёл обычный 429 с паузой 10 с: пробу терять не за что."""
    replies = ["hang", 429, 200]

    def handler(req):
        r = replies.pop(0)
        if r == "hang":
            clock[0] += 600
            raise httpx.ReadTimeout("", request=req)
        return httpx.Response(r, json={"choices": []}, headers={"retry-after": "10"} if r == 429 else {})
    one(handler)
    assert not replies


def test_retry_after_formats():
    date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert ratelimit.retry_after_s({"retry-after": "2"}) == 2
    assert ratelimit.retry_after_s({"retry-after-ms": "1500"}) == 1.5
    assert 25 < ratelimit.retry_after_s({"retry-after": date}) <= 30
    assert ratelimit.retry_after_s({"retry-after": "скоро"}) is None and ratelimit.retry_after_s({}) is None
