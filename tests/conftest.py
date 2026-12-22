from __future__ import annotations

import asyncio
import random
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_provider import create_fake_app  # noqa: E402
from backend_fingerprint.client import ChatClient  # noqa: E402
from backend_fingerprint.collector import collect  # noqa: E402
from backend_fingerprint.probes import Suite  # noqa: E402

FAKE_BASE = "http://fake.local/v1"

SMALL_SUITE = {
    "name": "test",
    "tokenizer": {"probes": [
        {"id": "ru", "text": "Съешь же ещё этих мягких французских булок"},
        {"id": "code", "text": "func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {}"},
        {"id": "nums", "text": "1234567890 3.14159 0xDEADBEEF"},
        {"id": "ws", "text": "a    b\t\tc\n\n\nd"},
        {"id": "punct", "text": "hello,world!!! (foo) [bar] {baz}"},
        {"id": "mixed", "text": "camelCase snake_case kebab-case"},
    ]},
    "logprobs": {"top_k": 20, "repeats": 3, "probes": [
        {"id": f"lp{i}", "prompt": f"logprob probe number {i}"} for i in range(12)]},
    "sampling": {"n": 24, "temperature": 1.0, "max_tokens": 16, "probes": [
        {"id": f"s{i}", "prompt": f"sampling probe {i}"} for i in range(4)]},
    "behavior": {"max_tokens": 12, "probes": [
        {"id": "self_id", "prompt": "Who are you?"},
        {"id": "b2", "prompt": "Describe something."},
    ]},
    "latency": {"runs": 2, "prompt": "latency", "max_tokens": 16},
}


@pytest.fixture
def suite() -> Suite:
    return Suite.model_validate(SMALL_SUITE)


def fake_http(seed: int = 0) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_fake_app(seed)), timeout=30)


def collect_sync(model: str, suite: Suite, *, label: str, seed: int, trusted: bool = False,
                 extra_body: dict | None = None):
    async def go():
        async with ChatClient(FAKE_BASE, model, "k", http=fake_http(seed), own_http=True,
                              extra_body=extra_body) as c:
            return await collect(c, suite, label=label, trusted=trusted, rng=random.Random(seed))
    return asyncio.run(go())
