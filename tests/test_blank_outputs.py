"""Модель с рассуждениями исчерпывает max_tokens до ответа: content пуст, HTTP 200."""
from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import check_mmd, compare, fingerprint_distance, Thresholds
from backend_fingerprint.fingerprint import Fingerprint
from backend_fingerprint.stability import summarize
from conftest import FAKE_BASE, collect_sync


def thinking_http(field: str) -> httpx.AsyncClient:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if body.get("stream"):
            chunks = [{"choices": [{"index": 0, "delta": {field: "думаю "}}]}] * 3
            chunks.append({"choices": [], "usage": {"completion_tokens": 3}})
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=sse)
        choice = {"index": 0, "message": {"content": None, field: "думаю"}, "finish_reason": "length"}
        if body.get("logprobs"):
            choice["logprobs"] = {"content": [{"token": "Here", "logprob": -0.1, "top_logprobs": [
                {"token": "Here", "logprob": -0.1}, {"token": "Thinking", "logprob": -2.4}]}]}
        n = len(body["messages"][-1]["content"])
        return httpx.Response(200, json={"model": "t", "choices": [choice], "usage": {"prompt_tokens": n}})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def collect_thinking(suite, field: str = "reasoning") -> Fingerprint:
    async def go():
        async with ChatClient(FAKE_BASE, "t", http=thinking_http(field), own_http=True) as c:
            return await collect(c, suite, label="t", rng=random.Random(0))
    return asyncio.run(go())


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_blank_outputs_are_errors_not_data(suite, field):
    fp = collect_thinking(suite, field)
    assert fp.samples == {} and fp.behavior == {}
    assert any(e.startswith("smp:s0: пустых ответов 24/24 (finish_reason=length, есть рассуждение") for e in fp.errors)
    assert not [k for k in fp.probe_hashes if k.startswith(("smp:", "beh:"))]
    assert len(fp.latency.ttft_ms) == suite.latency.runs  # поток читается с обоими именами поля


def test_two_blank_snapshots_do_not_pass(suite):
    a, b = collect_thinking(suite), collect_thinking(suite)
    b.trusted = True
    rep = compare(a, b)
    assert rep.verdict != "pass"
    assert rep.check("mmd").status == "skip" and rep.check("collection").status == "warn"


def test_old_blank_snapshot_is_cleaned_on_load(suite, tmp_path):
    ref = collect_sync("alpha", suite, label="alpha", seed=1, trusted=True)
    old = collect_sync("alpha", suite, label="alpha", seed=2)
    del old.collection["blank_policy"]  # так выглядел снимок до появления отметки
    old.samples = {k: [""] * len(v) for k, v in old.samples.items()}
    old.behavior = {"self_id": ["", "\n\n"], "b2": ["ok", ""]}
    loaded = Fingerprint.load(old.save(tmp_path / "old.json"))
    assert loaded.samples == {} and loaded.behavior == {"b2": ["ok"]}
    assert check_mmd(loaded, ref, Thresholds(), None).status == "skip"
    assert compare(loaded, ref).verdict == "warn"


def patched_http(*, blank_stop: str = "", no_lp: str = "") -> httpx.AsyncClient:
    """Обычная модель: на blank_stop честно отвечает пустой строкой, на no_lp не отдаёт logprobs."""
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        prompt = body["messages"][-1]["content"]
        if body.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: [DONE]\n\n')
        blank = bool(blank_stop) and blank_stop in prompt
        choice = {"index": 0, "message": {"content": "" if blank else "ответ " + prompt}, "finish_reason": "stop"}
        if body.get("logprobs") and not (no_lp and prompt.endswith(no_lp)):
            choice["logprobs"] = {"content": [{"token": "a", "logprob": -0.1, "top_logprobs": [
                {"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -2.4}]}]}
        return httpx.Response(200, json={"model": "t", "choices": [choice], "usage": {"prompt_tokens": len(prompt)}})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def collect_patched(suite, **kw) -> Fingerprint:
    async def go():
        async with ChatClient(FAKE_BASE, "t", http=patched_http(**kw), own_http=True) as c:
            return await collect(c, suite, label="t", rng=random.Random(0))
    return asyncio.run(go())


def test_deliberately_empty_answer_is_an_observation(suite, tmp_path):
    fp = collect_patched(suite, blank_stop="Describe something")
    assert fp.behavior["b2"] == [""] and fp.errors == []
    loaded = Fingerprint.load(fp.save(tmp_path / "f.json"))
    assert loaded.behavior["b2"] == [""]


def test_equal_empty_samples_have_zero_distance(suite):
    a = collect_patched(suite, blank_stop="sampling probe")
    b = a.model_copy(deep=True, update={"id": "b"})
    assert fingerprint_distance(a, b)[0] == pytest.approx(0.0, abs=1e-6)


def test_probe_without_logprobs_is_endpoint_property(suite):
    fp = collect_patched(suite, no_lp="number 3")
    assert fp.errors == [] and any(n.startswith("lp:lp3:") for n in fp.notices)
    twin = fp.model_copy(deep=True, update={"id": "b", "trusted": True})
    assert compare(fp, twin).verdict == "pass"
    assert summarize([fp, twin], 0.1)["verdict"] == "stable"


def test_reasoning_mode_mismatch_is_explained(suite):
    ref = collect_patched(suite)
    ref.trusted = True
    assert any("режим рассуждений" in w for w in compare(collect_thinking(suite), ref).warnings)
