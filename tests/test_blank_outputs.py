"""Модель с рассуждениями исчерпывает max_tokens до ответа: content пуст, HTTP 200."""
from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from backend_fingerprint.client import APIError, ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import check_mmd, compare, fingerprint_distance, Thresholds
from backend_fingerprint.fingerprint import Fingerprint
from backend_fingerprint.probes import Suite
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


def test_unexpected_response_shape_preserves_structure_and_usage_not_text():
    payload = {
        "id": "resp_test",
        "object": "response",
        "model": "gpt-test",
        "system_fingerprint": "fp_test",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "PRIVATE-GENERATED-TEXT"}],
        }],
        "usage": {
            "input_tokens": 40,
            "output_tokens": 7,
            "prompt_tokens": 41,
            "completion_tokens": 7,
            "total_tokens": 48,
        },
    }

    async def go() -> APIError:
        http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=payload)))
        async with ChatClient(FAKE_BASE, "gpt-test", http=http, own_http=True, max_retries=0) as client:
            with pytest.raises(APIError) as caught:
                await client.chat([{"role": "user", "content": "PRIVATE-PROMPT"}], max_tokens=1)
            return caught.value

    error = asyncio.run(go())
    assert error.message == "unexpected response shape (no choices)"
    info = error.response_info
    assert info["status"] == 200 and info["body_bytes"] > 0
    assert info["object"] == "response" and info["model"] == "gpt-test"
    assert info["usage"] == {"prompt_tokens": 41, "completion_tokens": 7, "total_tokens": 48}
    shape = info["shape"]
    assert shape["output"]["type"] == "array" and shape["output"]["length"] == 1
    assert shape["output"]["item"]["content"]["item"]["text"] == "str"
    assert shape["usage"]["prompt_tokens"] == "int"
    saved = json.dumps(info, ensure_ascii=False)
    assert "PRIVATE-GENERATED-TEXT" not in saved and "PRIVATE-PROMPT" not in saved
    assert "input_tokens" in shape["usage"]  # виден и родной формат Responses API


def test_invalid_json_preserves_only_short_body_excerpt():
    body = "<html>upstream failed</html>" + "x" * 400

    async def go() -> APIError:
        http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text=body, headers={"content-type": "text/html"})))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as client:
            with pytest.raises(APIError) as caught:
                await client.chat([{"role": "user", "content": "test"}])
            return caught.value

    error = asyncio.run(go())
    assert error.message == "invalid JSON in response"
    info = error.response_info
    assert info["content_type"] == "text/html" and info["body_bytes"] == len(body)
    assert info["body_excerpt"].startswith("<html>upstream failed</html>")
    assert len(info["body_excerpt"]) == 301 and info["body_excerpt"].endswith("…")
    assert "shape" not in info


@pytest.mark.parametrize("usage", [True, False])
def test_prompt_is_counted_when_short_limit_gives_no_choices(usage):
    """Как gpt-5.1 у airu: max_tokens=1 даёт ответ без choices. Число токенов берётся из usage или со второй попытки."""
    limits = []

    def handler(req):
        b = json.loads(req.content)
        limits.append(b["max_tokens"])
        count = {"prompt_tokens": 5 + len(b["messages"][-1]["content"])}
        if b["max_tokens"] < 16:
            return httpx.Response(200, json={"object": "response", "output": [], **({"usage": count} if usage else {})})
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "length"}], "usage": count})

    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        suite = Suite.model_validate({"name": "t", "tokenizer": {"baseline": "a", "probes": [
            {"id": f"p{n}", "text": "б" * n} for n in range(2, 12)]}})
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as client:
            return await collect(client, suite, label="t", concurrency=1, rng=random.Random(0))
    fp = asyncio.run(go())
    assert fp.errors == [] and fp.tokenizer_baseline == 6 and fp.tokenizer_deltas["p7"] == 6
    assert len(limits) == (11 if usage else 12)  # второй запрос нужен один раз


def test_response_diagnostics_are_bound_to_probe_and_survive_save_load(tmp_path):
    payload = {
        "object": "response",
        "model": "gpt-test",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "PRIVATE-OUTPUT"}]}],
        "usage": {"completion_tokens": 1},
    }
    small = Suite.model_validate({
        "name": "shape",
        "tokenizer": {"probes": [{"id": "cjk", "text": "PRIVATE-TOKENIZER-PROMPT"}]},
        "template": {"probes": [{
            "id": "tool",
            "messages": [{"role": "user", "content": "PRIVATE-TEMPLATE-PROMPT"}],
            "tools": [{"type": "function", "function": {"name": "f", "description": "PRIVATE-TOOL"}}],
        }]},
    })

    async def go() -> Fingerprint:
        http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=payload)))
        async with ChatClient(FAKE_BASE, "gpt-test", http=http, own_http=True, max_retries=0,
                              extra_body={"authorization": "PRIVATE-EXTRA-BODY"}) as client:
            return await collect(client, small, label="shape", rng=random.Random(0))

    fp = asyncio.run(go())
    rows = fp.collection["response_diagnostics"]
    by_probe = {row["probe"]: row for row in rows}
    assert set(by_probe) == {"base:baseline", "tok:cjk", "tpl:tool"}
    for probe, row in by_probe.items():
        assert row["error"] == "unexpected response shape (no choices)"
        assert row["request"]["max_tokens"] == 1 and row["request"]["temperature"] == 0
        assert not {"messages", "tools", "extra_body"} & row["request"].keys()
        assert row["response"]["object"] == "response"
        assert row["response"]["usage"] == {"completion_tokens": 1}, probe
    assert by_probe["tpl:tool"]["request"]["tools_count"] == 1

    path = fp.save(tmp_path / "shape.json")
    raw = path.read_text(encoding="utf-8")
    for private in ("PRIVATE-OUTPUT", "PRIVATE-TOKENIZER-PROMPT", "PRIVATE-TEMPLATE-PROMPT",
                    "PRIVATE-TOOL", "PRIVATE-EXTRA-BODY"):
        assert private not in raw
    assert Fingerprint.load(path).collection["response_diagnostics"] == rows


def test_logprob_capability_error_keeps_request_and_response_diagnostics():
    small = Suite.model_validate({
        "name": "shape-lp",
        "logprobs": {"top_k": 7, "probes": [{"id": "first", "prompt": "PRIVATE-LP-PROMPT"}]},
    })

    async def go() -> Fingerprint:
        http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"object": "response", "usage": {"prompt_tokens": 9}})))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as client:
            return await collect(client, small, label="shape-lp", rng=random.Random(0))

    fp = asyncio.run(go())
    row, = fp.collection["response_diagnostics"]
    assert row["probe"] == "lp:first"
    assert row["request"] == {"max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 7}
    assert row["response"]["usage"] == {"prompt_tokens": 9}
    assert "PRIVATE-LP-PROMPT" not in json.dumps(fp.model_dump(), ensure_ascii=False)


def test_response_diagnostics_are_bounded(monkeypatch):
    monkeypatch.setattr("backend_fingerprint.collector.MAX_RESPONSE_DIAGNOSTICS", 2)
    small = Suite.model_validate({
        "name": "shape-limit",
        "tokenizer": {"probes": [{"id": f"p{i}", "text": f"probe {i}"} for i in range(3)]},
    })

    async def go() -> Fingerprint:
        http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"object": "response"})))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as client:
            return await collect(client, small, label="shape-limit", rng=random.Random(0))

    fp = asyncio.run(go())
    assert len(fp.collection["response_diagnostics"]) == 2
    assert len(fp.errors) == 4  # ограничение диагностики не скрывает общее число ошибок
