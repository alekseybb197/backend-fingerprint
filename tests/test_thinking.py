"""Рассуждения отключаются по умолчанию, и результат проверяется, а не предполагается."""
from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest
import yaml

from backend_fingerprint.catalog import ScanDefaults
from backend_fingerprint.client import APIError, ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import compare
from backend_fingerprint.service import ServiceConfig, ServiceState, TargetConfig
from backend_fingerprint.thinking import ThinkingError
from conftest import FAKE_BASE


def server(switch: str | None, *, reject: bool = False, parser: bool = True, thinks: bool = True, down: bool = False):
    """Рассуждающая модель; switch — единственный параметр, который её отключает."""
    seen: list[dict] = []

    def is_off(b: dict) -> bool:
        return {"chat_template_kwargs": (b.get("chat_template_kwargs") or {}).get("enable_thinking") is False,
                "enable_thinking": b.get("enable_thinking") is False,
                "thinking.type": (b.get("thinking") or {}).get("type") == "disabled",
                "reasoning_effort": b.get("reasoning_effort") == "none"}.get(switch, False)

    def handler(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        seen.append(b)
        if down:
            return httpx.Response(401, text="no key")
        extra = {"chat_template_kwargs", "enable_thinking", "thinking", "reasoning_effort"} & b.keys()
        if reject and extra - {(switch or "").split(".")[0]}:
            return httpx.Response(400, text="unknown parameter")
        thinking = thinks and not is_off(b)
        if b.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: [DONE]\n\n')
        prompt = b["messages"][-1]["content"]
        msg = {"content": "ответ " + prompt}
        if thinking:
            msg = {"content": None, "reasoning": "думаю"} if parser else {"content": "Here's a thinking process"}
        ch = {"index": 0, "message": msg, "finish_reason": "length" if thinking else "stop"}
        if b.get("logprobs"):
            ch["logprobs"] = {"content": [{"token": "a", "logprob": -0.1, "top_logprobs": [
                {"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -2.4}]}]}
        return httpx.Response(200, json={"model": "t", "choices": [ch], "usage": {"prompt_tokens": len(prompt)}})
    return handler, seen


def run(suite, handler, *, mode="off", extra=None):
    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, extra_body=extra, max_retries=0) as c:
            return await collect(c, suite, label="t", rng=random.Random(0), thinking=mode)
    return asyncio.run(go())


@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("parser", [False, True])
@pytest.mark.parametrize("switch", ["chat_template_kwargs", "enable_thinking", "thinking.type", "reasoning_effort"])
def test_finds_working_switch(suite, switch, parser, reject):
    fp = run(suite, server(switch, reject=reject, parser=parser)[0])
    assert fp.collection["thinking_via"] == switch
    assert fp.errors == [] and len(fp.samples) == 4


def test_plain_model_gets_no_unknown_parameters(suite):
    handler, seen = server(None, thinks=False)
    fp = run(suite, handler)
    assert fp.collection["thinking_via"] == "не требуется"
    assert not any({"chat_template_kwargs", "enable_thinking", "thinking", "reasoning_effort"} & b.keys() for b in seen)


def test_snapshots_are_comparable_across_switches(suite):
    a = run(suite, server("chat_template_kwargs")[0])
    b = run(suite, server("reasoning_effort", reject=True)[0])
    c = run(suite, server(None, thinks=False)[0])
    assert a.probe_hashes == b.probe_hashes == c.probe_hashes
    a.trusted = True
    assert compare(b, a).verdict == "pass"


def test_off_and_as_is_are_not_mixed(suite):
    off = run(suite, server("chat_template_kwargs")[0])
    as_is = run(suite, server("chat_template_kwargs")[0], mode="as-is")
    assert not set(off.probe_hashes.values()) & set(as_is.probe_hashes.values())


def test_fails_fast_when_thinking_cannot_be_disabled(suite):
    handler, seen = server(None)
    with pytest.raises(ThinkingError, match="отключить не удалось"):
        run(suite, handler)
    assert len(seen) == 5


def test_auth_error_is_not_mistaken_for_unsupported_switch(suite):
    with pytest.raises(APIError, match="401"):
        run(suite, server(None, down=True)[0])


def test_explicit_extra_body_wins(suite):
    handler, seen = server("chat_template_kwargs")
    extra = {"chat_template_kwargs": {"enable_thinking": True}}
    fp = run(suite, handler, extra=extra)
    assert fp.collection["thinking"] == "as-is"
    assert all(b["chat_template_kwargs"] == {"enable_thinking": True} for b in seen)


def test_client_is_not_mutated_between_runs(suite):
    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(server("enable_thinking")[0]))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True) as c:
            fps = [await collect(c, suite, label="t", rng=random.Random(0), thinking="off") for _ in range(2)]
            return c, fps
    client, (a, b) = asyncio.run(go())
    assert client.extra_body == {}
    assert a.probe_hashes == b.probe_hashes and b.collection["thinking"] == "off"


def test_yaml_off_without_quotes_is_accepted():
    assert ScanDefaults.model_validate(yaml.safe_load("thinking: off")).thinking == "off"


def test_audit_inherits_mode_from_reference(suite, tmp_path):
    ref = run(suite, server("chat_template_kwargs")[0])
    ref.trusted = True
    ref.save(tmp_path / "lib" / f"{ref.id}.json")
    suite_path = tmp_path / "s.yaml"
    suite_path.write_text(yaml.safe_dump(suite.model_dump(exclude_none=True)))
    cfg = ServiceConfig(library_dir=str(tmp_path / "lib"), reports_dir=str(tmp_path / "r"), targets=[TargetConfig(
        name="x", base_url=FAKE_BASE, model="t", reference=ref.id, suite=str(suite_path), probe_fraction=1.0)])
    http = lambda: httpx.AsyncClient(transport=httpx.MockTransport(server("enable_thinking")[0]))  # noqa: E731
    assert asyncio.run(ServiceState(cfg, http_factory=http).run_audit("x")).verdict == "pass"
