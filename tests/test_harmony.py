"""Модель формата harmony (gpt-oss): рассуждения не отключаются, первый токен всегда служебный."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random

import httpx
import pytest

from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import bind_request_context, collect
from backend_fingerprint.compare import check_logprobs, compare, fingerprint_distance, Thresholds
from backend_fingerprint.thinking import REASONING_HEADROOM, ThinkingError
from conftest import FAKE_BASE


def dist(*parts) -> dict[str, float]:
    r = random.Random(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest())
    w = [math.exp(r.gauss(0, 1.5)) for _ in range(12)]
    return {f"t{i}": math.log(x / sum(w)) for i, x in enumerate(w)}


def harmony(weights: str = "oss", *, rejects_none: bool = True, long_effort: bool = False, seed: int = 0):
    """Каждое слово — токен. Рассуждение (4–30 токенов) и заголовки расходуют max_tokens."""
    live, seen = random.Random(seed), []

    def handler(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        seen.append(b)
        effort = b.get("reasoning_effort")
        if rejects_none and effort == "none":
            return httpx.Response(400, text="reasoning_effort: low, medium or high")
        prompt = b["messages"][-1]["content"]
        if b.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"reasoning":"x"}}]}\n\ndata: [DONE]\n\n')
        think = (live.randint(4, 30) if effort == "low" else 90) * (100 if long_effort else 1)
        budget = b["max_tokens"] - 3 - think - 5
        r = live if b.get("temperature") else random.Random(prompt)
        words = [f"{weights}{r.randint(0, 9)}"]
        while len(words) < 20:  # без повторов подряд: они считаются порчей
            words.append(r.choice([w for n in range(10) if (w := f"{weights}{n}") not in words[-6:]]))
        words = words[:max(budget, 0)]
        ch = {"index": 0, "finish_reason": "stop" if budget >= 20 else "length",
              "message": {"content": " ".join(words) or None, "reasoning": "думаю"}}
        if b.get("logprobs"):
            head = [("<|channel|>", {"<|channel|>": 0.0, "<|constrain|>": -20.0}), ("analysis", {"analysis": 0.0}),
                    ("<|message|>", {"<|message|>": 0.0}), ("t", dist(weights, prompt))]
            ch["logprobs"] = {"content": [
                {"token": t, "logprob": 0.0, "top_logprobs": [{"token": k, "logprob": v} for k, v in d.items()]}
                for t, d in head[:b["max_tokens"]]]}
        used = min(b["max_tokens"], 3 + think + 25)
        return httpx.Response(200, json={"model": "m", "choices": [ch],
                                         "usage": {"prompt_tokens": 60 + len(prompt), "completion_tokens": used}})
    return handler, seen


def run(suite, handler, *, mode="auto", extra=None, trusted=False):
    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with ChatClient(FAKE_BASE, "m", http=http, own_http=True, extra_body=extra) as c:
            return await collect(c, suite, label="m", rng=random.Random(0), thinking=mode, trusted=trusted)
    return asyncio.run(go())


@pytest.mark.parametrize("rejects_none", [True, False])
def test_auto_falls_back_to_minimal(suite, rejects_none):
    fp = run(suite, harmony(rejects_none=rejects_none)[0])
    assert (fp.collection["thinking"], fp.collection["thinking_via"]) == ("minimal", "reasoning_effort")
    assert fp.errors == [] and all(len(v) == suite.sampling.n for v in fp.samples.values())
    assert all(len(t.split()) == 20 for v in fp.samples.values() for t in v)  # ответы не оборваны


def test_logprobs_come_from_first_free_token(suite):
    fp = run(suite, harmony()[0])
    assert fp.collection["logprob_position"] == "harmony-body"
    assert len(fp.logprobs) == 12 and all(len(v) == 3 for v in fp.logprobs.values())
    assert not any("<|channel|>" in x for v in fp.logprobs.values() for x in v)


def test_same_weights_pass_other_weights_fail(suite):
    ref = run(suite, harmony()[0], trusted=True)
    assert compare(run(suite, harmony(seed=1)[0]), ref).verdict == "pass"
    rep = compare(run(suite, harmony("other", seed=1)[0]), ref)
    assert rep.check("logprobs").status == "fail" and rep.check("mmd").status == "fail"


def test_uninformative_logprobs_are_not_a_pass(suite):
    a = run(suite, harmony()[0], trusted=True)
    a.logprobs = {k: [{"<|channel|>": 0.0, "<|constrain|>": -20.0}] * 3 for k in a.logprobs}
    b = a.model_copy(deep=True, update={"id": "b"})
    assert check_logprobs(b, a, Thresholds()).status == "skip"
    assert "logprobs" not in fingerprint_distance(a, b)[1]
    b.logprobs = {k: [{"Here": -0.1, "Thinking": -2.4}] * 3 for k in b.logprobs}
    assert check_logprobs(b, a, Thresholds()).status == "fail"  # расхождение по-прежнему значимо


def test_off_is_strict_and_minimal_checks_budget(suite):
    with pytest.raises(ThinkingError, match="отключить не удалось"):
        run(suite, harmony()[0], mode="off")
    with pytest.raises(ThinkingError, match="сократить"):
        run(suite, harmony(long_effort=True)[0])


def test_extra_body_effort_keeps_as_is_but_excludes_biased_samples(suite):
    fp = run(suite, harmony()[0], extra={"reasoning_effort": "low"})
    assert fp.collection["thinking"] == "as-is" and "reasoning_headroom" not in fp.collection
    assert any("--thinking auto" in n for n in fp.notices)
    assert any("смещена" in e or "пустых ответов" in e for e in fp.errors)


def test_headroom_is_sent_only_in_minimal(suite):
    handler, seen = harmony()
    run(suite, handler)
    assert suite.sampling.max_tokens + REASONING_HEADROOM in {b["max_tokens"] for b in seen}


def test_off_context_is_unchanged_since_v051():
    canonical = json.dumps({"extra_body": {}, "thinking": "off"}, sort_keys=True, separators=(",", ":"))
    assert bind_request_context({"a": "x"}, {}, mode="off")[1] == hashlib.sha256(canonical.encode()).hexdigest()
    assert bind_request_context({"a": "x"}, {}, mode="minimal")[1] != bind_request_context({"a": "x"}, {}, mode="off")[1]
