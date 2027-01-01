"""Числовая проба и согласие снимков без эталона (ADR-0013)."""
from __future__ import annotations

import asyncio
import json
import random

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from backend_fingerprint import cli, consensus, numbers
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import NUMBERS_TIMEOUT_S, collect
from backend_fingerprint.compare import compare
from backend_fingerprint.fingerprint import Fingerprint
from backend_fingerprint.thinking import ThinkingError
from backend_fingerprint.probes import NumberProbe, Suite, load_suite
from backend_fingerprint.thinking import DIALECTS
from conftest import SMALL_SUITE, collect_sync, fake_http
from fake_provider import fake_transport

SUITE = Suite.model_validate({**SMALL_SUITE, "latency": None, "numbers": {"probes": [
    {"id": f"n{i}", "count": 300, "prompt": f"{i}: 300 numbers from 1 to 355"} for i in range(12)]}})
ROW = [int(x) for x in np.random.default_rng(5).integers(1, 356, 120)]
MODELS = {"a": ("alpha", 1), "b": ("alpha", 2), "c": ("alpha", 3), "d": ("alpha", 4), "q": ("alpha-q", 5),
          "x": ("beta", 6)}


@pytest.fixture(scope="module")
def snapshots():
    out = {}
    for name, (model, seed) in MODELS.items():
        fp = collect_sync(model, SUITE, label=name, seed=seed)
        fp.id, fp.endpoint.base_url = name, f"http://{name}.test/v1"
        out[name] = fp
    return out


def pick(snapshots, names):
    return [snapshots[n].model_copy(deep=True) for n in names]


def check(rep, name):
    return next(c for c in rep.checks if c.name == name)


# --- разбор и статистика ------------------------------------------------

@pytest.mark.parametrize("text", [
    ", ".join(map(str, ROW)),
    json.dumps(ROW),
    "Вот 120 чисел от 1 до 355:\n" + " ".join(map(str, ROW)) + "\nГотово, всего 120.",
    "\n".join(f"{i}. {v}" for i, v in enumerate(ROW, 1)),
    ", ".join(map(str, ROW[:60] + [999, 0] + ROW[60:] + [5] * 9)),
])
def test_parse_takes_the_list_and_nothing_else(text):
    assert numbers.parse(text, 120) == (ROW, None)


@pytest.mark.parametrize("text", ["", "Не могу выбрать.", ", ".join(["17"] * 100), "import random\nprint(1, 355)"])
def test_parse_rejects_short_answers(text):
    values, reason = numbers.parse(text, 300)
    assert values is None and reason.startswith("мало чисел")


@pytest.mark.parametrize("values, reason", [
    (list(range(1, 201)), "счёт по порядку"),
    (list(range(1, 355, 3)) + list(range(2, 355, 3)), "счёт по порядку"),
    (list(range(300, 100, -1)), "счёт по порядку"),
    ([(150 * i) % 355 + 1 for i in range(200)], "арифметическая прогрессия"),
    (ROW[:40] * 5, "повтор одного блока"),
])
def test_rule_made_lists_are_rejected(values, reason):
    assert numbers.parse(json.dumps(values), 200) == (None, reason)


def test_lost_separators_are_named():
    glued = [292683, 143529, 208477, 1161]
    values, reason = numbers.parse(json.dumps(ROW + glued * 5), 140)
    assert values is None and reason == "числа вне диапазона: 20 из 140"
    assert numbers.parse(json.dumps(ROW + glued), 120) == (ROW, None)  # единичные сбои не мешают


def refusing(times: int):
    """Провайдер, который первые times раз вместо чисел считает подряд."""
    real, seen = fake_transport(3), {}

    def handler(req):
        body = json.loads(req.content)
        prompt = body["messages"][-1]["content"]
        if "355" not in prompt:
            return real.handler(req)
        seen[prompt] = seen.get(prompt, 0) + 1
        if seen[prompt] > times:
            return real.handler(req)
        return httpx.Response(200, json={"model": "alpha", "choices": [
            {"message": {"content": json.dumps(list(range(1, 301)))}, "finish_reason": "stop"}], "usage": {}})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), seen


@pytest.mark.parametrize("times, kept", [(3, 12), (4, 0)])
def test_bad_answer_is_asked_once_more_and_explained(times, kept):
    http, seen = refusing(times)

    async def go():
        async with ChatClient("http://x/v1", "alpha", http=http, own_http=True) as c:
            return await collect(c, SUITE, label="t")
    fp = asyncio.run(go())
    assert len(fp.numbers) == kept and set(seen.values()) == {4}
    lost = fp.collection.get("numbers_rejected", {})
    assert len(lost) == 12 - kept
    for x in lost.values():
        assert x["reason"] == "счёт по порядку" and x["attempts"] == 4 and x["text"].startswith("[1, 2, 3")
    assert any("счёт по порядку ×12" in n for n in fp.notices) is (kept == 0)


def stopping_early(times: int):
    """Модель, которая первые times раз обрывает ряд на 33 числах: так ведёт себя Qwen3.6 IQ3."""
    real, seen = fake_transport(3), {}

    def handler(req):
        body = json.loads(req.content)
        prompt = body["messages"][-1]["content"]
        if "355" not in prompt:
            return real.handler(req)
        seen[prompt] = seen.get(prompt, 0) + 1
        if seen[prompt] > times:
            return real.handler(req)
        row = random.Random(seen[prompt]).sample(range(1, 356), 33)
        return httpx.Response(200, json={"model": "alpha", "choices": [
            {"message": {"content": json.dumps(row)}, "finish_reason": "stop"}], "usage": {}})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), seen


@pytest.mark.parametrize("times, kept", [(3, 12), (6, 12), (99, 0)])
def test_early_stop_is_retried_longer_but_within_budget(times, kept):
    http, seen = stopping_early(times)

    async def go():
        async with ChatClient("http://x/v1", "alpha", http=http, own_http=True) as c:
            return await collect(c, SUITE, label="t")
    fp = asyncio.run(go())
    assert len(fp.numbers) == kept and max(seen.values()) <= numbers.SHORT_ATTEMPTS
    assert sum(seen.values()) <= 12 * numbers.ATTEMPTS + numbers.SPARE_ATTEMPTS
    assert fp.collection["numbers_retries"] == {"мало чисел": sum(seen.values()) - 12}
    assert any("получено 0 из 12 рядов; не получены" in n for n in fp.notices) is (kept == 0)


def draw(rng, weights, prompts=12):
    return {f"p{i}": list(rng.choice(355, 300, p=weights) + 1) for i in range(prompts)}


def test_false_alarms_match_alpha_and_other_model_is_found():
    rng = np.random.default_rng(0)
    w, other = (x / x.sum() for x in rng.gamma(0.6, size=(2, 355)))
    p = [numbers.compare(draw(rng, w), draw(rng, w))["p_value"] for _ in range(300)]
    assert np.mean(np.array(p) < 0.05) < 0.09
    res = numbers.compare(draw(rng, w), draw(rng, other))
    assert res["p_value"] < 0.001 and res["separation"] > 0.2


def test_compare_is_symmetric_and_handles_edge_cases():
    rng = np.random.default_rng(1)
    w = np.full(355, 1 / 355)
    a, b = draw(rng, w), draw(rng, w)
    assert numbers.compare(a, b) == pytest.approx(numbers.compare(b, a))
    assert numbers.compare(a, a) == {"prompts": 12, "separation": 0.0, "p_value": 1.0}
    assert numbers.compare(a, {}) is None
    assert numbers.compare(draw(rng, w, 20), draw(rng, w, 20))["prompts"] == 20  # случайные перестановки


# --- набор, сбор, сравнение ---------------------------------------------

def test_default_suite_probes_state_their_count():
    probes = load_suite("default").numbers.probes
    assert len(probes) == 18 and all("355" in p.prompt and "JSON" in p.prompt for p in probes)
    assert all("Do not" in p.prompt or "do not" in p.prompt or "Не считай" in p.prompt for p in probes)
    with pytest.raises(ValidationError):
        NumberProbe(id="x", count=300, prompt="Назови 200 чисел")


def test_collected_numbers_separate_models(snapshots):
    a = snapshots["a"]
    assert len(a.numbers) == 12 and a.planned_probes["num"] == 12
    same = compare(a, snapshots["b"])
    assert check(same, "numbers").status == "pass" and same.relation == "same_model"
    assert check(compare(a, snapshots["x"]), "numbers").status == "warn"
    assert check(compare(a, snapshots["q"]), "numbers").status == "warn"


def test_numbers_and_texts_together_replace_logprobs(snapshots):
    a, b = pick(snapshots, "ab")
    a.logprobs = {}
    assert compare(a, b).relation == "same_model"
    a.numbers = {}
    assert compare(a, b).relation == "unknown"


def test_numbers_skipped_for_damaged_or_old_snapshots(snapshots):
    a, b = pick(snapshots, "ab")
    for texts in a.samples.values():
        texts[:4] = ["The lastымеховым мехом"] * 4
    assert check(compare(a, b), "numbers").status == "skip"
    old = pick(snapshots, "b")[0]
    old.numbers = {}
    old.probe_hashes = {k: v for k, v in old.probe_hashes.items() if not k.startswith("num:")}
    assert check(compare(snapshots["a"], old), "numbers").status == "skip"


def test_long_answers_get_a_longer_timeout(monkeypatch):
    seen = {}
    real = ChatClient._chat_once

    async def spy(self, body, timeout):
        seen.setdefault("355" in body["messages"][-1]["content"], set()).add(timeout)
        return await real(self, body, timeout)

    monkeypatch.setattr(ChatClient, "_chat_once", spy)
    collect_sync("alpha", SUITE, label="t", seed=7)
    assert seen == {True: {NUMBERS_TIMEOUT_S}, False: {120.0}}


# --- согласие без эталона -----------------------------------------------

def test_majority_found_and_outsiders_named(snapshots):
    r = consensus.analyze(pick(snapshots, "abcdqx"))
    assert r["status"] == "found" and r["group"] == ["a", "b", "c", "d"]
    rows = {s["id"]: s for s in r["snapshots"]}
    assert rows["a"]["deviates"] == [] and {"tokenizer", "logprobs", "mmd"} <= set(rows["x"]["deviates"])
    assert "logprobs" in rows["q"]["deviates"]
    base = r["baseline"]["distance"]
    assert base["numbers"]["n"] == 4 and rows["x"]["distance"]["numbers"] > base["numbers"]["max"]
    assert rows["q"]["distance"]["logprobs"] > base["logprobs"]["max"]
    assert r["baseline"]["tokenizer"] == snapshots["a"].tokenizer_deltas
    text = consensus.render(r)
    assert "большинство согласно (4 из 6)" in text and "❌ x" in text


def test_no_majority_no_baseline(snapshots):
    assert consensus.analyze(pick(snapshots, "abqx"))["status"] == "split"
    few = consensus.analyze(pick(snapshots, "ab"))
    assert few["status"] == "too_few" and "baseline" not in few and few["pairs"]


def test_one_provider_cannot_confirm_itself(snapshots):
    fps = pick(snapshots, "abc")
    for fp in fps:
        fp.endpoint.base_url = "http://same.test/v1"
    assert consensus.analyze(fps)["status"] == "single_host"


def test_trusted_snapshot_outweighs_majority(snapshots):
    fps = pick(snapshots, "abcx")
    fps[-1].trusted = True
    r = consensus.analyze(fps)
    assert r["group"] == ["a", "b", "c"] and r["trusted_outside"] == ["x"]
    assert "верьте ему, а не большинству" in consensus.render(r)


def test_one_random_mismatch_does_not_break_the_group(snapshots, monkeypatch):
    fps = pick(snapshots, "abcd") + pick(snapshots, "a")
    fps[-1].id = "e"
    real = numbers.compare

    def flaky(x, y):
        res = real(x, y)
        return {**res, "p_value": 0.0} if x == fps[1].numbers and y == fps[2].numbers else res

    monkeypatch.setattr(numbers, "compare", flaky)
    r = consensus.analyze(fps)
    assert r["group"] == ["a", "d", "e"]
    assert [s["id"] for s in r["snapshots"] if s["disputed"]] == ["b", "c"]


def test_other_conditions_and_missing_numbers_excluded(snapshots):
    fps = pick(snapshots, "abcdx")
    fps[3].probe_hashes = {k: "другой режим" for k in fps[3].probe_hashes}
    fps[4].numbers = {}
    r = consensus.analyze(fps)
    rows = {s["id"]: s for s in r["snapshots"]}
    assert r["group"] == ["a", "b", "c"]
    assert "другие условия" in rows["d"]["excluded"] and rows["x"]["excluded"] == "нет числовой пробы"


def test_cli_consensus(snapshots, tmp_path, capsys):
    for fp in pick(snapshots, "abcx"):
        fp.save(tmp_path / f"{fp.id}.json")
    newer = pick(snapshots, "a")[0]  # повторный снимок того же провайдера не даёт второго голоса
    newer.id, newer.created_at = "a2", "2999-01-01T00:00:00Z"
    newer.save(tmp_path / "a2.json")
    lib = ["--library", str(tmp_path)]
    assert cli.main(["consensus", "--model", "alpha", "--model", "beta", "--json", *lib]) == 0
    r = json.loads(capsys.readouterr().out)
    assert sorted(r["group"]) == ["a2", "b", "c"] and r["voters"] == 4
    assert cli.main(["consensus", "b", "c", *lib]) == cli.EXIT["inconclusive"]
    assert cli.main(["consensus", *lib]) == 1
    assert cli.main(["consensus", "--model", "нет такой", *lib]) == 1


def test_cli_collects_only_chosen_sections(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ChatClient", lambda *a, **kw: ChatClient(*a, **kw, http=fake_http(), own_http=True))
    base = ["collect", "--canonical", "alpha", "--base-url", "http://x/v1", "--model", "alpha", "--label", "x", "--library", str(tmp_path), "-q"]
    assert cli.main([*base, "--only", "numbers"]) == 0
    fp = Fingerprint.load(next(tmp_path.glob("*.json")))
    assert len(fp.numbers) == 18 and not fp.samples and not fp.logprobs and not fp.agent
    capsys.readouterr()
    assert cli.main([*base, "--only", "числа"]) == 1
    assert "есть tokenizer" in capsys.readouterr().err


# --- рассуждение вместо чисел ---------------------------------------------

LONG_ROW = [int(x) for x in np.random.default_rng(1).integers(1, 356, 300)]


def moody(obeys: bool, reasoning: str = "думаю", finish: str = "length"):
    """Как pvapi: на вопрос и на короткий список отвечает сразу, а на просьбе о 300 числах рассуждает."""
    real, seen = fake_transport(3), {"long": 0}

    def handler(req):
        body = json.loads(req.content)
        if "300 numbers" not in body["messages"][-1]["content"]:
            return httpx.Response(200, json={"choices": [{"message": {"content": "391"}, "finish_reason": "stop"}], "usage": {}})
        seen["long"] += 1
        if obeys and body.get("enable_thinking") is False:
            return real.handler(httpx.Request("POST", "http://x", json={**body, "model": "alpha"}))
        return httpx.Response(200, json={"choices": [{"message": {"content": "", "reasoning": reasoning},
                                                      "finish_reason": finish}], "usage": {}})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), seen


def gather(http, thinking):
    async def go():
        async with ChatClient("http://x/v1", "alpha", http=http, own_http=True) as c:
            return await collect(c, Suite.model_validate({"name": "n", "numbers": SUITE.numbers.model_dump()}),
                                 label="t", thinking=thinking)
    return asyncio.run(go())


def test_thinking_only_on_long_task_is_noticed_and_disabled():
    fp = gather(moody(obeys=True)[0], "auto")
    assert fp.collection["thinking_via"] == "enable_thinking" and len(fp.numbers) == 12


def test_thinking_on_short_probes_switches_to_minimal():
    """Как pvapi: на вопрос отвечает сразу, а на семплах рассуждает и не успевает ответить. Прежде такой прогон пропадал."""
    def handler(req):
        body = json.loads(req.content)
        if "17 * 23" in body["messages"][-1]["content"]:
            message, finish = {"content": "391"}, "stop"
        elif body["max_tokens"] < 1000:
            message, finish = {"content": "", "reasoning": "думаю"}, "length"
        else:
            message, finish = {"content": "\n\nответ", "reasoning": "думаю"}, "stop"
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": finish}],
                                         "usage": {"completion_tokens": 5, "prompt_tokens": 9}})

    async def go(thinking):
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with ChatClient("http://x/v1", "alpha", http=http, own_http=True) as c:
            return await collect(c, Suite.model_validate({"name": "n", "sampling": SUITE.sampling.model_dump()}), label="t", thinking=thinking)
    fp = asyncio.run(go("auto"))
    assert fp.collection["thinking"] == "minimal" and sum(map(len, fp.samples.values())) == 96
    with pytest.raises(ThinkingError, match="на коротких пробах рассуждает в 4 из 4"):
        asyncio.run(go("off"))


@pytest.mark.parametrize("mode", ["auto", "off"])
@pytest.mark.parametrize("reasoning, finish, misplaced", [("думаю", "length", False), (json.dumps(LONG_ROW), "stop", True)])
def test_numbers_skipped_when_long_task_always_thinks(mode, reasoning, finish, misplaced):
    """Остальные пробы короткие, поэтому режим off для них сохраняется, а числа не тратят токены впустую."""
    http, seen = moody(False, reasoning, finish)
    fp = gather(http, mode)
    assert fp.collection["thinking"] == "off" and fp.collection["thinking_via"] == "не требуется"
    assert fp.numbers == {} and seen["long"] == 1 + len(DIALECTS)  # только проверка, ни одной пробы
    note = fp.collection["numbers_skipped"]
    assert note["answer_in_reasoning"] is misplaced and note["finish_reason"] == finish and note["reasoning"]
    text = next(f["text"] for f in fp.summary["findings"] if f["code"] == "numbers_skipped")
    assert ("путает его с ответом" in text) is misplaced


def test_reasoning_instead_of_numbers_is_reported(monkeypatch):
    """Предварительная проверка ничего не заметила, но рассуждения появились в самих пробах."""
    async def missed(_client, _task, short):
        return "не требуется", None
    monkeypatch.setattr("backend_fingerprint.collector.disable_thinking", missed)
    http, seen = moody(obeys=False)
    fp = gather(http, "off")
    assert seen["long"] == 24 and fp.numbers == {}  # две попытки, а не четыре
    lost = fp.collection["numbers_rejected"].values()
    assert {(x["reason"], x["reasoning"]) for x in lost} == {("рассуждение вместо ответа", "думаю")}
    assert fp.collection["reasoning_share"] == 1.0 and any("рассуждения отключены, но" in e for e in fp.errors)
    codes = {f["code"] for f in fp.summary["findings"]}
    assert {"thinking_leaks", "numbers_lost"} <= codes and "встретились в 100%" in fp.summary["thinking"]["text"]


def test_few_common_answers_can_show_difference_but_not_sameness(snapshots):
    few = pick(snapshots, "abx")
    for fp in few:
        fp.numbers = {k: v for k, v in fp.numbers.items() if k not in ("n0", "n1", "n2")}
    same = check(compare(few[0], few[1]), "numbers")
    assert same.status == "skip" and same.metrics["prompts"] == 9 and "этого мало" in same.detail
    assert check(compare(few[0], few[2]), "numbers").status == "warn"
    assert consensus.analyze(few)["status"] == "too_few"
