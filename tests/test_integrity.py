"""Порча ответов: признаки, повторный снимок с concurrency=1, вывод в compare."""
from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from backend_fingerprint import integrity
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import check_integrity, compare, render_report
from conftest import FAKE_BASE
from fake_provider import fake_transport

STORY = [f"After {n} years of silent service the robot finally understood what love was." for n in range(30)]
TIPS = [f"Keep reproducible deployments across all environments, rule {n}." for n in range(30)]


def reasons(**samples) -> dict[str, int]:
    return integrity.inspect(samples)["reasons"]


@pytest.mark.parametrize("text, reason", [
    ("The lastымеховым мехом охотится на рыбу", "склейка алфавитов"),
    ("Карли finally found a flower", "смена языка внутри фразы"),
    ("He saw a 旧报纸 in the trash", "посторонняя письменность"),
    ("Осьминог — это уд() {", "обрывок кода"),
    ("A crisp breeze and, and, and, and, and", "зацикливание"),
    ("Name it %%%%%%%%%%%%%%%%", "зацикливание"),
])
def test_signs_in_one_answer(text, reason):
    assert reasons(p=[text] + ["Ordinary answer."] * 9) == {reason: 1}


@pytest.mark.parametrize("text", [
    "Kubernetes — это открытая платформа, SQL-запрос и Rust.",
    "```go\n// distance возвращает расстояние\nfunc distance() {\n```",
    "// CalculateCRC32 вычисляет контрольную сумму of data",
    "Группа **Static Bloom** — шум и цветение.\n\n----------------\n",
    "The robot — a friend — waved 🤖🤖🤖.",
    "",
])
def test_ordinary_text_is_clean(text):
    assert reasons(p=[text] + ["Ordinary answer."] * 9) == {}


@pytest.mark.parametrize("text", [
    "Automate testing, testing, and deployment", "Make reliability and reliability scale",
    "Users own their data, own their data, and earn", "Это просто текст или текст",
])
def test_word_or_phrase_repeated_in_a_row(text):
    assert reasons(p=[text] + ["Ordinary answer."] * 9) == {"повтор подряд": 1}


@pytest.mark.parametrize("text", [
    "The room grew smaller and smaller, again and again.", "Очень, очень тихий кот.",
    "Элендон\n\nЭлендон — это антилопа.", "Continuous integration and continuous deployment",
    "Automate testing so that automated testing scales", "The dog and the cat and the dog", "12345, 12345",
])
def test_ordinary_repeats_are_not_damage(text):
    assert reasons(p=[text] + ["Ordinary answer."] * 9) == {}


def test_fragment_of_another_probe():
    mixed = "After ten years the robot understood reproducible deployments across all environments"
    r = integrity.inspect({"story": STORY + [mixed], "tip": TIPS})
    assert r["reasons"] == {"текст другой пробы": 1}
    assert r["examples"][0]["reason"] == "текст пробы tip"
    assert reasons(story=STORY, tip=TIPS) == {}


def test_usual_property_of_probe_is_not_damage():
    assert reasons(code=[f"some_name_{'ab'[i % 2]} is fine" for i in range(20)]) == {}
    assert reasons(kanji=["漢字 word"] * 20) == {}


def test_single_oddities_do_not_mark_snapshot():
    r = integrity.inspect({"story": STORY + ["Нутриalementе"] * 2})
    assert r["flagged"] == 2 and not r["damaged"]
    assert integrity.inspect({"story": STORY + ["Нутриalementе"] * 3})["damaged"]
    assert not integrity.inspect({})["damaged"]


def test_oddities_in_one_or_two_probes_are_only_noted():
    clean = {f"p{i}": [f"Ordinary answer {n}." for n in range(20)] for i in range(5)}
    odd = "Нутриalementе"
    r = integrity.inspect({**clean, "p0": clean["p0"] + [odd] * 5, "p1": clean["p1"] + [odd]})
    assert (r["damaged"], r["localized"], r["probes"]) == (False, True, {"p0": 5, "p1": 1})
    r = integrity.inspect({**clean, **{p: clean[p] + [odd] * 2 for p in ("p0", "p1", "p2")}})
    assert (r["damaged"], r["localized"]) == (True, False)


def test_localized_oddities_do_not_trigger_recheck(suite):
    fp, state = run(suite, "one_probe")
    d = fp.collection["integrity"]
    assert d["localized"] and set(d["probes"]) == {"s0"} and "parallel" not in d
    assert fp.collection["concurrency"] == 4 and max(state["peak"]) == 4
    assert any("свойство модели" in n for n in fp.notices)
    ref, _ = run(suite, "never", trusted=True)
    check = check_integrity(fp, ref)
    assert check.status == "pass" and "s0" in check.detail


def provider(mode: str):
    """mode: load — портит ответы только при параллельных запросах, always — всегда, never — никогда,
    one_probe — всегда, но только в пробе s0."""
    inner, state = fake_transport(0), {"now": 0, "n": 0, "peak": []}

    async def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        state["now"] += 1
        await asyncio.sleep(0)
        busy = state["now"] > 1
        state["peak"].append(state["now"])
        await asyncio.sleep(0)
        res = inner.handler(req)
        state["now"] -= 1
        only_here = mode != "one_probe" or body["messages"][-1]["content"].endswith("probe 0")
        if body.get("temperature") == 1.0 and not body.get("stream") and only_here:
            state["n"] += 1
            if state["n"] % 5 == 0 and (mode in ("always", "one_probe") or mode == "load" and busy):
                data = json.loads(res.content)
                data["choices"][0]["message"]["content"] = "The lastымеховым мехом"
                return httpx.Response(200, json=data)
        return res

    return handler, state


def run(suite, mode, *, trusted=False, **kw):
    handler, state = provider(mode)

    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=30)
        async with ChatClient(FAKE_BASE, "alpha", "k", http=http, own_http=True) as c:
            return await collect(c, suite, label="m", rng=random.Random(0), trusted=trusted, **kw)
    return asyncio.run(go()), state


def test_clean_provider_is_collected_once(suite):
    fp, state = run(suite, "never")
    assert fp.collection["concurrency"] == 4 and "parallel" not in fp.collection["integrity"]
    assert not any("испорчен" in n for n in fp.notices) and max(state["peak"]) == 4


def test_damage_under_load_switches_to_serial(suite):
    fp, _ = run(suite, "load")
    d = fp.collection["integrity"]
    assert fp.collection["concurrency"] == 1
    assert d["parallel"]["damaged"] and d["parallel"]["concurrency"] == 4 and d["flagged"] == 0
    assert "порча пропала" in fp.notices[0] and fp.errors == []
    assert all(len(v) == suite.sampling.n for v in fp.samples.values())  # выборки не смешаны
    assert len(fp.latency.ttft_ms) == suite.latency.runs


def test_vanished_damage_is_still_reported(suite):
    ref, _ = run(suite, "never", trusted=True)
    fp, _ = run(suite, "load")
    rep = compare(fp, ref)
    assert rep.verdict == "warn" and rep.check("mmd").status == "pass"
    assert "concurrency=1" in rep.check("integrity").detail


def test_constant_damage_is_not_blamed_on_load(suite):
    fp, _ = run(suite, "always")
    assert fp.collection["concurrency"] == 1 and fp.collection["integrity"]["damaged"]
    assert "порча осталась" in fp.notices[0]
    ref, _ = run(suite, "never", trusted=True)
    rep = compare(fp, ref)
    assert rep.check("integrity").status == "warn" and "склейка алфавитов" in render_report(rep)
    if rep.check("mmd").status == "fail":
        assert any("не доказывает подмену" in w for w in rep.warnings)
    # Одинаково «шумная» модель у кандидата и эталона — не повод для предупреждения.
    assert check_integrity(fp, run(suite, "always", trusted=True)[0]).status == "pass"


def test_recheck_can_be_disabled(suite):
    fp, _ = run(suite, "load", recheck=False)
    assert fp.collection["concurrency"] == 4 and fp.collection["integrity"]["damaged"]
    assert fp.notices[0].startswith("испорчено не менее")


def test_serial_collection_is_not_repeated(suite):
    fp, state = run(suite, "always", concurrency=1)
    assert max(state["peak"]) == 1 and "parallel" not in fp.collection["integrity"]
    assert sum(1 for _ in state["peak"]) < 250
