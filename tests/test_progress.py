"""Строка состояния: счёт проб, признаки жизни, вывод в терминал и в файл."""
from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import random
import re
import time

import httpx
import pytest

from backend_fingerprint import agent, cli, progress
from backend_fingerprint.catalog import load_scan_config
from backend_fingerprint.client import APIError, ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.probes import Suite
from backend_fingerprint.progress import Display, Tracker
from conftest import FAKE_BASE, SMALL_SUITE, fake_http
from test_catalog import run_scan, scan_env  # noqa: F401
from fake_provider import fake_transport


class Terminal(io.StringIO):
    encoding = "utf-8"

    def isatty(self) -> bool:
        return True


def screen(raw: str) -> str:
    """То, что осталось бы на экране: \\r и стирание строки."""
    lines = [""]
    for part in re.split(r"(\r|\x1b\[K|\n)", raw):
        if part == "\n":
            lines.append("")
        elif part == "\r":
            lines[-1] = "\r" + lines[-1].lstrip("\r")
        elif part == "\x1b[K":
            lines[-1] = "" if lines[-1].startswith("\r") else lines[-1]
        elif part:
            lines[-1] = part
    return "\n".join(lines)


def run_collect(suite, track, model="alpha", http=None, **kw):
    async def go():
        async with ChatClient(FAKE_BASE, model, "k", http=http or fake_http(), own_http=True, max_retries=1) as c:
            return await collect(c, suite, label="t", rng=random.Random(0), track=track, **kw)
    return asyncio.run(go())


class Recorder(Tracker):
    def __init__(self):
        super().__init__()
        self.seen: list[tuple[str, int, int]] = []

    def step(self):
        super().step()
        self.seen.append((self.stage, self.done, self.total))


def test_every_probe_counted_and_ends_at_total(suite):
    suite.agent = Suite.model_validate({**SMALL_SUITE, "agent": {"repeats": 1}}).agent
    t = Recorder()
    run_collect(suite, t)
    assert t.done == t.total == len(t.seen)
    assert [d for _, d, _ in t.seen] == list(range(1, t.total + 1)) and len({n for *_, n in t.seen}) == 1
    count = {s: sum(x[0] == s for x in t.seen) for s in ("пробы", "инструменты", "скорость")}
    assert count["инструменты"] == agent.planned_runs(1) and count["скорость"] == 2


def test_failed_requests_also_advance(suite):
    real = fake_transport(0)

    def handler(req):
        return httpx.Response(400, json={"error": "нет"}) if b"sampling" in req.content else real.handler(req)

    t = Recorder()
    run_collect(suite, t, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert t.done == t.total and t.errors == 96 and "ошибок 96" in t.render()


@pytest.mark.parametrize("second_fails", [False, True])
def test_recheck_starts_over(suite, monkeypatch, second_fails):
    from backend_fingerprint import integrity
    real, calls = integrity.inspect, []

    def inspect(samples):
        calls.append(1)
        return {**real(samples), "damaged": len(calls) == 1}

    t = Recorder()
    begin = t.begin

    def begin_or_fail(client):
        if second_fails and t.repeat:
            raise APIError(500, "упал")
        begin(client)

    monkeypatch.setattr("backend_fingerprint.collector.integrity.inspect", inspect)
    monkeypatch.setattr(t, "begin", begin_or_fail)
    run_collect(suite, t)
    assert t.done == t.total and t.repeat is not second_fails
    assert t.total == (2 if second_fails else t.seen[0][2])


def test_health_tells_waiting_from_silence():
    async def go():
        async with ChatClient(FAKE_BASE, "alpha", http=fake_http(), own_http=True) as c:
            t = Tracker()
            t.begin(c)
            assert "подготовка" in t.render() and "%" not in t.render()
            c.activity.in_flight, c.activity.last_reply = 4, time.monotonic()
            assert "ответ 0 с назад · ждём 4" in t.render()
            t.started -= 200
            c.activity.last_reply -= 95
            assert "ответа нет 1:35 · ждём 4" in t.render()
            c.gate.penalize(time.monotonic(), 20)
            assert re.search(r"429, пауза (19|20) с", t.render())
            c.gate._paused_until = 0.0
            assert "темп снижен" in t.render()
            c.gate.interval = c.gate.base_interval
            assert "темп" not in t.render()
    asyncio.run(go())


def test_retries_visible_and_nothing_left_in_flight():
    replies = [httpx.Response(503), httpx.Response(200, json={"choices": []})]

    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: replies.pop(0)))
        async with ChatClient(FAKE_BASE, "m", http=http, own_http=True) as c:
            await c.chat([{"role": "user", "content": "a"}])
            return c.activity
    a = asyncio.run(go())
    assert (a.in_flight, a.retries) == (0, 1) and a.last_reply


def drive(stream, body, monkeypatch, every=0.01):
    monkeypatch.setattr(progress, "REDRAW_S", every)
    monkeypatch.setattr(progress, "PLAIN_EVERY_S", every)

    async def go():
        async with Display(stream) as d:
            await body(d)
    asyncio.run(go())
    return stream.getvalue()


def test_terminal_line_redrawn_kept_short_and_erased(monkeypatch):
    monkeypatch.setenv("COLUMNS", "50")
    monkeypatch.setenv("TERM", "xterm")
    out = Terminal()
    handler = logging.StreamHandler(out)
    root = logging.getLogger()
    root.addHandler(handler)

    async def body(d):
        with d.track("очень длинная метка модели") as t:
            t.plan(4)
            t.step()
            await asyncio.sleep(0.05)
            d.say("сообщение")
            await asyncio.sleep(0.05)
            root.warning("журнал")
            await asyncio.sleep(0.05)

    try:
        raw = drive(out, body, monkeypatch)
    finally:
        root.removeHandler(handler)
    drawn = [x.split("\x1b")[0] for x in raw.split("\r") if "метка" in x]
    assert len(drawn) >= 3 and all(len(x) <= 49 for x in drawn)
    assert screen(raw).split("\n") == ["сообщение", "журнал", ""]
    assert not handler.filters


def test_file_gets_plain_lines(monkeypatch):
    out = io.StringIO()

    async def body(d):
        with d.track("m") as t:
            t.plan(4)
            t.step()
            await asyncio.sleep(0.05)
    raw = drive(out, body, monkeypatch)
    assert raw.startswith("m: 25% 1/4 0:00 · подготовка\n") and "\r" not in raw and "\x1b" not in raw


def test_several_models_share_one_line():
    d = Display(Terminal())
    with d.track("a") as a, d.track("b") as b:
        a.plan(4)
        a.step()
        b.plan(2)
        assert d.line() == "a 25% | b 0%"


def test_broken_output_does_not_break_collection():
    class Broken(Terminal):
        def write(self, _text):
            raise BrokenPipeError
    d = Display(Broken())
    with d.track("a"):
        d.draw()
    assert not d.enabled


def test_scan_labels_show_position(scan_env):  # noqa: F811
    tmp_path, path = scan_env
    labels = []

    @contextlib.contextmanager
    def track(label):
        labels.append(label)
        yield Tracker(label)

    run_scan(load_scan_config(path), tmp_path / "lib", track=track)
    assert labels == ["[1/5] alpha@bf16", "[2/5] beta@bf16", "[3/5] prov/alpha", "[4/5] prov/mystery", "[5/5] broken/x"]


@pytest.mark.parametrize("quiet", [False, True])
def test_quiet_silences_only_the_status_line(suite, tmp_path, monkeypatch, capsys, quiet):
    async def slow_collect(client, _suite, *, track, **_kw):
        track.begin(client)
        await asyncio.sleep(0.05)
        raise APIError(500, "упал")

    monkeypatch.setattr(cli, "collect", slow_collect)
    monkeypatch.setattr(progress, "PLAIN_EVERY_S", 0.01)
    rc = cli.main(["collect", "--canonical", "alpha", "--base-url", FAKE_BASE, "--model", "alpha", "--label", "x", "--library", str(tmp_path),
                   *(["-q"] if quiet else [])])
    err = capsys.readouterr().err
    assert rc == 1 and "упал" in err and ("подготовка" in err) is not quiet
