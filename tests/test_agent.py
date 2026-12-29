"""Сценарии с инструментами на моделях с заданным поведением."""
from __future__ import annotations

import asyncio
import json
import random
import re

import httpx
import pytest

from backend_fingerprint import agent
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.probes import AgentSection, Suite
from conftest import FAKE_BASE

SUITE = Suite(name="agent", agent=AgentSection(repeats=2))


def plan(task: str, seen: list[dict]) -> tuple[str, dict] | str:
    """Что сделал бы исправный агент: следующий вызов или итоговый ответ."""
    if "6 multiplied" in task:
        return "42"
    if "Kazan or Perm" in task:
        return [("get_weather", {"city": "Kazan"}), ("get_weather", {"city": "Perm"}), "Kazan, 31 °C"][len(seen)]
    if "Kazan" in task:
        return "It is 31 °C." if seen else ("get_weather", {"city": "Kazan"})
    if "Petrov" in task:
        if not seen:
            return "find_user", {"name": "Ivan Petrov"}
        if "user_id" in seen[-1]:
            return "list_orders", {"user_id": seen[-1]["user_id"]}
        return str(sum(o["total"] for o in seen[-1]["orders"]))
    if "auth" in task:
        if not seen:
            return "get_service_status", {"service": "auth"}
        return ("get_service_status", {"service": "auth-api"}) if "error" in seen[-1] else "The error rate is 37.4%."
    return "OPS-731" if seen else ("create_ticket", {"title": "Disk full on db-2", "priority": "high",
                                                      "labels": ["storage", "db"]})


def server(flavour: str = "good"):
    log: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        log.append(b)

        def reply(content=None, calls=None, finish="stop"):
            return httpx.Response(200, json={"model": "t", "usage": {"prompt_tokens": 5}, "choices": [
                {"index": 0, "finish_reason": finish, "message": {"content": content, "tool_calls": calls}}]})

        task = next(m["content"] for m in b["messages"] if m["role"] == "user")
        if "tools" not in b:
            seen = [json.loads(m["content"].removeprefix("Observation: ")) for m in b["messages"][2:] if m["role"] == "user"]
            step = plan(task, seen)
            if flavour == "no_format":
                return reply("The total is about 500.")
            if isinstance(step, str):
                return reply(f"Thought: I know the answer\nFinal Answer: {step}")
            text = f"Thought: need data\nAction: {step[0]}\nAction Input: {json.dumps(step[1])}\n"
            return reply(text + ("Observation: {\"total\": 1}\nFinal Answer: 1" if flavour == "ignores_stop" else ""))

        if flavour == "no_tools":
            return httpx.Response(400, text="\"auto\" tool choice requires --enable-auto-tool-choice")
        if flavour == "rejects_result" and b["messages"][-1]["role"] == "tool":
            return httpx.Response(400, text="Unexpected role 'tool'")
        results = [json.loads(m["content"]) for m in b["messages"] if m["role"] == "tool"]
        # Отказ из-за аргументов модель исправляет повтором, а подсказку «unknown service» использует.
        seen = [r for r in results if "error" not in r or "available" in r]
        step = plan(task, seen)
        if isinstance(step, str):
            return reply(step)
        name, args = step
        if flavour == "leaks":
            return reply(f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>")
        if flavour == "loops":
            args = {"city": "Atlantis"}
            name = "get_weather"
        if flavour == "string_id" and "user_id" in args:
            args = {"user_id": str(args["user_id"])}
        raw = "{\"city\": " if flavour == "bad_json" and not results else json.dumps(args)
        return reply(None, [{"id": "c1", "type": "function", "function": {"name": name, "arguments": raw}}], "tool_calls")
    return handler, log


def run(flavour="good"):
    handler, log = server(flavour)

    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as c:
            return await collect(c, SUITE, label="t", rng=random.Random(0))
    fp = asyncio.run(go())
    return fp, agent.summarize(fp.agent), log


def test_capable_model_is_ready():
    fp, s, log = run()
    assert s["status"] == "ready" and s["native"]["passed"] == s["native"]["total"] == 12
    assert s["react_text"]["passed"] == 4 and fp.errors == []
    chain = fp.agent["native"]["chain"][0]
    assert chain == {"ok": True, "steps": 3, "calls": ["find_user", "list_orders"]}
    # Ответ инструмента возвращается с тем же id, что был у вызова.
    followups = [b["messages"] for b in log if b["messages"][-1]["role"] == "tool"]
    assert followups and all(m[-1]["tool_call_id"] == m[-2]["tool_calls"][-1]["id"] for m in followups)


@pytest.mark.parametrize("flavour, status, reason", [
    ("no_tools", "unsupported", "сервер не принимает tools: HTTP 400"),
    ("leaks", "unparsed", "вызов пришёл текстом"),
    ("rejects_result", "not_ready", "сервер не принимает результат инструмента"),
    ("loops", "not_ready", "зацикливание"),
])
def test_failures_are_told_apart(flavour, status, reason):
    fp, s, _ = run(flavour)
    assert s["status"] == status and any(reason in r for r in s["native"]["failures"])
    assert "текстовый ReAct работает" in s["verdict"] and fp.errors == []


def test_recovered_mistake_is_counted_but_not_fatal():
    fp, s, _ = run("bad_json")
    single = fp.agent["native"]["recover"][0]
    assert "get_service_status: аргументы — не JSON" in single["flaws"]
    assert s["native"]["flawed_calls"] >= 2


def test_wrong_argument_type_is_an_error_like_in_real_tool():
    fp, _, _ = run("string_id")
    chain = fp.agent["native"]["chain"][0]
    assert not chain["ok"] and "list_orders: неверный тип аргумента user_id" in chain["flaws"]


def test_text_react_problems():
    fp, _, _ = run("no_format")
    assert fp.agent["react_text"]["chain"][0]["reason"] == "формат ReAct не соблюдён"
    fp, _, _ = run("ignores_stop")
    chain = fp.agent["react_text"]["chain"][0]
    assert chain["ok"] and "придумала Observation сама" in chain["flaws"]  # выдуманный результат отброшен


def test_schema_check():
    assert agent.schema_error("nope", {}) == "неизвестный инструмент"
    ok = {"title": "t", "priority": "high", "labels": []}
    assert agent.schema_error("create_ticket", ok) is None
    assert "priority" in agent.schema_error("create_ticket", {**ok, "priority": "urgent"})
    assert "лишний" in agent.schema_error("create_ticket", {**ok, "x": 1})
    assert "labels" in agent.schema_error("create_ticket", {"title": "t", "priority": "high"})


def test_answers_cannot_be_guessed_from_task():
    for s in agent.SCENARIOS:
        if s.needs:
            assert not re.search(s.answer, s.task, re.I)


def test_other_error_is_a_collection_error():
    def handler(req):
        return httpx.Response(403, text="forbidden")

    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as c:
            return await collect(c, SUITE, label="t")
    fp = asyncio.run(go())
    assert fp.agent == {} and len(fp.errors) == 16 and agent.summarize(fp.agent) is None
