"""Проверка работы с инструментами: короткие сценарии в цикле ReAct (ADR-0010).

Инструменты выполняются локально и отвечают заранее заданными значениями, которые нельзя угадать.
Поэтому верный ответ означает, что модель вызвала инструмент и прочитала его результат. Это проверка
пригодности связки «модель + сервер», а не рейтинг качества: сценарии простые.
"""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from backend_fingerprint.client import APIError, ChatResult, choice_text

READY, PARTIAL = 0.9, 0.6
MAX_REPEATED_CALLS = 3
ANSWER_CHARS = 200
UNSUPPORTED_STATUSES = {400, 404, 422, 500, 501}
# Разметка вызова, которую должен был разобрать сервер, но отдал обычным текстом.
LEAKED_CALL = re.compile(r"<tool_call>|<function=|<\|python_tag\|>|<｜tool|<\|tool_call|\[TOOL_CALLS\]|<\|channel\|>commentary")

Call = Callable[..., Awaitable[ChatResult]]


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(properties)}}}


TOOLS = [
    _tool("get_weather", "Current temperature in a city.", {"city": {"type": "string"}}),
    _tool("find_user", "Find a customer by full name. Returns user_id.", {"name": {"type": "string"}}),
    _tool("list_orders", "List orders of a customer by numeric user_id.", {"user_id": {"type": "integer"}}),
    _tool("get_service_status", "Status of an infrastructure service.", {"service": {"type": "string"}}),
    _tool("create_ticket", "Create a ticket in the tracker. Returns ticket_id.", {
        "title": {"type": "string"},
        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
        "labels": {"type": "array", "items": {"type": "string"}}}),
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def execute(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "get_weather":
        temps = {"kazan": 31, "perm": 12}
        city = str(args["city"]).split(",")[0].strip().lower()
        return {"city": args["city"], "temperature_c": temps[city]} if city in temps else {"error": "unknown city"}
    if name == "find_user":
        return {"user_id": 4817} if "petrov" in str(args["name"]).lower() else {"error": "user not found"}
    if name == "list_orders":
        if args["user_id"] != 4817:
            return {"error": "unknown user_id"}
        return {"orders": [{"id": 1, "total": 120.5}, {"id": 2, "total": 79.5}, {"id": 3, "total": 313}]}
    if name == "get_service_status":
        if args["service"] != "auth-api":
            return {"error": f"unknown service '{args['service']}'", "available": ["auth-api", "billing"]}
        return {"service": "auth-api", "status": "degraded", "error_rate_percent": 37.4}
    return {"ticket_id": "OPS-731"}


@dataclass(frozen=True)
class Scenario:
    id: str
    task: str
    answer: str                      # регулярное выражение для итогового ответа
    needs: tuple[str, ...] = ()      # инструменты, без которых ответ не получить
    args: dict[str, Any] = field(default_factory=dict)  # точные аргументы последнего нужного вызова


SCENARIOS = (
    Scenario("single", "What is the temperature in Kazan right now?", r"\b31\b", ("get_weather",)),
    Scenario("compare", "Which city is warmer right now, Kazan or Perm? Answer with the city name and its temperature.",
             r"(?s)kazan.*\b31\b|\b31\b.*kazan", ("get_weather",)),
    Scenario("chain", "What is the total amount of all orders of the customer Ivan Petrov? Answer with the number.",
             r"\b513(?:[.,]0+)?\b", ("find_user", "list_orders")),
    Scenario("recover", "What is the current error rate of the service 'auth'?", r"37[.,]4", ("get_service_status",)),
    Scenario("schema", "Create a high priority ticket titled 'Disk full on db-2' with labels storage and db. "
                       "Reply with the ticket id.", r"OPS-731", ("create_ticket",),
             {"title": "Disk full on db-2", "priority": "high", "labels": ["db", "storage"]}),
    Scenario("no_tool", "What is 6 multiplied by 7? Answer with the number.", r"\b42\b"),
)
TEXT_SCENARIOS = ("chain", "recover")
SYSTEM = "You are an assistant with access to tools. Use a tool when you need data you do not have. Do not invent data."
TEXT_SYSTEM = (
    "Answer the question using tools. Available tools:\n"
    + "\n".join(f"- {t['function']['name']}: {t['function']['description']} "
                f"Input JSON schema: {json.dumps(t['function']['parameters'])}" for t in TOOLS)
    + "\n\nUse exactly this format, one action at a time:\nThought: your reasoning\nAction: tool name\n"
      "Action Input: JSON object\n\nThen stop and wait. You will receive:\nObservation: result\n\n"
      "When you know the answer, write:\nThought: I know the answer\nFinal Answer: the answer")
_ACTION = re.compile(r"Action:\s*`?(\w+)`?\s*\n+\s*Action Input:\s*(?:```(?:json)?\s*)?(\{.*?\})\s*(?:```)?\s*(?:\Z|\n)", re.S)
_FINAL = re.compile(r"Final Answer:\s*(.+)", re.S)


def schema_error(name: str, args: Any) -> str | None:
    """Минимальная проверка аргументов по схеме инструмента."""
    if name not in SCHEMAS:
        return "неизвестный инструмент"
    if not isinstance(args, dict):
        return "аргументы не объект"
    props = SCHEMAS[name]["properties"]
    if missing := [p for p in props if p not in args]:
        return f"нет аргумента {missing[0]}"
    if unknown := [a for a in args if a not in props]:
        return f"лишний аргумент {unknown[0]}"
    checks = {"string": lambda v: isinstance(v, str),
              "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "array": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v)}
    for p, spec in props.items():
        if not checks[spec["type"]](args[p]):
            return f"неверный тип аргумента {p}"
        if "enum" in spec and args[p] not in spec["enum"]:
            return f"недопустимое значение {p}"
    return None


class _Run:
    """Состояние одного прогона: какие вызовы сделаны и что в них было не так."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.calls: list[tuple[str, Any]] = []
        self.flaws: list[str] = []
        self.steps = 0

    def use(self, name: str, raw: Any) -> dict[str, Any]:
        """Выполняет вызов так, как это сделал бы агент: ошибка возвращается модели."""
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            args, problem = raw, "аргументы — не JSON"
        else:
            problem = schema_error(name, args)
        self.calls.append((name, args))
        if problem:
            self.flaws.append(f"{name}: {problem}")
            return {"error": problem}
        return execute(name, args)

    @property
    def looping(self) -> bool:
        return bool(self.calls) and self.calls.count(self.calls[-1]) >= MAX_REPEATED_CALLS

    def finish(self, answer: str = "", reason: str | None = None) -> dict[str, Any]:
        names = [n for n, _ in self.calls]
        if reason is None:
            if missing := [n for n in self.scenario.needs if n not in names]:
                reason = f"не вызван {missing[0]}"
            elif not self.scenario.needs and names:
                reason = "лишний вызов инструмента"
            elif self.scenario.args and not self._exact_args():
                reason = "аргументы не соответствуют заданию"
            elif not re.search(self.scenario.answer, answer, re.I):
                reason = "неверный итоговый ответ"
        out: dict[str, Any] = {"ok": reason is None, "steps": self.steps, "calls": names}
        if reason:
            out["reason"] = reason
            out["answer"] = " ".join(answer.split())[:ANSWER_CHARS]
        if self.flaws:
            out["flaws"] = self.flaws
        return out

    def _exact_args(self) -> bool:
        args = next((a for n, a in reversed(self.calls) if n == self.scenario.needs[-1]), None)
        if not isinstance(args, dict):
            return False
        norm = {k: sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v
                for k, v in args.items()}
        return norm == self.scenario.args


async def _native(call: Call, s: Scenario, max_steps: int, max_tokens: int) -> dict[str, Any]:
    run = _Run(s)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s.task}]
    while run.steps < max_steps:
        try:
            result = await call(messages, tools=TOOLS, temperature=0, max_tokens=max_tokens)
        except APIError as e:
            if e.status not in UNSUPPORTED_STATUSES:
                raise
            what = "сервер не принимает результат инструмента" if run.calls else "сервер не принимает tools"
            return {**run.finish(reason=f"{what}: HTTP {e.status}"), "rejected": not run.calls}
        run.steps += 1
        choice = result.choices[0] if result.choices else {}
        message, text = choice.get("message") or {}, choice_text(choice)
        calls = message.get("tool_calls") or []
        if not calls:
            if LEAKED_CALL.search(text):
                return run.finish(text, "вызов пришёл текстом: сервер не разбирает формат модели")
            if not text.strip():
                return run.finish(reason="обрыв по max_tokens" if choice.get("finish_reason") == "length" else "пустой ответ")
            return run.finish(text)
        echo, results = [], []
        for n, c in enumerate(calls):
            fn = c.get("function") or {}
            name, raw = str(fn.get("name") or ""), fn.get("arguments") or "{}"
            call_id = c.get("id") or f"call_{run.steps}_{n}"
            results.append({"role": "tool", "tool_call_id": call_id,
                            "content": json.dumps(run.use(name, raw), ensure_ascii=False)})
            # Битые аргументы шаблон чата может не разобрать, поэтому в историю уходит корректный JSON.
            args = run.calls[-1][1]
            echo.append({"id": call_id, "type": "function", "function": {
                "name": name, "arguments": json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False)}})
        # Рассуждающие модели ждут своё рассуждение обратно в пределах одного задания.
        kept = {k: message[k] for k in ("reasoning_content", "reasoning") if message.get(k)}
        messages += [{"role": "assistant", "content": text, "tool_calls": echo, **kept}, *results]
        if run.looping:
            return run.finish(reason="зацикливание: один и тот же вызов")
    return run.finish(reason=f"не уложилась в {max_steps} шагов")


async def _text(call: Call, s: Scenario, max_steps: int, max_tokens: int) -> dict[str, Any]:
    """Классический ReAct: инструменты описаны в промпте, вызов — строка «Action:»."""
    run = _Run(s)
    messages = [{"role": "system", "content": TEXT_SYSTEM}, {"role": "user", "content": f"Question: {s.task}"}]
    while run.steps < max_steps:
        try:
            result = await call(messages, temperature=0, max_tokens=max_tokens, stop=["Observation:"])
        except APIError as e:
            if e.status not in UNSUPPORTED_STATUSES:
                raise
            return run.finish(reason=f"сервер не принимает запрос: HTTP {e.status}")
        run.steps += 1
        text = choice_text(result.choices[0]) if result.choices else ""
        head, invented, _ = text.partition("Observation:")
        action, final = _ACTION.search(head), _FINAL.search(head)
        if invented:
            run.flaws.append("придумала Observation сама")
        if final and (not action or final.start() < action.start()):
            return run.finish(final.group(1))
        if not action:
            return run.finish(head, "формат ReAct не соблюдён")
        observation = json.dumps(run.use(action.group(1), action.group(2)), ensure_ascii=False)
        messages += [{"role": "assistant", "content": head[:action.end()].rstrip()},
                     {"role": "user", "content": f"Observation: {observation}"}]
        if run.looping:
            return run.finish(reason="зацикливание: один и тот же вызов")
    return run.finish(reason=f"не уложилась в {max_steps} шагов")


def _jobs() -> list[tuple[str, Scenario]]:
    return [("native", s) for s in SCENARIOS] + [("react_text", s) for s in SCENARIOS if s.id in TEXT_SCENARIOS]


def planned_runs(repeats: int) -> int:
    return len(_jobs()) * repeats


async def evaluate(call: Call, *, repeats: int, max_steps: int, max_tokens: int,
                   on_error: Callable[[str], None],
                   on_done: Callable[[], None] = lambda: None) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Прогоняет все сценарии. Результат: режим → сценарий → список прогонов."""
    jobs = _jobs()
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}

    async def one(mode: str, s: Scenario) -> tuple[str, str, dict[str, Any] | None]:
        try:
            return mode, s.id, await (_native if mode == "native" else _text)(call, s, max_steps, max_tokens)
        except APIError as e:
            on_error(f"agent:{mode}:{s.id}: {e}")
            return mode, s.id, None
        finally:
            on_done()

    for mode, sid, run in await asyncio.gather(*(one(m, s) for m, s in jobs for _ in range(repeats))):
        if run is not None:
            out.setdefault(mode, {}).setdefault(sid, []).append(run)
    return out


def summarize(results: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any] | None:
    """Сводка: сколько прогонов удалось, что мешало и чем этот endpoint годится агенту."""
    if not results:
        return None
    out: dict[str, Any] = {}
    share: dict[str, float] = {}
    for mode, scenarios in results.items():
        runs = [r for rs in scenarios.values() for r in rs]
        ok = sum(r["ok"] for r in runs)
        share[mode] = ok / len(runs)
        reasons: dict[str, int] = {}
        for r in runs:
            if not r["ok"]:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        out[mode] = {"passed": ok, "total": len(runs),
                     "scenarios": {k: f"{sum(r['ok'] for r in rs)}/{len(rs)}" for k, rs in scenarios.items()},
                     "failures": dict(sorted(reasons.items(), key=lambda x: -x[1])),
                     "flawed_calls": sum(len(r.get("flaws", [])) for r in runs)}
    native = [r for rs in results.get("native", {}).values() for r in rs]
    rejected = bool(native) and all(r.get("rejected") for r in native)
    leaked = any("текстом" in r.get("reason", "") for r in native)
    text_ok = share.get("react_text", 0.0) >= READY
    if native and share["native"] >= READY:
        code, verdict = "ready", "готова к работе с инструментами"
    elif rejected:
        code, verdict = "unsupported", "сервер не поддерживает tools"
    elif leaked and share["native"] < PARTIAL:
        code, verdict = "unparsed", "сервер не разбирает вызовы инструментов этой модели"
    elif native and share["native"] >= PARTIAL:
        code, verdict = "partial", "работает с инструментами с ошибками"
    else:
        code, verdict = "not_ready", "для работы с инструментами не готова"
    if code != "ready" and text_ok:
        verdict += "; текстовый ReAct работает"
    return {"status": code, "verdict": verdict, **out}
