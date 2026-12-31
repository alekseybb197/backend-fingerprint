"""Отключение рассуждений с проверкой результата, а где это невозможно — их сокращение.

Единого параметра у OpenAI-совместимых API нет, а неподдерживаемый параметр одни
серверы отвергают (400), другие молча игнорируют. Поэтому способ подбирается по
факту: принят тот, после которого модель действительно ответила без рассуждения.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BeforeValidator

from backend_fingerprint.client import APIError, ChatClient, ChatResult, choice_text, reasoning_text

# YAML 1.1 читает off без кавычек как False.
ThinkingMode = Annotated[Literal["auto", "off", "minimal", "as-is"], BeforeValidator(lambda v: "off" if v is False else v)]
REJECTED = {400, 404, 422, 501}
PREFLIGHT_PROMPT = "What is 17 * 23? Answer with the number only."
PREFLIGHT_MAX_TOKENS = 512
# Простой вопрос модель может решить без рассуждения, а на задание посложнее включить его.
PREFLIGHT_TASK = ("Choose 20 unrelated whole numbers from 1 to 355, with no order and no pattern. "
                  "Return only one JSON array of integers.")
# В режиме minimal рассуждение расходует тот же max_tokens, что и ответ, поэтому пробам
# добавляется запас. Он входит в контекст сравнения: менять — значит переснимать эталоны.
REASONING_HEADROOM = 1024

# Порядок важен: сначала самый распространённый способ (vLLM, SGLang, llama.cpp).
DIALECTS: dict[str, dict[str, Any]] = {
    "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}},
    # GigaChat 4: шаблон чата знает только имя reasoning.
    "chat_template_kwargs.reasoning": {"chat_template_kwargs": {"reasoning": False}},
    "enable_thinking": {"enable_thinking": False},
    "thinking.type": {"thinking": {"type": "disabled"}},
    "reasoning_effort": {"reasoning_effort": "none"},
    # Агрегаторы с форматом OpenRouter.
    "reasoning.enabled": {"reasoning": {"enabled": False}},
}


# Для моделей, у которых рассуждения не отключаются (gpt-oss и подобные).
MINIMAL_DIALECTS: dict[str, dict[str, Any]] = {
    "reasoning_effort": {"reasoning_effort": "low"},
    "chat_template_kwargs.reasoning_effort": {"chat_template_kwargs": {"reasoning_effort": "low"}},
}


class ThinkingError(RuntimeError):
    """Рассуждения не удалось отключить: собирать пробы ответа бессмысленно."""


def user_controls_thinking(extra_body: dict[str, Any]) -> bool:
    """Пользователь уже задал режим сам — его параметры не трогаем."""
    kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and {"enable_thinking", "thinking", "reasoning"} & kwargs.keys():
        return True
    return bool({"enable_thinking", "thinking", "reasoning_effort", "reasoning"} & extra_body.keys())


def choice_thinks(choice: dict[str, Any]) -> bool:
    text = choice_text(choice)
    return bool(reasoning_text(choice.get("message") or {})) or "<think>" in text or "</think>" in text


def hidden_reasoning(choice: dict[str, Any]) -> bool:
    """Рассуждение видно или, судя по пустому ответу, оборванному по длине, заняло весь max_tokens."""
    return choice_thinks(choice) or (choice.get("finish_reason") == "length" and not choice_text(choice).strip())


def _preflight_thinks(result: ChatResult) -> bool:
    if not result.choices:
        raise ThinkingError("проверка рассуждений: endpoint вернул пустой список choices")
    choice = result.choices[0]
    details = result.usage.get("completion_tokens_details") or {}
    # На «ответь только числом» 512 токенов нужны лишь рассуждению — даже если сервер
    # без reasoning parser отдаёт его обычным текстом в content.
    return (choice_thinks(choice) or bool(details.get("reasoning_tokens"))
            or choice.get("finish_reason") == "length" or not choice_text(choice).strip())


async def _thinks(client: ChatClient) -> bool:
    """Рассуждает ли модель хотя бы на одном из двух заданий."""
    params = {"max_tokens": PREFLIGHT_MAX_TOKENS, "temperature": 0}
    if _preflight_thinks(await client.chat([{"role": "user", "content": PREFLIGHT_PROMPT}], **params)):
        return True
    result = await client.chat([{"role": "user", "content": PREFLIGHT_TASK}], **params)
    choice = result.choices[0] if result.choices else {}
    details = result.usage.get("completion_tokens_details") or {}
    # Длинный ответ здесь ещё не рассуждение: слабая модель может писать числа без остановки.
    return bool(choice) and (hidden_reasoning(choice) or bool(details.get("reasoning_tokens")))


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


async def disable_thinking(client: ChatClient) -> str:
    """Подбирает способ и записывает его в client.extra_body. Возвращает имя способа."""
    original = client.extra_body
    if not await _thinks(client):
        return "не требуется"
    tried = []
    for name, patch in DIALECTS.items():
        client.extra_body = _merge(original, patch)
        try:
            thinks = await _thinks(client)
        except APIError as e:
            if e.status not in REJECTED:
                client.extra_body = original
                raise
            tried.append(f"{name}: HTTP {e.status}")
            continue
        if not thinks:
            return name
        tried.append(f"{name}: без эффекта")
    client.extra_body = original
    raise ThinkingError(
        "модель рассуждает, отключить не удалось (" + "; ".join(tried) + "). Задайте параметр провайдера "
        "через extra_body или снимайте отпечаток в режиме thinking=as-is с набором, где max_tokens достаточно велик")


async def limit_thinking(client: ChatClient) -> tuple[str, dict[str, int | None]]:
    """Сокращает рассуждения. Принят способ, при котором ответ отделён от рассуждения и помещается в лимит.

    Возвращает имя способа и расход токенов на пробный запрос до и после: по нему видно,
    не проигнорирован ли параметр.
    """
    original = client.extra_body
    messages = [{"role": "user", "content": PREFLIGHT_PROMPT}]
    params = {"max_tokens": PREFLIGHT_MAX_TOKENS, "temperature": 0}
    before = (await client.chat(messages, **params)).usage.get("completion_tokens")
    tried = []
    for name, patch in MINIMAL_DIALECTS.items():
        client.extra_body = _merge(original, patch)
        try:
            result = await client.chat(messages, **params)
        except APIError as e:
            if e.status not in REJECTED:
                client.extra_body = original
                raise
            tried.append(f"{name}: HTTP {e.status}")
            continue
        choice = result.choices[0] if result.choices else {}
        text = choice_text(choice)
        if not text.strip() or choice.get("finish_reason") == "length":
            tried.append(f"{name}: ответ не поместился в {PREFLIGHT_MAX_TOKENS} токенов")
        elif "<think>" in text or "</think>" in text:
            tried.append(f"{name}: рассуждение не отделено от ответа (на сервере нет reasoning parser)")
        else:
            return name, {"default": before, "minimal": result.usage.get("completion_tokens")}
    client.extra_body = original
    raise ThinkingError("рассуждения не удалось сократить (" + "; ".join(tried) + ")")
