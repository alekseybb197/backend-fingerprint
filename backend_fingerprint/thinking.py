"""Отключение рассуждений с проверкой результата.

Единого параметра у OpenAI-совместимых API нет, а неподдерживаемый параметр одни
серверы отвергают (400), другие молча игнорируют. Поэтому способ подбирается по
факту: принят тот, после которого модель действительно ответила без рассуждения.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BeforeValidator

from backend_fingerprint.client import APIError, ChatClient, ChatResult, choice_text, reasoning_text

# YAML 1.1 читает off без кавычек как False.
ThinkingMode = Annotated[Literal["off", "as-is"], BeforeValidator(lambda v: "off" if v is False else v)]
REJECTED = {400, 404, 422, 501}
PREFLIGHT_PROMPT = "What is 17 * 23? Answer with the number only."
PREFLIGHT_MAX_TOKENS = 512

# Порядок важен: сначала самый распространённый способ (vLLM, SGLang, llama.cpp).
DIALECTS: dict[str, dict[str, Any]] = {
    "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}},
    "enable_thinking": {"enable_thinking": False},
    "thinking.type": {"thinking": {"type": "disabled"}},
    "reasoning_effort": {"reasoning_effort": "none"},
}


class ThinkingError(RuntimeError):
    """Рассуждения не удалось отключить: собирать пробы ответа бессмысленно."""


def user_controls_thinking(extra_body: dict[str, Any]) -> bool:
    """Пользователь уже задал режим сам — его параметры не трогаем."""
    kwargs = extra_body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and {"enable_thinking", "thinking"} & kwargs.keys():
        return True
    return bool({"enable_thinking", "thinking", "reasoning_effort", "reasoning"} & extra_body.keys())


def choice_thinks(choice: dict[str, Any]) -> bool:
    text = choice_text(choice)
    return bool(reasoning_text(choice.get("message") or {})) or "<think>" in text or "</think>" in text


def _preflight_thinks(result: ChatResult) -> bool:
    if not result.choices:
        raise ThinkingError("проверка рассуждений: endpoint вернул пустой список choices")
    choice = result.choices[0]
    details = result.usage.get("completion_tokens_details") or {}
    # На «ответь только числом» 512 токенов нужны лишь рассуждению — даже если сервер
    # без reasoning parser отдаёт его обычным текстом в content.
    return (choice_thinks(choice) or bool(details.get("reasoning_tokens"))
            or choice.get("finish_reason") == "length" or not choice_text(choice).strip())


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


async def disable_thinking(client: ChatClient) -> str:
    """Подбирает способ и записывает его в client.extra_body. Возвращает имя способа."""
    original = client.extra_body
    messages = [{"role": "user", "content": PREFLIGHT_PROMPT}]
    params = {"max_tokens": PREFLIGHT_MAX_TOKENS, "temperature": 0}
    if not _preflight_thinks(await client.chat(messages, **params)):
        return "не требуется"
    tried = []
    for name, patch in DIALECTS.items():
        client.extra_body = _merge(original, patch)
        try:
            result = await client.chat(messages, **params)
        except APIError as e:
            if e.status not in REJECTED:
                client.extra_body = original
                raise
            tried.append(f"{name}: HTTP {e.status}")
            continue
        if not _preflight_thinks(result):
            return name
        tried.append(f"{name}: без эффекта")
    client.extra_body = original
    raise ThinkingError(
        "модель рассуждает, отключить не удалось (" + "; ".join(tried) + "). Задайте параметр провайдера "
        "через extra_body или снимайте отпечаток в режиме thinking=as-is с набором, где max_tokens достаточно велик")
