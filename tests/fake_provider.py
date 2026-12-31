"""Фейковый OpenAI-совместимый провайдер для тестов.

Модели:
  alpha      — «оригинал»
  alpha-q    — те же веса, но «квантизованные» (детерминированный сдвиг логитов)
  alpha-sys  — оригинал, но провайдер подмешивает скрытый системный промпт (+17 токенов)
  alpha-mix  — 50% запросов alpha и 50% alpha-q с неизменным токенизатором
  alpha-nolp — оригинал за endpoint, который игнорирует параметр logprobs
  beta       — другое семейство: другой токенизатор и другие веса
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import httpx
import numpy as np

VOCAB = [" the", " a", " robot", " cat", " dog", " red", " blue", " green", " 42", " 7", " Paris", " and",
         " of", " to", " is", " was", " quick", " lazy", " fox", " code", " Go", " func", " return", " true",
         " false", " data", " model", " cloud", " server", " river", " moon", " star", " tree", " light",
         " dark", " happy", " sad", " fast", " slow", " big", " small", " cats", " house", " wood", " day",
         " night", ".", ",", "!", "\n"]
V = len(VOCAB)

MODELS = {
    "alpha": {"family": "alpha", "seed": "alpha", "quant": 0.0, "hidden": 0},
    "alpha-q": {"family": "alpha", "seed": "alpha", "quant": 0.6, "hidden": 0},
    "alpha-sys": {"family": "alpha", "seed": "alpha", "quant": 0.0, "hidden": 17},
    "alpha-mix": {"family": "alpha", "seed": "alpha", "quant": 0.0, "hidden": 0},
    "alpha-nolp": {"family": "alpha", "seed": "alpha", "quant": 0.0, "hidden": 0, "no_logprobs": True},
    "beta": {"family": "beta", "seed": "beta", "quant": 0.0, "hidden": 0},
}
OVERHEAD = {"alpha": 5, "beta": 8}


def _h(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def count_tokens(family: str, text: str) -> int:
    if family == "alpha":
        parts, size = re.findall(r"\S+|\s+", text), 4
    else:
        parts, size = re.findall(r"\w+|[^\w\s]|\s+", text), 3
    return sum(max(1, math.ceil(len(p.encode()) / size)) for p in parts)


def message_tokens(family: str, messages: list[dict]) -> int:
    """То, что «локальный chat template» насчитал бы без накладных расходов провайдера."""
    return sum(count_tokens(family, m["content"]) + 2 for m in messages)


def _logits(m: dict, prompt: str, pos: int, live: np.random.Generator) -> np.ndarray:
    base = np.random.default_rng(_h(m["seed"], prompt, pos)).normal(0, 2.5, V)
    if m["quant"]:
        base = base + np.random.default_rng(_h("quant", m["seed"], prompt, pos)).normal(0, m["quant"], V)
    return base + live.normal(0, 0.01, V)  # недетерминизм батчинга


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def fake_transport(seed: int = 0) -> httpx.MockTransport:
    """Транспорт httpx поверх той же логики без веб-фреймворка (тесты не тянут fastapi)."""
    live = np.random.default_rng(seed)

    def generate(m: dict, prompt: str, temp: float, max_t: int, top_k: int | None):
        toks, first_lp = [], None
        for pos in range(max_t):
            lg = _logits(m, prompt, pos, live)
            lp = _log_softmax(lg)
            if temp == 0:
                idx = int(np.argmax(lg))
            else:
                p = np.exp(_log_softmax(lg / temp))
                p[[VOCAB.index(t) for t in toks[-7:]]] = 0.0  # повтор подряд — признак порчи (integrity)
                p /= p.sum()
                idx = int(live.choice(V, p=p))
            if pos == 0 and top_k:
                order = np.argsort(-lp)[:top_k]
                first_lp = {"token": VOCAB[idx], "logprob": float(lp[idx]),
                            "top_logprobs": [{"token": VOCAB[j], "logprob": float(lp[j])} for j in order]}
            toks.append(VOCAB[idx])
        return toks, first_lp

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        requested_model = body.get("model")
        m = MODELS.get(requested_model)
        if m is None:
            return httpx.Response(404, json={"detail": "model not found"})
        if requested_model == "alpha-mix":
            # Тот же tokenizer и chat template, но 50% запросов уходит на «квантизацию».
            m = MODELS["alpha-q" if live.random() < 0.5 else "alpha"]
        msgs = body["messages"]
        fam = m["family"]
        prompt = "\n".join(f"{x['role']}:{x['content']}" for x in msgs)
        pt = OVERHEAD[fam] + m["hidden"] + message_tokens(fam, msgs)
        temp = float(body.get("temperature", 1.0))
        max_t = int(body.get("max_tokens", 16))
        top_k = int(body.get("top_logprobs", 0)) if body.get("logprobs") and not m.get("no_logprobs") else None
        prefix = f"I am the {fam} assistant." if "who are you" in prompt.lower() else ""

        if body.get("stream"):
            toks, _ = generate(m, prompt, temp, max_t, None)
            include_usage = (body.get("stream_options") or {}).get("include_usage")
            events = [f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': t}}]})}\n\n" for t in toks]
            if include_usage:
                events.append(f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': pt, 'completion_tokens': len(toks)}})}\n\n")
            events.append("data: [DONE]\n\n")
            return httpx.Response(200, text="".join(events), headers={"content-type": "text/event-stream"})

        if "355" in prompt:  # числовая проба: у каждой модели свои любимые числа, у «квантизации» — чуть другие
            weights = np.random.default_rng(_h("numbers", m["seed"])).gamma(0.6, size=355)
            if m["quant"]:
                weights = weights * np.exp(np.random.default_rng(_h("nq", m["seed"])).normal(0, m["quant"], 355))
            text = ", ".join(map(str, live.choice(355, 300, p=weights / weights.sum()) + 1))
            return httpx.Response(200, json={"model": body["model"], "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": 900, "total_tokens": pt + 900}})

        choices, ct = [], 0
        for i in range(int(body.get("n", 1))):
            toks, first_lp = generate(m, prompt, temp, max_t, top_k)
            ct += len(toks)
            ch = {"index": i, "message": {"role": "assistant", "content": prefix + "".join(toks)},
                  # 512 токенов запрашивает только проверка рассуждений: обычная модель завершает ответ сама
                  "finish_reason": "stop" if max_t >= 512 else "length"}
            if top_k:
                ch["logprobs"] = {"content": [first_lp]}
            choices.append(ch)
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": body["model"],
                                         "choices": choices,
                                         "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}})

    return httpx.MockTransport(handler)
