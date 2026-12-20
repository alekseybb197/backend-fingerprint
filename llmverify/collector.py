"""Сбор отпечатка: прогон набора проб против OpenAI-совместимого эндпоинта."""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

from llmverify.client import APIError, ChatClient, ChatResult, choice_text, sanitize_url
from llmverify.fingerprint import Fingerprint, EndpointInfo, new_fingerprint_id, utcnow
from llmverify.probes import Suite

log = logging.getLogger(__name__)
MAX_ERRORS_KEPT = 200


def parse_top_logprobs(data: dict[str, Any]) -> dict[str, float] | None:
    """Достаёт top-k logprobs первого сгенерированного токена (chat и legacy форматы)."""
    choices = data.get("choices") or []
    if not choices:
        return None
    lp = choices[0].get("logprobs")
    if not isinstance(lp, dict):
        return None
    content = lp.get("content")
    if isinstance(content, list) and content:
        first = content[0]
        out = {
            t["token"]: float(t["logprob"])
            for t in first.get("top_logprobs") or []
            if isinstance(t, dict) and "token" in t and t.get("logprob") is not None
        }
        if not out and "token" in first and first.get("logprob") is not None:
            out = {first["token"]: float(first["logprob"])}
        return out or None
    legacy = lp.get("top_logprobs")
    if isinstance(legacy, list) and legacy and isinstance(legacy[0], dict):
        return {k: float(v) for k, v in legacy[0].items()} or None
    return None


async def collect(
    client: ChatClient,
    suite: Suite,
    *,
    label: str,
    trusted: bool = False,
    concurrency: int = 4,
    rng: random.Random | None = None,
) -> Fingerprint:
    rng = rng or random.Random()
    sem = asyncio.Semaphore(max(1, concurrency))
    fp = Fingerprint(
        id=new_fingerprint_id(label),
        label=label,
        trusted=trusted,
        created_at=utcnow(),
        endpoint=EndpointInfo(base_url=sanitize_url(client.base_url), model=client.model),
        suite_name=suite.name,
        suite_sha256=suite.sha256(),
        probe_hashes=suite.probe_hashes(),
    )
    raw_tok: dict[str, int] = {}

    def err(msg: str) -> None:
        if len(fp.errors) < MAX_ERRORS_KEPT:
            fp.errors.append(msg)
        log.debug(msg)

    async def call(messages: list[dict[str, str]], **params: Any) -> ChatResult:
        async with sem:
            return await client.chat(messages, **params)

    # --- проверка поддержки logprobs -----------------------------------
    lp_first: tuple[str, dict[str, float]] | None = None
    fp.capabilities["logprobs"] = False
    if suite.logprobs and suite.logprobs.probes:
        p0 = suite.logprobs.probes[0]
        try:
            r = await call(
                suite.messages(p0.prompt), max_tokens=1, temperature=0,
                logprobs=True, top_logprobs=suite.logprobs.top_k,
            )
            parsed = parse_top_logprobs(r.data)
            if parsed:
                fp.capabilities["logprobs"] = True
                lp_first = (p0.id, parsed)
            else:
                err("lp: провайдер не вернул logprobs")
        except APIError as e:
            err(f"lp: запрос logprobs отклонён: {e}")

    # --- формируем задания ----------------------------------------------
    jobs: list[tuple[str, str, list[dict[str, str]], dict[str, Any]]] = []
    if suite.tokenizer:
        jobs.append(("base", "baseline", suite.messages(suite.tokenizer.baseline), {"max_tokens": 1, "temperature": 0}))
        for p in suite.tokenizer.probes:
            jobs.append(("tok", p.id, suite.messages(p.text), {"max_tokens": 1, "temperature": 0}))
    if suite.logprobs and fp.capabilities["logprobs"]:
        lpp = {"max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": suite.logprobs.top_k}
        for p in suite.logprobs.probes:
            reps = suite.logprobs.repeats - (1 if lp_first and lp_first[0] == p.id else 0)
            jobs.extend(("lp", p.id, suite.messages(p.prompt), lpp) for _ in range(reps))
    if suite.sampling:
        s = suite.sampling
        sp = {"max_tokens": s.max_tokens, "temperature": s.temperature, "top_p": s.top_p}
        for p in s.probes:
            if s.use_n_param:
                jobs.append(("smp", p.id, suite.messages(p.prompt), {**sp, "n": s.n}))
            else:
                jobs.extend(("smp", p.id, suite.messages(p.prompt), sp) for _ in range(s.n))
    if suite.behavior:
        bp = {"max_tokens": suite.behavior.max_tokens, "temperature": suite.behavior.temperature}
        for p in suite.behavior.probes:
            jobs.append(("beh", p.id, suite.messages(p.prompt), bp))

    if lp_first:
        fp.logprobs.setdefault(lp_first[0], []).append(lp_first[1])

    # Перемешиваем, чтобы порядок запросов не был фиксированной сигнатурой проверки.
    rng.shuffle(jobs)

    async def run(job: tuple[str, str, list[dict[str, str]], dict[str, Any]]) -> None:
        kind, pid, messages, params = job
        try:
            res = await call(messages, **params)
        except APIError as e:
            err(f"{kind}:{pid}: {e}")
            return
        if kind in ("base", "tok"):
            pt = res.usage.get("prompt_tokens")
            if not isinstance(pt, int):
                err(f"{kind}:{pid}: нет usage.prompt_tokens")
                return
            if kind == "base":
                fp.tokenizer_baseline = pt
            else:
                raw_tok[pid] = pt
        elif kind == "lp":
            parsed = parse_top_logprobs(res.data)
            if parsed:
                fp.logprobs.setdefault(pid, []).append(parsed)
            else:
                err(f"lp:{pid}: пустые logprobs")
        elif kind == "smp":
            fp.samples.setdefault(pid, []).extend(choice_text(c) for c in res.choices)
        elif kind == "beh":
            fp.behavior.setdefault(pid, []).append(res.text)

    await asyncio.gather(*(run(j) for j in jobs))

    if fp.tokenizer_baseline is not None:
        fp.tokenizer_deltas = {k: v - fp.tokenizer_baseline for k, v in sorted(raw_tok.items())}

    # --- латентность: последовательно, чтобы не мерить собственную конкуренцию запросов
    if suite.latency:
        fp.capabilities["stream_usage"] = False
        for _ in range(suite.latency.runs):
            try:
                sr = await client.chat_stream(
                    suite.messages(suite.latency.prompt),
                    max_tokens=suite.latency.max_tokens, temperature=0,
                )
            except APIError as e:
                err(f"lat: {e}")
                continue
            if sr.ttft_s is None:
                err("lat: пустой поток")
                continue
            gen_s = max(sr.total_s - sr.ttft_s, 1e-6)
            if sr.completion_tokens is not None:
                fp.capabilities["stream_usage"] = True
                tokens = sr.completion_tokens
            else:
                tokens = sr.chunks  # приближение: ~1 токен на чанк
            fp.latency.ttft_ms.append(round(sr.ttft_s * 1000, 2))
            fp.latency.total_ms.append(round(sr.total_s * 1000, 2))
            fp.latency.tps.append(round(max(tokens - 1, 0) / gen_s, 2))

    # Оставляем в probe_hashes только пробы, по которым реально есть данные,
    # плюс служебные ключи — чтобы сравнение не принимало «пустые» пробы за общие.
    have = (
        {f"tok:{k}" for k in fp.tokenizer_deltas}
        | ({"base:baseline"} if fp.tokenizer_baseline is not None else set())
        | {f"lp:{k}" for k in fp.logprobs}
        | {f"smp:{k}" for k in fp.samples}
        | {f"beh:{k}" for k in fp.behavior}
        | ({"lat:latency"} if fp.latency.tps else set())
    )
    fp.probe_hashes = {k: v for k, v in fp.probe_hashes.items() if k in have}
    return fp
