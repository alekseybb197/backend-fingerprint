"""Сбор отпечатка: прогон набора проб против OpenAI-совместимого эндпоинта."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import random
import secrets
import time
from collections import Counter
from statistics import median
from typing import Any

from backend_fingerprint import agent, integrity, numbers, summary, template
from backend_fingerprint.client import APIError, ChatClient, ChatResult, choice_text, reasoning_text, sanitize_url
from backend_fingerprint.fingerprint import BLANK_POLICY, Fingerprint, EndpointInfo, new_fingerprint_id, utcnow
from backend_fingerprint.probes import DIAGNOSTIC_SECTIONS, Suite, bound_hash
from backend_fingerprint.progress import Tracker
from backend_fingerprint.thinking import (
    REASONING_HEADROOM, ThinkingError, ThinkingMode, choice_thinks, disable_thinking, hidden_reasoning,
    limit_thinking, user_controls_thinking,
)

log = logging.getLogger(__name__)
MAX_ERRORS_KEPT = 200
NUMBERS_TIMEOUT_S = 600.0
NUMBERS_EXCERPT = 160
MAX_RESPONSE_DIAGNOSTICS = 50  # структура ответа компактна, но повторы одинаковых ошибок не нужны бесконечно
# Ответы, которыми endpoint сообщает «параметр не поддерживается», а не временный сбой.
UNSUPPORTED_STATUSES = {400, 404, 422, 501}
# Отказ принять сообщения структурной пробы. llama.cpp отвечает на ошибку шаблона кодом 500.
TEMPLATE_REJECTED = {400, 422, 500, 501}
# Формат harmony (gpt-oss): ответ начинается служебным заголовком <|channel|>analysis<|message|>,
# вероятность которого всегда 1. Сигнал о весах несёт только первый токен после него.
HARMONY_START = "<|channel|>"
HARMONY_BODY = "<|message|>"
HARMONY_LP_TOKENS = 8
# Если проба потеряла больше ответов, уцелели только случаи с коротким рассуждением — выборка смещена.
MAX_LOST_SHARE = 0.2
# Повторный снимок заменяет первый, только если собрал не меньше этой доли его семплов.
MIN_RECHECK_SHARE = 0.9
# Скорость под нагрузкой и соблюдение max_tokens видны только на ответах заметной длины.
MIN_TIMED_TOKENS = 16

LARGER_LIMIT = 16  # меньше некоторые API не принимают
WATCH_ANSWERS = 12  # столько ответов достаточно, чтобы заметить, что отключённые рассуждения вернулись
SHORT_TASKS = 4  # коротких проб в проверке рассуждений перед сбором


def bind_request_context(probe_hashes: dict[str, str], extra_body: dict[str, Any],
                         mode: str = "as-is") -> tuple[dict[str, str], str]:
    """Связывает пробы с дополнительными параметрами запроса, не сохраняя их значения.

    Пустой extra_body оставляет старые хеши неизменными для совместимости со
    снимками schema_version=1. Непустой контекст обязан совпасть, иначе пробы
    не участвуют в сравнении.

    Режимы off и minimal входят в контекст как режим, а не как параметр запроса: эталон с vLLM
    и кандидат у провайдера с другим способом отключения остаются сопоставимыми.
    """
    if mode == "off":
        extra_body = {"extra_body": extra_body, "thinking": "off"}
    elif mode == "minimal":
        extra_body = {"extra_body": extra_body, "thinking": "minimal", "headroom": REASONING_HEADROOM}
    canonical = json.dumps(extra_body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    context_hash = hashlib.sha256(canonical.encode()).hexdigest()
    if not extra_body:
        return dict(probe_hashes), context_hash
    return {key: bound_hash(value, context_hash) for key, value in probe_hashes.items()}, context_hash


def _request_info(params: dict[str, Any]) -> dict[str, Any]:
    """Параметры запроса без messages, tools и других потенциально объёмных объектов."""
    out = {k: v for k, v in params.items() if v is None or isinstance(v, (str, int, float, bool))}
    if isinstance(params.get("tools"), list):
        out["tools_count"] = len(params["tools"])
    return out


def _logprob_tokens(data: dict[str, Any]) -> list[Any]:
    choices = data.get("choices") or [{}]
    lp = choices[0].get("logprobs")
    content = lp.get("content") if isinstance(lp, dict) else None
    return [str(t.get("token")) if isinstance(t, dict) else None for t in content] if isinstance(content, list) else []


def is_harmony(data: dict[str, Any]) -> bool:
    return _logprob_tokens(data)[:1] == [HARMONY_START]


def _logsumexp(values: list[float]) -> float:
    top = max(values)
    if not math.isfinite(top):
        return top
    return top + math.log(sum(math.exp(v - top) for v in values))


def parse_top_logprobs(data: dict[str, Any]) -> dict[str, float] | None:
    """Достаёт top-k logprobs первого содержательного токена (chat и legacy форматы).

    Обычно это первый сгенерированный токен, в harmony — первый после служебного заголовка.
    """
    choices = data.get("choices") or []
    if not choices:
        return None
    lp = choices[0].get("logprobs")
    if not isinstance(lp, dict):
        return None
    content = lp.get("content")
    if isinstance(content, list) and content:
        position = 0
        if is_harmony(data):
            tokens = _logprob_tokens(data)
            position = tokens.index(HARMONY_BODY) + 1 if HARMONY_BODY in tokens else len(tokens)
        if position >= len(content):
            return None
        first = content[position]
        # Токены с неполным символом UTF-8 (части эмодзи) приходят с одинаковым текстом '' или '\\ufffd'.
        # Их вероятности складываются, иначе в словаре остался бы последний, самый слабый.
        same: dict[str, list[float]] = {}
        for t in first.get("top_logprobs") or []:
            if isinstance(t, dict) and "token" in t and t.get("logprob") is not None:
                same.setdefault(t["token"], []).append(float(t["logprob"]))
        out = {token: lps[0] if len(lps) == 1 else _logsumexp(lps) for token, lps in same.items()}
        if not out and "token" in first and first.get("logprob") is not None:
            out = {first["token"]: float(first["logprob"])}
        return out or None
    legacy = lp.get("top_logprobs")
    if isinstance(legacy, list) and legacy and isinstance(legacy[0], dict):
        return {k: float(v) for k, v in legacy[0].items()} or None
    return None


def _numbers_task(suite: Suite) -> dict[str, Any] | None:
    """Первая числовая проба как проверка, что рассуждения отключены и на длинном задании."""
    sec = suite.numbers
    return {"messages": suite.messages(sec.probes[0].prompt), "max_tokens": sec.max_tokens, "top_p": sec.top_p,
            "temperature": sec.temperature, "min_timeout_s": NUMBERS_TIMEOUT_S} if sec and sec.probes else None


def _short_tasks(suite: Suite) -> list[dict[str, Any]]:
    """Несколько семплов набора: на них видно, не рассуждает ли модель там, где на это нет токенов."""
    sec = suite.sampling
    return [{"messages": suite.messages(p.prompt), "max_tokens": sec.max_tokens, "temperature": sec.temperature, "top_p": sec.top_p}
            for p in sec.probes[:SHORT_TASKS]] if sec else []


def _reasoning_note(choice: dict[str, Any], count: int) -> dict[str, Any]:
    """Что было в поле рассуждения. Числа в нём означают, что сервер положил туда сам ответ."""
    text = reasoning_text(choice.get("message") or {})
    return {"finish_reason": choice.get("finish_reason"), "reasoning": " ".join(text.split())[:NUMBERS_EXCERPT],
            "reasoning_chars": len(text), "answer_in_reasoning": numbers.parse(text, count)[0] is not None}


async def collect(
    client: ChatClient,
    suite: Suite,
    *,
    label: str,
    trusted: bool = False,
    concurrency: int = 4,
    rng: random.Random | None = None,
    thinking: ThinkingMode = "as-is",
    recheck: bool = True,
    run_id: str | None = None,
    track: Tracker | None = None,
) -> Fingerprint:
    """Снимает отпечаток. Если ответы испорчены, а запросы шли параллельно, снимок повторяется
    с concurrency=1 (recheck=False отключает повтор); оба результата остаются в collection.integrity."""
    rng = rng or random.Random(secrets.randbits(64))
    original_client, original_thinking = client, thinking
    started = time.monotonic()
    # Копия: подобранный параметр не должен остаться в клиенте и сойти за пользовательский
    # при следующем сборе (stability снимает несколько отпечатков одним клиентом).
    client = copy.copy(client)
    track = track or Tracker(label)
    track.begin(client)
    user_extra = client.extra_body
    if user_controls_thinking(user_extra):
        thinking = "as-is"  # режим задан явно и уже входит в контекст через extra_body
    thinking_via, thinking_tokens, numbers_thought = None, None, None
    if thinking in ("auto", "off"):
        try:
            thinking_via, numbers_thought = await disable_thinking(client, _numbers_task(suite), _short_tasks(suite))
            thinking = "off"
        except ThinkingError as e:
            if thinking == "off":
                raise
            log.info("%s", e)
            thinking = "minimal"
    if thinking == "minimal":
        thinking_via, thinking_tokens = await limit_thinking(client)
    headroom = REASONING_HEADROOM if thinking == "minimal" else 0
    sem = asyncio.Semaphore(max(1, concurrency))
    sem_jobs = asyncio.Semaphore(max(1, concurrency))  # пробы начинаются по очереди, чтобы сбор можно было остановить
    probe_hashes, context_hash = bind_request_context(
        suite.probe_hashes(), user_extra, mode=thinking)
    fp = Fingerprint(
        id=run_id or new_fingerprint_id(label),
        label=label,
        trusted=trusted,
        created_at=utcnow(),
        endpoint=EndpointInfo(base_url=sanitize_url(client.base_url), model=client.model),
        suite_name=suite.name,
        suite_sha256=suite.sha256(),
        probe_hashes=probe_hashes,
        context_sha256=context_hash,
        collection={"concurrency": max(1, concurrency), "thinking": thinking,
                    **({"thinking_via": thinking_via} if thinking_via else {}),
                    **({"thinking_tokens": thinking_tokens} if thinking_tokens else {}),
                    **({"reasoning_headroom": headroom} if headroom else {})},
    )
    if thinking_tokens and None not in thinking_tokens.values() \
            and thinking_tokens["minimal"] >= thinking_tokens["default"]:
        fp.notices.append("сокращение рассуждений не уменьшило расход токенов на пробном запросе: "
                          "провайдер мог проигнорировать параметр")
    raw_tok: dict[str, int] = {}
    raw_tpl: dict[str, int | str] = {}
    usage_zero: list[str] = []
    numbers_lost: dict[str, dict[str, Any]] = {}
    number_retries: Counter[str] = Counter()  # причина → сколько раз ответ пришлось запросить снова
    full_length: Counter[str] = Counter()     # негодные ответы полной длины: они дорогие
    spare = numbers.SPARE_ATTEMPTS
    # Пустой ответ бывает двух видов. finish_reason=stop без рассуждения — модель сама
    # завершила ответ, это наблюдение. Всё остальное (length, рассуждение без ответа,
    # неизвестная причина) — потеря данных, и в выборку она не попадает.
    fp.collection["blank_policy"] = BLANK_POLICY
    lp_empty: Counter[str] = Counter()
    reasoning_seen = 0
    totals: Counter[str] = Counter()
    blanks: dict[str, Counter[str]] = {}

    def keep_texts(kind: str, pid: str, choices: list[dict[str, Any]]) -> list[str]:
        nonlocal reasoning_seen
        key, kept = f"{kind}:{pid}", []
        for ch in choices:
            totals[key] += 1
            text = choice_text(ch)
            thought = choice_thinks(ch)
            reasoning_seen += thought
            # Ответ harmony оборван внутри заголовка: в content попали одни служебные токены.
            torn = ch.get("finish_reason") == "length" and text.lstrip().startswith(("<|start|>", HARMONY_START))
            if not torn and (text.strip() or (ch.get("finish_reason") == "stop" and not thought)):
                kept.append(text)
                continue
            reason = f"finish_reason={ch.get('finish_reason')}"
            if thought:
                reason += ", есть рассуждение"
            blanks.setdefault(key, Counter())[reason] += 1
        return kept

    def err(msg: str, *, error: APIError | None = None, probe: str | None = None,
            params: dict[str, Any] | None = None) -> None:
        track.errors += 1
        if len(fp.errors) < MAX_ERRORS_KEPT:
            fp.errors.append(msg)
        log.debug(msg)
        if error is None or error.response_info is None:
            return
        records = fp.collection.setdefault("response_diagnostics", [])
        if len(records) < MAX_RESPONSE_DIAGNOSTICS:
            records.append({"probe": probe or "unknown", "error": error.message,
                            "request": _request_info(params or {}), "response": error.response_info})

    def observe_metadata(result: ChatResult) -> None:
        model = result.data.get("model")
        system_fp = result.data.get("system_fingerprint")
        if isinstance(model, str) and model:
            fp.observed_models[model] = fp.observed_models.get(model, 0) + 1
        if isinstance(system_fp, str) and system_fp:
            key = system_fp
            fp.observed_system_fingerprints[key] = fp.observed_system_fingerprints.get(key, 0) + 1

    traffic: Counter[str] = Counter()
    over_limit: Counter[str] = Counter()
    rates: list[float] = []

    def count_traffic(result: ChatResult, params: dict[str, Any]) -> None:
        done, prompt = (result.usage.get(k) for k in ("completion_tokens", "prompt_tokens"))
        traffic["requests"] += 1
        traffic["prompt_tokens"] += prompt if isinstance(prompt, int) else 0
        if not isinstance(done, int):
            return
        traffic["completion_tokens"] += done
        if done >= MIN_TIMED_TOKENS and result.latency_s > 0:
            rates.append(done / result.latency_s)
        limit = params.get("max_tokens") or 0
        if limit >= MIN_TIMED_TOKENS and params.get("n", 1) == 1:
            over_limit["checked"] += 1
            over_limit["exceeded"] += done > limit

    smallest = 1  # max_tokens проб, которым нужен только счётчик токенов запроса

    async def count_prompt(messages: list[dict[str, str]], params: dict[str, Any]) -> ChatResult:
        """Число токенов запроса. Часть провайдеров при max_tokens=1 отвечает без choices: тогда лимит поднимается."""
        nonlocal smallest
        try:
            return await call(messages, **params | {"max_tokens": smallest})
        except APIError as e:
            used = ((e.response_info or {}).get("usage") or {}).get("prompt_tokens")
            if e.status == 200 and isinstance(used, int) and used > 0:
                return ChatResult({"choices": [], "usage": {"prompt_tokens": used}}, 0.0)
            if smallest >= LARGER_LIMIT or e.status != 200:
                raise
            result = await call(messages, **params | {"max_tokens": LARGER_LIMIT})
            smallest = LARGER_LIMIT  # помогло: следующие пробы сразу с ним
            return result

    async def call(messages: list[dict[str, str]], **params: Any) -> ChatResult:
        async with sem:
            result = await client.chat(messages, **params)
        observe_metadata(result)
        count_traffic(result, params)
        return result

    # --- проверка поддержки logprobs -----------------------------------
    lp_first: tuple[str, dict[str, float]] | None = None
    lp_max_tokens = 1
    fp.capabilities["logprobs"] = False
    if suite.logprobs and suite.logprobs.probes:
        p0 = suite.logprobs.probes[0]
        lp_params = {"max_tokens": 1, "temperature": 0,
                     "logprobs": True, "top_logprobs": suite.logprobs.top_k}
        try:
            r = await call(suite.messages(p0.prompt), **lp_params)
            parsed = parse_top_logprobs(r.data)
            if is_harmony(r.data):
                fp.capabilities["logprobs"] = True
                lp_max_tokens = HARMONY_LP_TOKENS
                fp.collection["logprob_position"] = "harmony-body"
                # Другая позиция — другая проба: со снимками, где записан заголовок, не сравнивать.
                fp.probe_hashes = {k: hashlib.sha256(f"{v}|harmony-body".encode()).hexdigest()[:16]
                                   if k.startswith("lp:") else v for k, v in fp.probe_hashes.items()}
            elif parsed:
                fp.capabilities["logprobs"] = True
                lp_first = (p0.id, parsed)
            else:
                # Отсутствие возможности — свойство endpoint, а не сбой сбора: план это учтёт.
                fp.notices.append("lp: провайдер не вернул logprobs")
        except APIError as e:
            if e.status in UNSUPPORTED_STATUSES:
                fp.notices.append(f"lp: параметр logprobs не поддерживается: {e}")
            else:
                # Сетевой сбой или 5xx после ретраев: возможность не определена, это ошибка сбора.
                err(f"lp: не удалось проверить поддержку logprobs: {e}",
                    error=e, probe=f"lp:{p0.id}", params=lp_params)

    async def with_reasoning(why: str) -> Fingerprint | None:
        """Снимок заново, с рассуждениями. None — так не получилось, остаётся текущий."""
        log.warning("%s: снимаю с рассуждениями (minimal)", why)
        try:
            again = await collect(original_client, suite, label=label, trusted=trusted, concurrency=concurrency, rng=rng,
                                  thinking="minimal", recheck=recheck, run_id=run_id, track=track)
        except (APIError, ThinkingError) as e:
            fp.notices.append(f"{why}, но снять с рассуждениями не удалось: {e}")
            track.begin(client)
            return None
        again.notices.insert(0, f"{why}: снимок сделан с рассуждениями")
        again.collection["thinking_switched"] = why
        again.collection["traffic"]["discarded_requests"] = \
            again.collection["traffic"].get("discarded_requests", 0) + traffic["requests"]
        again.summary = summary.build(again)
        return again

    # Числа так не снять, а вероятностей токенов, ради которых стоило бы остаться без рассуждений, провайдер не даёт.
    # Сетевой сбой при проверке logprobs отсутствием возможности не считается: он записан в errors.
    if original_thinking == "auto" and thinking == "off" and numbers_thought and suite.logprobs \
            and not fp.capabilities["logprobs"] and not fp.errors:
        if again := await with_reasoning("рассуждения отключаются не на всех заданиях, logprobs провайдер не отдаёт"):
            return again

    # План фиксируется после определения capabilities, но до выполнения заданий.
    # Благодаря этому отсутствие logprobs не выглядит как потеря половины снимка,
    # а реальные сетевые ошибки больше не исчезают вместе с пустыми пробами.
    fp.planned_probes = {
        "tok": len(suite.tokenizer.probes) if suite.tokenizer else 0,
        **({"tpl": len(suite.template.probes)} if suite.template else {}),
        "lp": len(suite.logprobs.probes) if suite.logprobs and fp.capabilities["logprobs"] else 0,
        "smp": len(suite.sampling.probes) if suite.sampling else 0,
        **({"num": len(suite.numbers.probes)} if suite.numbers else {}),
        "beh": len(suite.behavior.probes) if suite.behavior else 0,
    }

    # --- формируем задания ----------------------------------------------
    jobs: list[tuple[str, str, list[dict[str, str]], dict[str, Any]]] = []
    if suite.tokenizer:
        jobs.append(("base", "baseline", suite.messages(suite.tokenizer.baseline), {"max_tokens": 1, "temperature": 0}))
        for p in suite.tokenizer.probes:
            jobs.append(("tok", p.id, suite.messages(p.text), {"max_tokens": 1, "temperature": 0}))
    if suite.template:
        for p in suite.template.probes:
            jobs.append(("tpl", p.id, p.messages, {"max_tokens": 1, "temperature": 0,
                                                   **({"tools": p.tools} if p.tools else {})}))
    if suite.logprobs and fp.capabilities["logprobs"]:
        lpp = {"max_tokens": lp_max_tokens, "temperature": 0, "logprobs": True, "top_logprobs": suite.logprobs.top_k}
        for p in suite.logprobs.probes:
            reps = suite.logprobs.repeats - (1 if lp_first and lp_first[0] == p.id else 0)
            jobs.extend(("lp", p.id, suite.messages(p.prompt), lpp) for _ in range(reps))
    if suite.sampling:
        s = suite.sampling
        sp = {"max_tokens": s.max_tokens + headroom, "temperature": s.temperature, "top_p": s.top_p}
        for p in s.probes:
            if s.use_n_param:
                jobs.append(("smp", p.id, suite.messages(p.prompt), {**sp, "n": s.n}))
            else:
                jobs.extend(("smp", p.id, suite.messages(p.prompt), sp) for _ in range(s.n))
    number_counts: dict[str, int] = {}
    if suite.numbers and numbers_thought:
        # Каждый такой ответ стоит всего max_tokens и ничего не даёт, поэтому проба не снимается.
        fp.collection["numbers_skipped"] = _reasoning_note(numbers_thought, suite.numbers.probes[0].count)
        fp.notices.append("num: проба не снята: на длинном задании модель рассуждает, отключить это не удалось")
    elif suite.numbers:
        np_ = {"max_tokens": suite.numbers.max_tokens + headroom, "temperature": suite.numbers.temperature,
               "top_p": suite.numbers.top_p}
        for p in suite.numbers.probes:
            number_counts[p.id] = p.count
            jobs.append(("num", p.id, suite.messages(p.prompt), np_))
    if suite.logprobs:
        fp.collection["logprob_repeats"] = suite.logprobs.repeats
    if suite.behavior:
        fp.collection["behavior_repeats"] = suite.behavior.repeats
        bp = {"max_tokens": suite.behavior.max_tokens + headroom, "temperature": suite.behavior.temperature}
        for p in suite.behavior.probes:
            jobs.extend(("beh", p.id, suite.messages(p.prompt), bp) for _ in range(suite.behavior.repeats))

    for name, kind in DIAGNOSTIC_SECTIONS.items():
        section = getattr(suite, name)
        if section:
            for p in section.probes:
                params = {"max_tokens": section.max_tokens, "temperature": section.temperature, **p.params}
                jobs.extend((kind, p.id, suite.messages(p.prompt), params) for _ in range(section.repeats))

    if lp_first:
        fp.logprobs.setdefault(lp_first[0], []).append(lp_first[1])

    # Перемешиваем, чтобы порядок запросов не был фиксированной сигнатурой проверки.
    rng.shuffle(jobs)

    diagnostic_probes = {(kind, p.id): p for name, kind in DIAGNOSTIC_SECTIONS.items()
                         if (section := getattr(suite, name)) for p in section.probes}

    async def run(job: tuple[str, str, list[dict[str, str]], dict[str, Any]], attempt: int = 1) -> None:
        nonlocal reasoning_seen, spare
        kind, pid, messages, params = job
        try:
            # 250 чисел — это больше тысячи токенов, а весь ответ приходит одним куском.
            res = await count_prompt(messages, params) if kind in ("base", "tok", "tpl") else \
                await call(messages, **params, **({"min_timeout_s": NUMBERS_TIMEOUT_S} if kind == "num" else {}))
        except APIError as e:
            if kind == "cap" and e.status in UNSUPPORTED_STATUSES:
                fp.diagnostics.setdefault(kind, {}).setdefault(pid, []).append("не поддерживается")
            elif kind == "tpl" and e.status in TEMPLATE_REJECTED:
                raw_tpl[pid] = template.ERROR
            else:
                err(f"{kind}:{pid}: {e}", error=e, probe=f"{kind}:{pid}", params=params)
            return
        if kind in ("base", "tok", "tpl"):
            pt = res.usage.get("prompt_tokens")
            if not isinstance(pt, int):
                err(f"{kind}:{pid}: нет usage.prompt_tokens")
                return
            if pt <= 0:
                # Провайдер ответил, но запрос не посчитал: например, ответил фильтр, а не модель.
                usage_zero.append(pid)
                return
            if kind == "base":
                fp.tokenizer_baseline = pt
            elif kind == "tpl":
                raw_tpl[pid] = pt
            else:
                raw_tok[pid] = pt
        elif kind == "lp":
            parsed = parse_top_logprobs(res.data)
            if parsed:
                fp.logprobs.setdefault(pid, []).append(parsed)
            else:
                lp_empty[pid] += 1
        elif kind == "smp":
            if not res.choices:
                err(f"smp:{pid}: пустой список choices")
                return
            if texts := keep_texts(kind, pid, res.choices):
                fp.samples.setdefault(pid, []).extend(texts)
        elif kind == "num":
            # Ответ хранится числами: обрыв по max_tokens не страшен, если их набралось достаточно.
            choice = res.choices[0] if res.choices else {}
            text = choice_text(choice)
            values, reason = numbers.parse(text, number_counts[pid])
            totals[f"num:{pid}"] += 1
            thought = hidden_reasoning(choice)
            reasoning_seen += thought
            if thought and not text.strip():
                values, reason = None, "рассуждение вместо ответа"
            elif thought and thinking == "off":  # с рассуждением модель называет другие числа
                values, reason = None, "ответ с рассуждением"
            if values is not None:
                fp.numbers[pid] = values
                numbers_lost.pop(pid, None)
            else:
                numbers_lost[pid] = {"reason": reason, "attempts": attempt, "finish_reason": choice.get("finish_reason"),
                                     "text": " ".join(text.split())[:NUMBERS_EXCERPT]}
                if thought:
                    numbers_lost[pid] |= _reasoning_note(choice, number_counts[pid])
                cut = not thought and reason.startswith(numbers.TOO_FEW) and choice.get("finish_reason") == "stop"
                full_length[pid] += not cut
                if thought:
                    again = attempt < numbers.THOUGHT_ATTEMPTS
                elif cut:  # модель сама закончила раньше времени, у каждого ответа это происходит независимо
                    again = attempt < numbers.ATTEMPTS or (attempt < numbers.SHORT_ATTEMPTS and spare > 0)
                    spare -= again and attempt >= numbers.ATTEMPTS
                else:
                    again = full_length[pid] < numbers.ATTEMPTS
                if again:
                    number_retries[reason.split(":")[0]] += 1
                    await run(job, attempt + 1)
        elif kind == "beh":
            if not res.choices:
                err(f"beh:{pid}: пустой список choices")
                return
            if texts := keep_texts(kind, pid, res.choices[:1]):
                fp.behavior.setdefault(pid, []).extend(texts)
        elif (probe := diagnostic_probes.get((kind, pid))) is not None:
            if not res.choices:
                err(f"{kind}:{pid}: пустой список choices")
                return
            text = " ".join(res.text.casefold().split())
            if probe.expected and text in {" ".join(x.casefold().split()) for x in probe.expected}:
                text = "✓"
            if kind == "cap" and probe.params.get("tools"):
                msg = res.choices[0].get("message") or {}
                text = ("tool_calls" if msg.get("tool_calls") else
                        "function_call" if msg.get("function_call") else "нет вызова")
            if kind == "cap" and probe.params.get("response_format"):
                try:
                    text = "JSON-объект" if isinstance(json.loads(res.text), dict) else "не объект"
                except ValueError:
                    text = "не JSON"
            fp.diagnostics.setdefault(kind, {}).setdefault(pid, []).append(text)

    watching = original_thinking == "auto" and thinking == "off"
    postponed: list[tuple[str, str, list[dict[str, str]], dict[str, Any]]] = []

    def reasoning_is_back() -> bool:
        seen = sum(totals.values())
        return watching and seen >= WATCH_ANSWERS and reasoning_seen * 2 > seen

    async def tracked(job: tuple[str, str, list[dict[str, str]], dict[str, Any]]) -> None:
        async with sem_jobs:
            if reasoning_is_back():
                postponed.append(job)
                return
            await finished(job)

    async def finished(job: tuple[str, str, list[dict[str, str]], dict[str, Any]]) -> None:
        try:
            await run(job)
        finally:
            track.step()

    later = (agent.planned_runs(suite.agent.repeats) if suite.agent else 0) + (suite.latency.runs if suite.latency else 0)
    track.plan(len(jobs) + later)
    track.stage = "пробы"
    await asyncio.gather(*(tracked(j) for j in jobs))
    if reasoning_is_back():
        # Проверка перед сбором прошла, но на пробах модель рассуждает: max_tokens рассчитан на прямой ответ, и почти всё потеряно.
        share = f"{reasoning_seen} из {sum(totals.values())}"
        if again := await with_reasoning(f"рассуждения отключены, но модель рассуждала в {share} ответов"):
            return again
        watching = False
        track.plan(len(postponed) + later)
        track.stage = "пробы"
        await asyncio.gather(*(finished(j) for j in postponed))
    if rates:
        fp.collection["load"] = {"concurrency": max(1, concurrency), "tps": round(median(rates), 1),
                                 "answers": len(rates)}

    if fp.samples:
        damage = {"concurrency": max(1, concurrency), **integrity.inspect(fp.samples)}
        fp.collection["integrity"] = damage
        if damage["damaged"]:
            log.warning("%s", integrity.describe(damage))
            if recheck and concurrency > 1:
                log.warning("снимаю отпечаток заново с concurrency=1")
                again = None
                track.repeat = True
                try:
                    again = await collect(original_client, suite, label=label, trusted=trusted, concurrency=1,
                                          rng=rng, thinking=original_thinking, run_id=run_id,
                                          track=track)
                except (APIError, ThinkingError) as e:
                    fp.notices.append(f"повторить снимок с concurrency=1 не удалось: {e}")
                if again is not None:
                    if sum(map(len, again.samples.values())) >= MIN_RECHECK_SHARE * damage["total"]:
                        again.collection["integrity"]["parallel"] = damage
                        again.notices[:0] = [integrity.describe_recheck(damage, again.collection["integrity"])]
                        again.collection["traffic"]["discarded_requests"] = traffic["requests"]
                        again.summary = summary.build(again)
                        return again
                    fp.notices.append("повторный снимок с concurrency=1 неполон, оставлен первый")
                track.repeat = False
                track.plan(later)
            fp.notices.insert(0, integrity.describe(damage))
        elif damage["localized"]:
            fp.notices.append(integrity.describe_localized(damage))

    # llama.cpp не отдаёт logprobs, если первый токен — неполный символ UTF-8 (эмодзи).
    # При temperature=0 это повторяется всегда: свойство endpoint, а не сбой сбора.
    # max_tokens поднимать нельзя: первой в списке окажется уже другая позиция.
    # Массовую потерю по-прежнему ловит порог покрытия.
    for pid, n in sorted(lp_empty.items()):
        if pid in fp.logprobs:
            err(f"lp:{pid}: пустые logprobs в части повторов ({n})")
        else:
            fp.notices.append(f"lp:{pid}: endpoint не вернул logprobs ни в одном повторе ({n}), проба исключена")
    if totals:
        fp.collection["reasoning_share"] = round(reasoning_seen / sum(totals.values()), 4)

    if thinking == "off" and reasoning_seen >= summary.RARE_REASONING * sum(totals.values()) and reasoning_seen:
        err(f"рассуждения отключены, но встретились в {reasoning_seen} из {sum(totals.values())} ответов")

    for key, reasons in sorted(blanks.items()):
        lost = sum(reasons.values())
        why = "; ".join(f"{r} ×{n}" for r, n in reasons.most_common())
        msg = f"{key}: пустых ответов {lost}/{totals[key]} ({why})"
        if lost == totals[key]:
            err(msg)
        elif key.startswith("smp:") and lost / totals[key] > MAX_LOST_SHARE:
            fp.samples.pop(key.removeprefix("smp:"), None)
            err(msg + " — уцелевшая выборка смещена, проба исключена")
        else:
            fp.notices.append(msg)
    if thinking == "as-is" and totals and reasoning_seen / sum(totals.values()) >= 0.5:
        fp.notices.append("модель рассуждает, и рассуждение расходует max_tokens проб: ответы короче, чем задумано. "
                          "Уберите параметр рассуждений из --extra-body и используйте --thinking auto")

    if fp.tokenizer_baseline is not None:
        fp.tokenizer_deltas = {k: v - fp.tokenizer_baseline for k, v in sorted(raw_tok.items())}
        fp.template = {k: v if v == template.ERROR else v - fp.tokenizer_baseline
                       for k, v in sorted(raw_tpl.items())}
    fp.numbers = dict(sorted(fp.numbers.items()))
    if number_retries:
        fp.collection["numbers_retries"] = dict(number_retries.most_common())
    if numbers_lost:
        # Начало ответа сохраняется: иначе не понять, почему модель не справилась с просьбой.
        fp.collection["numbers_rejected"] = dict(sorted(numbers_lost.items()))
        why = Counter(x["reason"].split(":")[0] for x in numbers_lost.values())
        got = len(number_counts) - len(numbers_lost)
        enough = f", для сравнения хватает {numbers.MIN_PROMPTS}" if got >= numbers.MIN_PROMPTS else ""
        fp.notices.append(f"num: получено {got} из {len(number_counts)} рядов{enough}; не получены: {', '.join(sorted(numbers_lost))} "
                          f"({', '.join(f'{r} ×{n}' for r, n in why.most_common())})")
    if usage_zero:
        fp.collection["usage_zero"] = sorted(usage_zero)
        fp.notices.append(f"провайдер сообщил prompt_tokens=0, пробы отброшены: {', '.join(sorted(usage_zero))}")
    if mismatch := template.name_mismatch(fp):
        fp.notices.insert(0, mismatch)

    if suite.agent:
        track.stage = "инструменты"
        fp.agent = await agent.evaluate(call, repeats=suite.agent.repeats, max_steps=suite.agent.max_steps,
                                        max_tokens=suite.agent.max_tokens + headroom, on_error=err, on_done=track.step)

    # --- латентность: последовательно, чтобы не мерить собственную конкуренцию запросов
    if suite.latency:
        fp.capabilities["stream_usage"] = False
        track.stage = "скорость"
        for _ in range(suite.latency.runs):
            try:
                sr = await client.chat_stream(
                    suite.messages(suite.latency.prompt),
                    max_tokens=suite.latency.max_tokens, temperature=0,
                )
            except APIError as e:
                err(f"lat: {e}")
                continue
            finally:
                track.step()
            if sr.ttft_s is None:
                err("lat: пустой поток")
                continue
            gen_s = max(sr.total_s - sr.ttft_s, 1e-6)
            if sr.completion_tokens is not None:
                fp.capabilities["stream_usage"] = True
                fp.latency.tps_source = "usage"
                fp.latency.tps.append(round(max(sr.completion_tokens - 1, 0) / gen_s, 2))
            fp.latency.ttft_ms.append(round(sr.ttft_s * 1000, 2))
            fp.latency.total_ms.append(round(sr.total_s * 1000, 2))

    if client.gate.hits:
        fp.collection["rate_limited"] = client.gate.hits
        fp.notices.append(f"endpoint ограничивал частоту запросов: 429 получен {client.gate.hits} раз, "
                          "запросы повторены; уменьшите --rpm или --concurrency")

    # Оставляем в probe_hashes только пробы, по которым реально есть данные,
    # плюс служебные ключи — чтобы сравнение не принимало «пустые» пробы за общие.
    have = (
        {f"tok:{k}" for k in fp.tokenizer_deltas}
        | ({"base:baseline"} if fp.tokenizer_baseline is not None else set())
        | {f"tpl:{k}" for k in fp.template}
        | {f"num:{k}" for k in fp.numbers}
        | {f"lp:{k}" for k in fp.logprobs}
        | {f"smp:{k}" for k in fp.samples}
        | {f"beh:{k}" for k in fp.behavior}
        | {f"{kind}:{pid}" for kind, probes in fp.diagnostics.items() for pid in probes}
        | ({"lat:latency"} if fp.latency.ttft_ms else set())
    )
    fp.probe_hashes = {k: v for k, v in fp.probe_hashes.items() if k in have}
    if over_limit["checked"]:
        fp.collection["max_tokens_exceeded"] = {"checked": over_limit["checked"], "exceeded": over_limit["exceeded"]}
    # Без замеров латентности и подбора режима рассуждений: это единицы запросов.
    fp.collection["traffic"] = {"requests": traffic["requests"], "prompt_tokens": traffic["prompt_tokens"],
                                "completion_tokens": traffic["completion_tokens"],
                                "seconds": round(time.monotonic() - started, 1)}
    fp.summary = summary.build(fp)
    return fp
