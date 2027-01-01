"""Сводка снимка: что видно о провайдере, скорости, режиме рассуждений и пригодности модели (ADR-0011).

Собирается только из данных самого снимка, поэтому строится и для старых файлов. Выводы — это
наблюдения и подозрения: ни один из них не доказывает ни подмену, ни умысел провайдера.
"""
from __future__ import annotations

from statistics import median
from typing import Any

from backend_fingerprint import agent, integrity, stats, template
from backend_fingerprint.family import describe_family, family_name
from backend_fingerprint.fingerprint import Fingerprint, model_key

VERDICTS = {"alert": "подозрительно", "warn": "есть замечания", "info": "без замечаний"}
HIDDEN_BASELINE = 150  # токенов в запросе из одного слова; у известных шаблонов не больше 94
RARE_REASONING = 0.01  # единичное рассуждение на сотни ответов — случайность
ICONS = {"alert": "❗", "warn": "⚠️", "info": "·"}
# Поток похож на накопленный, если первый токен занял больше 70% времени, а остальные пришли необычно быстро.
# Долгое ожидание при обычной скорости — это очередь, а не накопление.
BUFFERED_SHARE, BUFFERED_TPS = 0.3, 100
SLOW_TTFT_MS = 10_000
MIN_STREAM_TOKENS = 50
MIN_NUMBERS = 8  # как Thresholds.numbers_min_prompts
# Единичные превышения max_tokens возможны из-за разного подсчёта служебных токенов.
IGNORED_LIMIT_SHARE = 0.05
# Шаблоны, у которых рассуждения включены, если параметр не передан.
THINKING_BY_DEFAULT = {"Qwen4", "Qwen3.5–3.8", "Qwen3"}


def _speed(fp: Fingerprint) -> dict[str, Any]:
    lat = fp.latency
    out: dict[str, Any] = {}
    if lat.ttft_ms:
        out["ttft_ms"] = round(median(lat.ttft_ms))
    if lat.tps and lat.tps_source == "usage" and len(lat.tps) == len(lat.total_ms) == len(lat.ttft_ms):
        runs = [(t * (total - first) / 1000 + 1, first, total)
                for t, first, total in zip(lat.tps, lat.ttft_ms, lat.total_ms)]
        out["effective_tps"] = round(median(tokens / (total / 1000) for tokens, _, total in runs if total), 1)
        out["stream_tps"] = round(median(lat.tps), 1)
        tail = median((total - first) / total for _, first, total in runs if total)
        out["buffered_stream"] = (tail < BUFFERED_SHARE and out["stream_tps"] >= BUFFERED_TPS
                                  and median(r[0] for r in runs) >= MIN_STREAM_TOKENS)
    if load := fp.collection.get("load"):
        out["under_load"] = load
    return out


def _same_model(requested: str, observed: str) -> bool:
    a, b = model_key(requested), model_key(observed)
    return a in b or b in a


def build(fp: Fingerprint) -> dict[str, Any]:
    findings: list[dict[str, str]] = []

    def add(level: str, code: str, text: str) -> None:
        findings.append({"level": level, "code": code, "text": text})

    c = fp.collection
    # --- мусор в ответах
    damage = c.get("integrity") if (c.get("integrity") or {}).get("probes") is not None else None
    if damage is None and fp.samples:
        damage = {"concurrency": c.get("concurrency"), **integrity.inspect(fp.samples)}
    garbage = None
    if damage:
        parallel = damage.get("parallel")
        garbage = {"final": f"{damage['flagged']}/{damage['total']}", "final_concurrency": damage.get("concurrency")}
        if parallel:
            before = f"{parallel['flagged']}/{parallel['total']}"
            garbage.update(before_recheck=before, before_concurrency=parallel["concurrency"])
            change = f"{before} при concurrency={parallel['concurrency']}, {garbage['final']} при concurrency=1"
            if integrity.more_damaged(parallel, damage):
                add("alert", "garbage_under_load",
                    f"ответы портятся под параллельной нагрузкой ({change}): похоже на сбой сервера провайдера")
            elif not damage["damaged"]:
                add("warn", "garbage_maybe_load", f"мусора в ответах стало меньше ({change}), но разница может быть случайной")
        if damage["damaged"]:
            add("warn", "garbage", integrity.describe(damage)
                + "; причина — модель, её сборка или сервер" * bool(parallel or damage.get("concurrency") == 1))
        elif damage["localized"]:
            add("info", "garbage_localized", integrity.describe_localized(damage))

    # --- что за модель отвечает
    if mismatch := template.name_mismatch(fp):
        add("alert", "template_mismatch", f"{mismatch}; возможно, отвечает другая модель")
    ranked = template.rank_templates(fp)
    if ranked and ranked[0]["status"] == "wrapped":
        add("warn", "hidden_prompt", f"к запросу добавляется около {ranked[0]['extra_tokens']} токенов сверх шаблона: "
                                     "похоже на скрытый системный промпт")
    elif (fp.tokenizer_baseline or 0) > HIDDEN_BASELINE:
        add("warn", "hidden_prompt", f"в каждом запросе около {fp.tokenizer_baseline} лишних токенов: "
                                     "похоже на скрытый системный промпт")
    elif extra := template.default_system_tokens(fp):
        add("warn", "default_system", f"если системного сообщения нет, провайдер добавляет своё, около {extra} токенов: "
                                      "почти все пробы сняты с ним, и это может отличать их от эталона")
    if len({model_key(m) for m in fp.observed_models}) > 1:
        add("alert", "mixed_models", f"в ответах разные имена моделей: {', '.join(sorted(fp.observed_models))}")
    elif other := [m for m in fp.observed_models if not _same_model(fp.endpoint.model, m)]:
        add("warn", "renamed_model", f"запрошена {fp.endpoint.model}, в ответах указана {other[0]}")
    if len(fp.observed_system_fingerprints) > 1:
        nodes = ", ".join(f"{k} ×{v}" for k, v in sorted(fp.observed_system_fingerprints.items(), key=lambda x: -x[1])[:5])
        add("info", "several_nodes", f"отвечали разные узлы или прослойки: {nodes}")

    # --- как провайдер соблюдает API
    limit = c.get("max_tokens_exceeded") or {}
    ignored = bool(limit.get("checked")) and limit["exceeded"] / limit["checked"] > IGNORED_LIMIT_SHARE
    if ignored:
        add("warn", "max_tokens_ignored", f"max_tokens не соблюдается: превышен в {limit['exceeded']} из "
                                          f"{limit['checked']} ответов; сравнение семплов с другим endpoint искажено")
    if zero := c.get("usage_zero"):
        add("warn", "zero_usage", f"prompt_tokens=0 в пробах {', '.join(zero)}: учёт токенов у провайдера ненадёжен "
                                  "или ответил фильтр")
    speed = _speed(fp)
    if speed.get("buffered_stream"):
        add("warn", "buffered_stream", f"ответ приходит почти целиком в конце, поток, вероятно, копит провайдер: "
                                       f"{speed['stream_tps']} токенов/с в потоке не отражают скорость, "
                                       f"с учётом ожидания — {speed['effective_tps']}")
    if speed.get("ttft_ms", 0) >= SLOW_TTFT_MS:
        add("warn", "slow_first_token", f"первый токен приходит через {speed['ttft_ms'] / 1000:.0f} с: похоже на очередь запросов")
    lost, asked = len(c.get("numbers_rejected") or {}), fp.planned_probes.get("num", 0)
    if asked >= MIN_NUMBERS and asked - lost < MIN_NUMBERS:
        add("warn", "numbers_lost", f"числовая проба не удалась: годных ответов {asked - lost} из {asked}, "
                                    f"для сравнения нужно не меньше {MIN_NUMBERS}")
    if skipped := c.get("numbers_skipped"):
        add("warn", "numbers_skipped", "числовая проба не снята: на длинном задании модель рассуждает, отключить это не удалось"
            + ("; числа нашлись в поле рассуждения, сервер, вероятно, путает его с ответом"
               if skipped.get("answer_in_reasoning") else ""))
    if fp.errors:
        add("warn", "errors", f"ошибок при сборе: {len(fp.errors)}")
    if hits := c.get("rate_limited"):
        add("info", "rate_limited", f"429 получен {hits} раз, запросы повторены")
    if fp.capabilities.get("logprobs") is False:
        add("info", "no_logprobs", "logprobs не отдаются: модель сравнивается только по ответам и токенам")

    # --- рассуждения
    mode, via, share = c.get("thinking"), c.get("thinking_via"), c.get("reasoning_share")
    names = template.template_names(fp)
    if mode == "off" and via == "не требуется":
        text = "рассуждений нет и без специального параметра"
        if len(names) == 1 and names[0] in THINKING_BY_DEFAULT:
            text += f", хотя шаблон {names[0]} по умолчанию их включает: похоже, их выключает провайдер"
        if share and share >= RARE_REASONING:
            text = f"режим считался выключенным, но рассуждения встретились в {share:.0%} ответов"
            add("warn", "thinking_leaks", text)
        thinking = text
    elif mode == "off":
        thinking = f"рассуждения отключены через {via}"
        if share and share >= RARE_REASONING:
            add("warn", "thinking_leaks", f"{thinking}, но встретились в {share:.0%} ответов")
    elif mode == "minimal":
        thinking = "рассуждения отключить не удалось, они сокращены"
        used = c.get("thinking_tokens") or {}
        if None not in used.values() and used and used["minimal"] >= used["default"]:
            thinking = "рассуждения не отключаются, параметр сокращения не подействовал"
        add("warn", "thinking_stays", f"{thinking}: со снимками без рассуждений сравнение только грубое")
    elif mode == "as-is":
        thinking = f"режим не менялся, рассуждение в {share:.0%} ответов" if share is not None else "режим не менялся"
    else:
        thinking = None

    # --- инструменты
    tools = agent.summarize(fp.agent)
    if tools and tools["status"] != "ready":
        why = next(iter((tools.get("native") or tools.get("react_text") or {}).get("failures", {})), "")
        add("warn", "agent_" + tools["status"], f"инструменты: {tools['verdict']}" + (f" ({why})" if why else ""))

    step = stats.logit_step([x for reps in fp.logprobs.values() for x in reps])
    level = next((lv for lv in ("alert", "warn") if any(f["level"] == lv for f in findings)), "info")
    findings.sort(key=lambda f: ("alert", "warn", "info").index(f["level"]))
    return {
        "verdict": VERDICTS[level],
        "findings": findings,
        "provider": {
            "endpoint": fp.endpoint.base_url,
            "garbage": garbage,
            "concurrency": c.get("concurrency"),
            "rate_limited": c.get("rate_limited", 0),
            "errors": len(fp.errors),
            "logprobs": fp.capabilities.get("logprobs"),
            "max_tokens_respected": not ignored if limit.get("checked") else None,
            "traffic": c.get("traffic"),
        },
        "speed": speed,
        "thinking": {"mode": mode, "via": via, "reasoning_share": share, "text": thinking},
        "model": {
            "requested": fp.endpoint.model,
            "tokenizer_family": family_name(fp),
            "tokenizer_family_match": describe_family(fp),
            "chat_template": template.describe(fp),
            "logit_precision": stats.precision_hint(step),
        },
        "agent": tools,
    }


def of(fp: Fingerprint) -> dict[str, Any]:
    """Сводка снимка. У замеров из базы нет данных, чтобы собрать её заново, поэтому берётся сохранённая."""
    return fp.summary if fp.collection.get("reduced") else build(fp)


def render(s: dict[str, Any]) -> list[str]:
    """Строки для терминала: вывод, скорость, инструменты и замечания."""
    lines = [f"итог: {s['verdict']}"]
    speed = s["speed"]
    if "effective_tps" in speed:
        # Скорость в потоке осмысленна, только когда поток не накоплен на стороне провайдера.
        rate = f"скорость: {speed['effective_tps']} токенов/с с учётом ожидания"
        if not speed.get("buffered_stream"):
            rate += f", {speed['stream_tps']} в потоке"
        lines.append(f"{rate}; первый токен через {speed['ttft_ms']} мс")
    if load := speed.get("under_load"):
        lines.append(f"под нагрузкой (concurrency={load['concurrency']}): {load['tps']} токенов/с на запрос")
    if s["thinking"]["text"]:
        lines.append(s["thinking"]["text"])
    if s["agent"]:
        parts = [f"{title} {s['agent'][mode]['passed']}/{s['agent'][mode]['total']}"
                 for mode, title in (("native", "вызов функций"), ("react_text", "текстовый ReAct")) if mode in s["agent"]]
        lines.append(f"инструменты: {s['agent']['verdict']} ({', '.join(parts)})")
    return lines + [f"{ICONS[f['level']]} {f['text']}" for f in s["findings"]]
