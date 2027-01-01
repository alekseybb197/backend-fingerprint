"""Условия, в которых получены ответы: что модель делала на самом деле, а не какой параметр ей послали (ADR-0021).

Провайдер может проигнорировать параметр рассуждений, понять его по-своему или включить рассуждения сам. Поэтому
сопоставимость прогонов определяет наблюдение: рассуждала модель или отвечала сразу.
"""
from __future__ import annotations

import hashlib

from backend_fingerprint.collector import bind_request_context
from backend_fingerprint.family import _default_hashes
from backend_fingerprint.fingerprint import Fingerprint
from backend_fingerprint.probes import bound_hash

DIRECT, THINKS, CUT, UNKNOWN = "direct", "thinks", "cut", "unknown"
STATE_TEXT = {DIRECT: "отвечает сразу", THINKS: "сначала рассуждает", CUT: "рассуждает без запаса токенов, и ответы обрываются"}
# Старые снимки без доли рассуждений: остаётся верить запрошенному режиму.
_REQUESTED = {bind_request_context({}, {}, mode=m)[1]: s for m, s in (("off", DIRECT), ("minimal", THINKS))}
MIXED = (0.1, 0.9)  # доля рассуждений, при которой в прогоне смешаны оба поведения
ANSWERS = ("smp", "beh", "num", "lp")  # зависят от того, рассуждала ли модель


def state(fp: Fingerprint) -> str:
    share = fp.collection.get("reasoning_share")
    if share is not None:
        if share < 0.5:
            return DIRECT
        # Без запаса max_tokens рассуждение съедает ответ: у gpt-oss от 174 знаков оставалось 20. Это другие тексты.
        mode = (fp.summary.get("thinking") or {}).get("mode")
        return THINKS if mode == "minimal" or _REQUESTED.get(fp.context_sha256) == THINKS else CUT
    return _REQUESTED.get(fp.context_sha256, UNKNOWN)


def difference(here: str, there: str) -> str:
    if UNKNOWN in (here, there):
        return "не записано, рассуждала ли модель" + ("" if here == there else " здесь" if here == UNKNOWN else " там")
    if here == there:
        return "пробы или условия сбора разные"
    return f"здесь модель {STATE_TEXT[here]}, там {STATE_TEXT[there]}"


def mixed(fp: Fingerprint) -> float | None:
    """Доля рассуждений, если модель то рассуждала, то нет."""
    share = fp.collection.get("reasoning_share")
    return share if share is not None and MIXED[0] < share < MIXED[1] else None


def by_observation(fp: Fingerprint) -> Fingerprint:
    """Снимок с хешами проб, привязанными к наблюдаемому поведению вместо параметров запроса.

    Меняются только пробы набора default: для чужих исходный хеш неизвестен, и они сравниваются по-прежнему строго.
    Число токенов текста от режима не зависит вовсе. Шаблон чата зависит от параметров, его хеш не трогается.
    """
    known, seen, hashes = _default_hashes(), state(fp), dict(fp.probe_hashes)
    for key, value in fp.probe_hashes.items():
        raw, kind = known.get(key), key.split(":", 1)[0]
        if raw is None or value not in (raw, bound_hash(raw, fp.context_sha256 or "")):
            continue
        if kind == "tok":
            hashes[key] = raw
        elif kind in ANSWERS and seen != UNKNOWN:
            hashes[key] = hashlib.sha256(f"{raw}|{seen}".encode()).hexdigest()[:16]
    return fp.model_copy(update={"probe_hashes": hashes})
