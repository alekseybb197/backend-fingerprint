"""Насколько модели похожи: шкала 0–100 вместо ответа «различия есть» (ADR-0020).

Тест значимости находит любое отличие, поэтому другая сборка той же модели для него так же «отличается», как чужая модель.
Здесь расстояния переводятся в шкалу, опорные точки которой измерены на парах с известным родством.
"""
from __future__ import annotations

from statistics import median
from typing import Any

import numpy as np

from backend_fingerprint import numbers, stats
from backend_fingerprint.compare import _common, _logprob_signal
from backend_fingerprint.family import SERVER_DEPENDENT
from backend_fingerprint.fingerprint import Fingerprint

# Расстояние → индекс. Опорные точки: граница повторов, граница одного поколения, граница соседних поколений, разные семейства.
SCALE = {
    "samples": ((0.0, 100), (0.018, 90), (0.075, 60), (0.15, 30), (0.40, 0)),
    "logprobs": ((0.0, 100), (0.008, 90), (0.055, 60), (0.12, 30), (0.30, 0)),
    "numbers": ((0.0, 100), (0.012, 90), (0.035, 60), (0.07, 30), (0.12, 20)),
}
WEIGHTS = {"logprobs": 0.4, "samples": 0.4, "numbers": 0.2}
BANDS = ((90, "repeat"), (60, "sibling"), (30, "relative"), (-1, "other"))
BAND_TEXT = {
    "repeat": "не отличить от повторного прогона",
    "sibling": "та же модель в другой сборке или близкая модель того же поколения",
    "relative": "родственная модель, например соседнего поколения",
    "other": "другая модель",
    "family": "похоже, то же семейство моделей",
    "unsure": "неясно",
    "kin": "родственная модель: токенизатор тот же, ответы другие",
}
LEGEND = "шкала: 90–100 — как повторный прогон; 60–90 — та же модель в другой сборке или то же поколение; " \
         "30–60 — соседнее поколение; меньше 30 — другая модель; ≈ — грубо, условия разные"
OTHER_TOKENIZER = 0.35  # доля разошедшихся проб токенизатора, при которой модель точно другая
MIN_TEXT_PROBES, MIN_TEXTS, MIN_LOGPROBS, MIN_NUMBERS = 4, 4, 8, 8
# Одна модель отвечает сразу, другой прогон сначала рассуждает: тексты расходятся и у одной модели, шкала грубее (ADR-0021).
ROUGH_SCALE = ((0.0, 100), (0.018, 90), (0.075, 75), (0.15, 70), (0.25, 60), (0.32, 45), (0.40, 25), (0.55, 0))
ROUGH_BANDS = ((55, "family"), (30, "unsure"), (-1, "other"))
ROUGH_FAMILY = 40  # при общем токенизаторе хватает и меньшего сходства: gpt-oss в двух режимах даёт 51
ONLY_TOKENIZER = {"family": 50, "other": 10}  # ответов нет, но число токенов известно
SAME_TOKENIZER = 0.15


def band(index: float) -> str:
    return next(name for low, name in BANDS if index >= low)


def _texts(a: Fingerprint, b: Fingerprint, ids: list[str]) -> float | None:
    ids = [i for i in ids if len(a.samples.get(i, [])) >= MIN_TEXTS and len(b.samples.get(i, [])) >= MIN_TEXTS]
    if len(ids) < MIN_TEXT_PROBES:
        return None
    sim = stats.distribution_similarity({i: a.samples[i] for i in ids}, {i: b.samples[i] for i in ids})
    return None if sim is None else max(0.0, 1 - sim)


def _logprobs(a: Fingerprint, b: Fingerprint) -> float | None:
    ids = [i for i in _common(a, b, "lp") if a.logprobs.get(i) and b.logprobs.get(i)]
    # Распределения, не зависящие от промпта, — служебный токен формата, о модели они не говорят.
    if len(ids) < MIN_LOGPROBS or min(_logprob_signal(a, ids), _logprob_signal(b, ids)) < 0.05:
        return None
    return float(median(median(stats.topk_js(x, y)[0] for x in a.logprobs[i] for y in b.logprobs[i]) for i in ids))


def _numbers(a: Fingerprint, b: Fingerprint) -> float | None:
    ids = [i for i in _common(a, b, "num") if i in a.numbers and i in b.numbers]
    if len(ids) < MIN_NUMBERS:
        return None
    return max(0.0, numbers.compare({i: a.number_answer(i) for i in ids}, {i: b.number_answer(i) for i in ids})["separation"])


def _kin(lost: int, total: int) -> bool:
    """Токенизатор тот же: модели одного семейства или одного разработчика. Конкретную модель это не называет."""
    return total >= 8 and lost <= SAME_TOKENIZER * total


def _tokenizer(a: Fingerprint, b: Fingerprint) -> tuple[int, int]:
    """Сколько проб токенизатора разошлось и сколько их всего."""
    ids = [i for i in _common(a, b, "tok") if i in a.tokenizer_deltas and i in b.tokenizer_deltas and i not in SERVER_DEPENDENT]
    return sum(a.tokenizer_deltas[i] != b.tokenizer_deltas[i] for i in ids), len(ids)


def likeness(a: Fingerprint, b: Fingerprint) -> dict[str, Any] | None:
    """Сходство двух снимков в одинаковых условиях: индекс, ступень и расстояния. None — общих проб мало."""
    found = {"samples": _texts(a, b, _common(a, b, "smp")), "logprobs": _logprobs(a, b), "numbers": _numbers(a, b)}
    signals = {k: v for k, v in found.items() if v is not None}
    if not signals:
        return None
    total = sum(WEIGHTS[k] for k in signals)
    index = sum(WEIGHTS[k] * float(np.interp(v, *zip(*SCALE[k]))) for k, v in signals.items()) / total
    lost, total_tok = _tokenizer(a, b)
    if total_tok >= 8 and lost >= OTHER_TOKENIZER * total_tok:
        index = min(index, 25.0)
    index = round(index)  # ступень — по показанному числу: иначе 89,6 выводилось как 90 со ступенью ниже
    return {"index": index, "band": band(index), "signals": {k: round(v, 4) for k, v in signals.items()},
            "tokenizer_different": lost, "tokenizer_total": total_tok, "rough": False, "kin": _kin(lost, total_tok)}


def rough(a: Fingerprint, b: Fingerprint) -> dict[str, Any] | None:
    """Грубое сходство, когда одинаковых условий нет: тексты по своей шкале и токенизатор, который от режима не зависит.

    Семейство так различить можно, поколения внутри семейства нельзя.
    """
    distance = _texts(a, b, sorted(a.samples.keys() & b.samples.keys())) if a.suite_name == b.suite_name else None
    lost, total = _tokenizer(a, b)
    other = total >= 8 and lost >= OTHER_TOKENIZER * total
    same = _kin(lost, total)
    if distance is not None:
        index = float(np.interp(distance, *zip(*ROUGH_SCALE)))
        index = min(index, 20.0) if other else index
        name = next(name for low, name in ROUGH_BANDS if index >= low)
        if same:
            name = "family" if index >= ROUGH_FAMILY else "kin"
    elif other or same:
        name = "other" if other else "family"
        index = ONLY_TOKENIZER[name]
    else:
        return None
    return {"index": round(index), "band": name, "signals": {} if distance is None else {"samples": round(distance, 4)},
            "tokenizer_different": lost, "tokenizer_total": total, "rough": True, "kin": same}
