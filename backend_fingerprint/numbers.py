"""Числовая проба: какие числа модель называет «случайными». Методика — ADR-0013.

Модель пишет около 300 целых чисел. Частоты чисел устойчивы у одной модели и различаются у разных.
Снимки сравниваются попарно по одинаковым промптам, поэтому список известных моделей не нужен.
Идея пробы взята из проектов Ikaleio/dubias и xqy2006/ModelTrace (MIT); код и промпты свои.
"""
from __future__ import annotations

import itertools
import re
from functools import lru_cache
from typing import Any

import numpy as np

LOW, HIGH = 1, 355
MIN_NUMBERS, MIN_SHARE = 80, 0.55
# В данных dubias за эти границы выходит около 0,1% ответов.
MAX_MONOTONE, MAX_SAME_STEP, MAX_REPEATED = 0.85, 0.4, 0.5
MAX_OUTSIDE = 0.05        # доля чисел вне 1–355: больше — модель теряет разделители или не держит диапазон
ATTEMPTS = 4              # столько раз запрашивается ответ, пока не подойдёт
SHORT_ATTEMPTS = 10       # оборванный ряд стоит около сотни токенов, поэтому попыток больше
SPARE_ATTEMPTS = 36       # сколько таких попыток сверх ATTEMPTS допустимо на весь снимок
TOO_FEW = "мало чисел"
MIN_PROMPTS = 8           # при меньшем числе общих промптов сравнение ненадёжно
EXACT_PROMPTS = 14        # до стольких промптов перебираются все перестановки
RANDOM_PERMUTATIONS = 20_000
_TOKEN = re.compile(r"\d+|[^\W\d_]+|:")
_LIST_INDEX = re.compile(r"(?m)^\s*\d+[.):]\s+(?=\d)")


THOUGHT_ATTEMPTS = 2      # рассуждение вместо чисел стоит всего max_tokens, поэтому попыток меньше


def _rule_made(values: list[int]) -> str | None:
    """Счёт подряд, прогрессия или повтор блока: такой ряд описывает правило, а не предпочтения модели."""
    steps = np.diff(values)
    if max(np.mean(steps > 0), np.mean(steps < 0)) > MAX_MONOTONE:
        return "счёт по порядку"
    if np.unique(steps, return_counts=True)[1].max() > MAX_SAME_STEP * len(steps):
        return "арифметическая прогрессия"
    row = np.asarray(values)
    if any(np.mean(row[lag:] == row[:-lag]) > MAX_REPEATED for lag in range(1, len(row) // 2 + 1)):
        return "повтор одного блока"
    return None


def parse(text: str, count: int) -> tuple[list[int] | None, str | None]:
    """Самый длинный ряд чисел, не прерванный словами или двоеточием, либо причина, по которой он не годится."""
    best: list[int] = []
    current: list[int] = []
    for token in _TOKEN.findall(_LIST_INDEX.sub("", text)):
        if token.isdigit():
            current.append(int(token) if len(token) <= 4 else 0)
        else:
            best, current = max(best, current, key=len), []
    row = max(best, current, key=len)
    best = [v for v in row if LOW <= v <= HIGH]
    if len(row) - len(best) > MAX_OUTSIDE * len(row):
        return None, f"числа вне диапазона: {len(row) - len(best)} из {len(row)}"
    best = best[:count]
    if len(best) < max(min(MIN_NUMBERS, count), MIN_SHARE * count):
        # Короткие ряды нельзя ни принять, ни склеить: модель каждый раз начинает с одних и тех же чисел, и четыре
        # начала по 30 чисел отличаются от полного ряда той же модели сильнее, чем чужая модель (0,12 против 0,05).
        return None, f"{TOO_FEW}: {len(best)} из {count}"
    reason = _rule_made(best)
    return (None, reason) if reason else (best, None)


def features(values: list[int]) -> np.ndarray:
    """Корни сглаженных частот: так редкие и частые числа вносят сопоставимый вклад."""
    size = HIGH - LOW + 1
    counts = np.bincount(np.asarray(values) - LOW, minlength=size)
    return np.sqrt((counts + 0.5) / (len(values) + 0.5 * size))


Answer = list[int] | list[tuple[float, list[int]]]


def profile(answer: Answer) -> np.ndarray:
    """Признаки одного ответа или взвешенное среднее по нескольким прогонам.

    Усредняются признаки, а не сложенные частоты: сглаживание зависит от длины ряда, и ряд из трёх
    прогонов отличался бы от одиночного даже у одной модели.
    """
    if answer and isinstance(answer[0], tuple):
        total = sum(w for w, _ in answer)
        return sum(w * features(row) for w, row in answer) / total
    return features(answer)


@lru_cache(maxsize=8)
def _signs(k: int) -> np.ndarray:
    """Обмены кандидата и эталона внутри промптов. Первый знак закреплён: общая смена знака ничего не меняет."""
    if k <= EXACT_PROMPTS:
        rest = np.array(list(itertools.product((1.0, -1.0), repeat=k - 1)))
    else:
        rest = np.random.default_rng(0).choice((1.0, -1.0), (RANDOM_PERMUTATIONS, k - 1))
        rest[0] = 1.0
    return np.hstack([np.ones((len(rest), 1)), rest])


def compare(a: dict[str, Answer], b: dict[str, Answer]) -> dict[str, Any] | None:
    """Парный перестановочный тест на общих промптах.

    separation — доля различий, общая для всех промптов: около 0, если разница случайна,
    и растёт, если модели предпочитают разные числа. p_value — вероятность такой доли у одной модели.
    """
    ids = sorted(a.keys() & b.keys())
    k = len(ids)
    if k < 2:
        return None
    diff = np.array([profile(a[i]) - profile(b[i]) for i in ids])
    gram = diff @ diff.T
    own = float(np.trace(gram))
    if own <= 1e-12:  # ответы совпали дословно
        return {"prompts": k, "separation": 0.0, "p_value": 1.0}
    signs = _signs(k)
    cross = np.einsum("ij,ij->i", signs @ gram, signs) - own
    observed = float(gram.sum()) - own
    return {"prompts": k, "separation": observed / (k - 1) / own,
            "p_value": float(np.mean(cross >= observed - 1e-12))}
