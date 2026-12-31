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
EXACT_PROMPTS = 14        # до стольких промптов перебираются все перестановки
RANDOM_PERMUTATIONS = 20_000
_TOKEN = re.compile(r"\d+|[^\W\d_]+|:")
_LIST_INDEX = re.compile(r"(?m)^\s*\d+[.):]\s+(?=\d)")


def parse(text: str, count: int) -> list[int] | None:
    """Самый длинный ряд чисел, не прерванный словами или двоеточием; None, если чисел слишком мало."""
    best: list[int] = []
    current: list[int] = []
    for token in _TOKEN.findall(_LIST_INDEX.sub("", text)):
        if token.isdigit():
            value = int(token) if len(token) <= 4 else 0
            if LOW <= value <= HIGH:
                current.append(value)
        else:
            best, current = max(best, current, key=len), []
    best = max(best, current, key=len)[:count]
    return best if len(best) >= max(min(MIN_NUMBERS, count), MIN_SHARE * count) else None


def features(values: list[int]) -> np.ndarray:
    """Корни сглаженных частот: так редкие и частые числа вносят сопоставимый вклад."""
    size = HIGH - LOW + 1
    counts = np.bincount(np.asarray(values) - LOW, minlength=size)
    return np.sqrt((counts + 0.5) / (len(values) + 0.5 * size))


@lru_cache(maxsize=8)
def _signs(k: int) -> np.ndarray:
    """Обмены кандидата и эталона внутри промптов. Первый знак закреплён: общая смена знака ничего не меняет."""
    if k <= EXACT_PROMPTS:
        rest = np.array(list(itertools.product((1.0, -1.0), repeat=k - 1)))
    else:
        rest = np.random.default_rng(0).choice((1.0, -1.0), (RANDOM_PERMUTATIONS, k - 1))
        rest[0] = 1.0
    return np.hstack([np.ones((len(rest), 1)), rest])


def compare(a: dict[str, list[int]], b: dict[str, list[int]]) -> dict[str, Any] | None:
    """Парный перестановочный тест на общих промптах.

    separation — доля различий, общая для всех промптов: около 0, если разница случайна,
    и растёт, если модели предпочитают разные числа. p_value — вероятность такой доли у одной модели.
    """
    ids = sorted(a.keys() & b.keys())
    k = len(ids)
    if k < 2:
        return None
    diff = np.array([features(a[i]) - features(b[i]) for i in ids])
    gram = diff @ diff.T
    own = float(np.trace(gram))
    if own <= 1e-12:  # ответы совпали дословно
        return {"prompts": k, "separation": 0.0, "p_value": 1.0}
    signs = _signs(k)
    cross = np.einsum("ij,ij->i", signs @ gram, signs) - own
    observed = float(gram.sum()) - own
    return {"prompts": k, "separation": observed / (k - 1) / own,
            "p_value": float(np.mean(cross >= observed - 1e-12))}
