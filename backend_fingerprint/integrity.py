"""Поиск порчи в ответах: обрывки чужих ответов, склейка алфавитов, повторы.

Признаки подобраны так, чтобы срабатывать на текст, которого связная генерация почти не даёт.
Один ответ ничего не доказывает: при temperature=1 случайный токен встречается и у исправного
сервера. Поэтому вывод делается по доле ответов в снимке, а не по одному примеру.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

# Доля и число подозрительных ответов, с которых снимок считается испорченным.
MIN_FLAGGED = 3
MIN_SHARE = 0.02
# Сбой сервера задевает разные пробы. Если всё собрано в одной-двух, это скорее свойство модели:
# например, Qwen4 смешивает языки в русской пробе при temperature=1.
MIN_PROBES = 3
MAX_EXAMPLES = 5
EXAMPLE_CHARS = 160
# Порог и наименьшая длина фрагмента для поиска текста другой пробы (подобраны на снимках, ADR-0008).
LEAK_SCORE = 7.5
LEAK_WORDS = 3
P_VALUE = 0.05

_WORD = re.compile(r"[^\W\d_]+")
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|//[^\n]*", re.S)
_GLUED = re.compile(r"[a-z]{2,}[а-яё]{2,}|[а-яё]{2,}[a-z]{2,}", re.I)
_CYR = re.compile(r"[а-яё]", re.I)
# Служебные слова: рядом с ними слово другого алфавита — не термин и не название.
_EN = r"(?:the|a|an|of|to|in|on|at|by|for|and|or|but|is|are|was|were|be|it|its|with|from|that|when|as|finally)"
_SWITCH = re.compile(rf"\b{_EN}\s+[а-яё]{{3,}}|\b[а-яё]{{3,}}\s+{_EN}\b", re.I)
_EXOTIC = re.compile(r"[\u0590-\u06ff\u0900-\u0dff\u0e00-\u0e7f\u10a0-\u10ff\u1100-\u11ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_LOOP_WORD = re.compile(r"\b(\w+)(?:[\s,.;]+\1\b){3,}", re.I)
_LOOP_CHAR = re.compile(r"([^\s\-=_*.#~|])\1{9,}")
# Слово или фраза до пяти слов повторены подряд: «testing, testing», «own their data, own their data».
_ECHO = re.compile(r"\b(\w+(?:[ \t]+\w+){0,4})([ \t]*,[ \t]*(?:(?:and|or|и|или)[ \t]+)?|[ \t]+(?:(?:and|or|и|или)[ \t]+)?)\1\b", re.I)
MIN_ECHO_CHARS = 5
# Обычные усиления: «smaller and smaller», «again and again», «очень, очень».
_EMPHASIS = re.compile(r"again|really|never|every|очень|долго|много|снова|\w+er|\w+ее", re.I)
# Обрывок кода посреди обычного текста: name() {, snake_case.
_CODE_BIT = re.compile(r"\w\(\)\s*[{;]|[^\W\d_]{2,}_[^\W_]\w*")


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 2]


def _usual(pattern: re.Pattern[str], texts: list[str]) -> bool:
    """Признак встречается у пробы часто — это её свойство (код, иероглифы по заданию), а не порча."""
    return sum(bool(pattern.search(t)) for t in texts) > len(texts) / 5


def _echo(text: str) -> bool:
    return any(len(m[1]) >= MIN_ECHO_CHARS and not m[1].isdigit() and not _EMPHASIS.fullmatch(m[1])
               for m in _ECHO.finditer(text))


def _text_reason(text: str, exotic_expected: bool, code_expected: bool) -> str | None:
    """Признаки, видные в одном ответе."""
    if _LOOP_WORD.search(text) or _LOOP_CHAR.search(text):
        return "зацикливание"
    prose = _CODE.sub(" ", text)
    if _GLUED.search(prose):
        return "склейка алфавитов"
    if _SWITCH.search(prose):
        return "смена языка внутри фразы"
    if not exotic_expected and _EXOTIC.search(prose):
        return "посторонняя письменность"
    if not code_expected and _CODE_BIT.search(prose):
        return "обрывок кода"
    if _echo(prose):
        return "повтор подряд"
    return None


def _leaks(samples: dict[str, list[str]]) -> dict[tuple[str, int], str]:
    """Ответы с непрерывным фрагментом, который гораздо вероятнее в другой пробе, чем в своей.

    Вес слова — логарифм отношения долей ответов с этим словом в чужой и своей пробе (сам ответ
    не считается). Ищется фрагмент с наибольшей суммой; повтор слова веса не добавляет.
    """
    words = {pid: [_words(t) for t in texts] for pid, texts in samples.items()}
    freq = {pid: Counter(w for ws in lists for w in set(ws)) for pid, lists in words.items()}
    out: dict[tuple[str, int], str] = {}
    for pid, lists in words.items():
        n = len(lists)
        for i, ws in enumerate(lists):
            best, source = LEAK_SCORE, None
            for other, theirs in freq.items():
                if other == pid:
                    continue
                m, score, fragment = len(words[other]), 0.0, set()
                for w in ws:
                    if score <= 0:
                        score, fragment = 0.0, set()
                    if w in fragment:
                        continue
                    fragment.add(w)
                    weight = math.log(((theirs[w] + 0.5) / (m + 1)) / ((freq[pid][w] - 0.5) / n))
                    # Слово, которое и в чужой пробе встретилось один раз, ничего о ней не говорит.
                    score += min(weight, 0.0) if theirs[w] < 2 else weight
                    if score > best and len(fragment) >= LEAK_WORDS:
                        best, source = score, other
            if source:
                out[(pid, i)] = f"текст пробы {source}"
    return out


def inspect(samples: dict[str, list[str]]) -> dict[str, Any]:
    """Сводка по порче: сколько ответов подозрительно, почему и несколько примеров."""
    total = sum(map(len, samples.values()))
    leaks = _leaks(samples)
    reasons: Counter[str] = Counter()
    examples: list[dict[str, str]] = []
    for pid in sorted(samples):
        exotic, code = _usual(_EXOTIC, samples[pid]), _usual(_CODE_BIT, samples[pid])
        for i, text in enumerate(samples[pid]):
            reason = _text_reason(text, exotic, code) or leaks.get((pid, i))
            if reason is None:
                continue
            reasons["текст другой пробы" if reason.startswith("текст пробы ") else reason] += 1
            examples.append({"probe": pid, "reason": reason, "text": " ".join(text.split())[:EXAMPLE_CHARS]})
    flagged = len(examples)
    probes = Counter(e["probe"] for e in examples)
    enough = bool(total) and flagged >= MIN_FLAGGED and flagged / total >= MIN_SHARE
    spread = len(probes) >= min(MIN_PROBES, len(samples))
    # Примеры берём из разных проб, а не подряд из первой.
    seen: Counter[str] = Counter()
    order = []
    for e in examples:
        order.append((seen[e["probe"]], len(order), e))
        seen[e["probe"]] += 1
    return {
        "flagged": flagged,
        "total": total,
        "damaged": enough and spread,
        "localized": enough and not spread,
        "probes": dict(probes.most_common()),
        "reasons": dict(reasons.most_common()),
        "examples": [e for *_, e in sorted(order, key=lambda x: x[:2])[:MAX_EXAMPLES]],
    }


def more_damaged(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Доля порчи в a значимо выше, чем в b (односторонний точный критерий Фишера)."""
    x, n, y, m = a["flagged"], a["total"], b["flagged"], b["total"]
    if not n or not m:
        return False
    k = x + y
    denom = math.comb(n + m, k)
    p = sum(math.comb(n, i) * math.comb(m, k - i) for i in range(x, min(n, k) + 1)) / denom
    return p < P_VALUE


def describe(damage: dict[str, Any]) -> str:
    reasons = ", ".join(f"{r} ×{n}" for r, n in damage["reasons"].items())
    text = f"испорчено не менее {damage['flagged']} из {damage['total']} ответов"
    if "concurrency" in damage:
        text += f" при concurrency={damage['concurrency']}"
    return f"{text} ({reasons})"


def describe_localized(damage: dict[str, Any]) -> str:
    where = ", ".join(f"{p} ×{n}" for p, n in damage["probes"].items())
    return (f"подозрительных ответов {damage['flagged']} из {damage['total']}, но только в пробах {where}: "
            "похоже на свойство модели, а не на сбой сервера")


def describe_recheck(parallel: dict[str, Any], serial: dict[str, Any]) -> str:
    """Чем отличается повторный снимок. Причину порчи сравнение двух снимков не доказывает."""
    counts = f"{parallel['flagged']}/{parallel['total']} → {serial['flagged']}/{serial['total']}"
    if more_damaged(parallel, serial):
        why = ("порча ослабла: похоже, сервер портит ответы под параллельной нагрузкой" if serial["damaged"]
               else "порча пропала: похоже, сервер портит ответы под параллельной нагрузкой")
    elif serial["damaged"]:
        why = "порча осталась: от параллельности запросов она, вероятно, не зависит"
    else:
        why = "порчи стало меньше, но разница может быть случайной"
    return f"снимок переснят с concurrency=1 из-за испорченных ответов ({counts}); {why}"
