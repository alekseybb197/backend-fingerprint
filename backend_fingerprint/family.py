"""Семейство модели по токенизатору: отдельный вопрос от «та же ли это модель».

Токенизатор общий у всего семейства, поэтому он надёжно отличает Llama от Qwen, но не
70B от 8B. Конкретную модель определяют logprobs и семплы. Методика — ADR-0007.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

from backend_fingerprint.fingerprint import Fingerprint
from backend_fingerprint.probes import bound_hash, load_suite

FamilyStatus = Literal["same", "different", "unclear", "unknown"]

# Зависят от сервера, а не от модели: разбор <|...|> в тексте пользователя и правила претокенизации.
SERVER_DEPENDENT = frozenset({"special_tokens", "korean_arabic_hindi"})
MIN_PROBES = 10     # на меньшем числе проб разные токенизаторы могут совпасть случайно
SAME_SHARE = 0.92   # 13 из 14
DIFF_SHARE = 0.65   # 9 из 14

PROBES = ("cjk", "diacritics", "emoji_zwj", "go_code", "json_blob", "mixed_case", "numbers", "python_code",
          "rare_english", "repeats", "ru_long_word", "ru_pangram", "url_b64", "whitespace")
# Число токенов пробы минус baseline для набора default. Получено из открытых токенизаторов
# (scripts/tokenizer_table.mjs); Qwen3.5+ — из трёх совпавших снимков Qwen3.6, Qwen3.8 и Qwythos (Qwen3.5).
TABLE: dict[str, tuple[int, ...]] = {
    "Qwen3.5+": (14, 21, 39, 25, 21, 13, 67, 33, 19, 7, 17, 18, 29, 6),
    "Qwen1.5–Qwen3": (21, 22, 22, 23, 21, 13, 67, 32, 20, 7, 22, 23, 29, 6),
    "Llama 3.x": (22, 23, 34, 23, 21, 13, 37, 30, 19, 7, 20, 18, 29, 6),
    "Llama 2": (31, 24, 46, 33, 24, 21, 70, 36, 25, 13, 22, 26, 39, 9),
    "GPT-4o и gpt-oss (o200k)": (20, 19, 28, 24, 22, 13, 37, 30, 18, 7, 18, 18, 29, 6),
    "GPT-4 (cl100k)": (33, 24, 39, 23, 21, 13, 37, 30, 20, 7, 29, 35, 29, 6),
    "DeepSeek V3–V4": (20, 18, 26, 24, 22, 16, 39, 32, 19, 9, 17, 21, 30, 7),
    "Gemma 3": (15, 18, 15, 31, 21, 17, 68, 34, 17, 8, 15, 17, 35, 7),
    "Gemma 2": (15, 15, 15, 31, 20, 17, 67, 34, 16, 8, 15, 17, 35, 7),
    "Mistral Nemo": (21, 18, 47, 25, 21, 15, 69, 34, 19, 25, 19, 20, 32, 7),
    "Command R+ и Aya Expanse": (16, 16, 28, 31, 20, 18, 68, 33, 16, 5, 13, 17, 35, 6),
    "Yi": (26, 32, 45, 33, 29, 20, 69, 37, 23, 22, 32, 39, 38, 9),
}


# Имя модели → её токенизатор в TABLE. Имя сверяется с начала: yandex/gpt-pro-5.1 — не GPT-5.1.
CLAIMS: tuple[tuple[str, str], ...] = (
    (r"qwen[-_ ]?(3[._][5-8]|4)(?!\d)", "Qwen3.5+"),
    (r"qwen[-_ ]?(1[._]5|2|2[._]5|3)(?![._]?\d)", "Qwen1.5–Qwen3"),
    (r"(meta[-_ ])?llama[-_ ]?3(?!\d)", "Llama 3.x"),
    (r"gpt[-_ ]?(oss|4o|4[._]1|5)(?!\d)", "GPT-4o и gpt-oss (o200k)"),
    (r"deepseek[-_ ]?(v3|v4|r1)(?!\d)", "DeepSeek V3–V4"),
    (r"gemma[-_ ]?3(?!\d)", "Gemma 3"),
    (r"gemma[-_ ]?2(?!\d)", "Gemma 2"),
)


def classify(matched: int, total: int) -> FamilyStatus:
    if total < MIN_PROBES:
        return "unknown"
    share = matched / total
    return "same" if share >= SAME_SHARE else "different" if share <= DIFF_SHARE else "unclear"


@lru_cache(maxsize=1)
def _default_hashes() -> dict[str, str]:
    return load_suite("default").probe_hashes()


def _known_probe(fp: Fingerprint, pid: str) -> bool:
    """Текст пробы совпадает с набором default. Режим рассуждений и extra_body на число токенов
    текста не влияют, поэтому хеш проверяется с учётом контекста самого снимка."""
    key = f"tok:{pid}"
    raw, seen = _default_hashes().get(key), fp.probe_hashes.get(key)
    return raw is not None and seen in (raw, bound_hash(raw, fp.context_sha256 or ""))


def common_probes(a: Fingerprint, b: Fingerprint) -> list[str]:
    """Общие пробы двух снимков, в том числе снятых в разных режимах."""
    return sorted(
        i for i in a.tokenizer_deltas.keys() & b.tokenizer_deltas.keys() - SERVER_DEPENDENT
        if a.probe_hashes.get(f"tok:{i}") == b.probe_hashes.get(f"tok:{i}") is not None
        or (_known_probe(a, i) and _known_probe(b, i))
    )


def same_family(a: Fingerprint, b: Fingerprint) -> tuple[FamilyStatus, int, int, list[dict[str, Any]]]:
    ids = common_probes(a, b)
    mismatches = [{"probe": i, "candidate": a.tokenizer_deltas[i], "reference": b.tokenizer_deltas[i]}
                  for i in ids if a.tokenizer_deltas[i] != b.tokenizer_deltas[i]]
    matched = len(ids) - len(mismatches)
    return classify(matched, len(ids)), matched, len(ids), mismatches


@lru_cache(maxsize=1)
def _probe_weights() -> dict[str, int]:
    """Различительная сила пробы: сколько разных значений она даёт в таблице.

    Это эвристический вес для ранжирования, а не вероятность и не новый порог same.
    """
    return {probe: max(1, len({row[n] for row in TABLE.values()}) - 1) for n, probe in enumerate(PROBES)}


def rank_families(fp: Fingerprint) -> list[dict[str, Any]]:
    """Ранжирует семейства по статусу и взвешенной точности.

    Статус по-прежнему определяется исходной долей совпавших проб. Веса лишь выбирают
    наиболее подходящего кандидата и не смягчают пороги same/different.
    """
    ids = [(n, i) for n, i in enumerate(PROBES) if i in fp.tokenizer_deltas and _known_probe(fp, i)]
    if not ids:
        return []
    weights = _probe_weights()
    rows = []
    for name, deltas in TABLE.items():
        mismatches = [{"probe": i, "candidate": fp.tokenizer_deltas[i], "reference": deltas[n]}
                      for n, i in ids if fp.tokenizer_deltas[i] != deltas[n]]
        matched = len(ids) - len(mismatches)
        total_weight = sum(weights[i] for _, i in ids)
        mismatch_weight = sum(weights[m["probe"]] for m in mismatches)
        rows.append({"family": name, "matched": matched, "total": len(ids),
                     "accuracy": (total_weight - mismatch_weight) / total_weight,
                     "status": classify(matched, len(ids)), "mismatches": mismatches})
    order = {"same": 0, "unclear": 1, "different": 2, "unknown": 3}
    return sorted(rows, key=lambda r: (order[r["status"]], -r["accuracy"], -r["matched"], r["family"]))


def _best_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    first = rows[0]
    return [r for r in rows if r["status"] == first["status"] and r["accuracy"] == first["accuracy"]]


def family_name(fp: Fingerprint) -> str | None:
    """Строгое имя семейства: приблизительный кандидат здесь не считается подтверждением."""
    best = next(iter(rank_families(fp)), None)
    return best["family"] if best and best["status"] == "same" else None


def describe_family(fp: Fingerprint) -> str | None:
    """Лучший кандидат с точностью; не заменяет консервативный family_name()."""
    best_rows = _best_rows(rank_families(fp))
    if not best_rows:
        return None
    best = best_rows[0]
    names = list(dict.fromkeys(r["family"] for r in best_rows))
    text = (f"{' или '.join(names)}, {best['matched']} из {best['total']} проб, "
            f"точность {best['accuracy']:.0%}")
    suffix = {"unclear": ", приблизительное совпадение",
              "different": ", ближайший вариант, семейство не подтверждено",
              "unknown": ", недостаточно проб для классификации"}
    return text + suffix.get(best["status"], "")


def claim_check(fp: Fingerprint, name: str) -> tuple[bool, str] | None:
    """Соответствует ли токенизатор заявленному имени. Эталон в базе для этого не нужен. None — сказать нельзя."""
    from backend_fingerprint.template import DERIVED

    short = name.rsplit("/", 1)[-1]
    claimed = None if DERIVED.search(short) else next((t for pattern, t in CLAIMS if re.match(pattern, short, re.I)), None)
    row = next((r for r in rank_families(fp) if r["family"] == claimed), None)
    if row is None or row["status"] not in ("same", "different"):
        return None
    if row["status"] == "same":
        return True, f"токенизатор {claimed}, {row['matched']} из {row['total']} проб"
    seen = family_name(fp)
    return False, (f"имя обещает токенизатор {claimed}, но совпало {row['matched']} из {row['total']} проб"
                   + (f", это токенизатор {seen}" if seen else ""))
