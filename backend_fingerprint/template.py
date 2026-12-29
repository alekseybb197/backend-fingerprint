"""Шаблон чата по числу токенов: чем сервер оборачивает сообщения. Методика — ADR-0009.

Шаблон говорит, какую разметку получает модель, а не какие веса её читают. Но он отличает
версии, у которых токенизатор общий: Qwen4 и Qwen3.6, например.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from backend_fingerprint.fingerprint import Fingerprint
from backend_fingerprint.probes import bound_hash, load_suite

ERROR = "error"  # сервер отказался принять сообщения
E = ERROR
PROBES = ("base", "whitespace", "sys", "sys_empty", "dialog", "two_users", "late_sys", "old_think", "developer", "tool")
# Описание функции сервер разбирает и собирает заново, поэтому число токенов зависит и от движка.
SERVER_DEPENDENT = frozenset({"tool"})
MIN_FEATURES = 2     # у снимков без секции template известны только base и whitespace
MIN_WRAPPED = 5      # столько совпавших признаков нужно, чтобы объяснить другой base скрытым промптом

# Абсолютное число токенов для base и разница с ним для остальных проб. None — заранее не известно.
# Рассчитано по файлам Jinja (scripts/template_table.py). base и whitespace подтверждены снимками
# Qwen3.6, Qwen3.8, Qwen4, Llama 3.1 и 3.3, DeepSeek V4 и gpt-oss; остальные столбцы — только расчёт.
# Для Qwen3.6 и Qwen3.8 взят шаблон Qwen3.5.
TABLE: dict[tuple[str, str], tuple[int | str | None, ...]] = {
    ("Qwen4", "off"): (24, 10, 6, 5, 14, 6, 12, None, 6, 112),
    ("Qwen4", "on"): (23, 10, 6, 5, 14, 6, 12, None, 6, 112),
    ("Qwen3.5–3.8", "off"): (13, 6, 6, 5, 12, 6, E, 12, E, 225),
    ("Qwen3.5–3.8", "on"): (11, 6, 6, 5, 12, 6, E, 12, E, 225),
    ("Qwen3", "off"): (13, 10, 6, 5, 12, 6, 12, 12, 0, 118),
    ("Qwen3", "on"): (9, 10, 6, 5, 12, 6, 12, 12, 0, 118),
    ("Qwen3 Coder", ""): (9, 10, 6, 5, 12, 6, 12, 22, 6, 221),
    ("Qwen2.5", ""): (30, 10, -15, -16, 12, 6, 12, 24, 0, 113),
    ("QwQ", ""): (15, 10, 6, 5, 12, 6, 12, 12, 0, 118),
    ("Llama 3.1–3.3", ""): (36, 6, 1, 0, 12, 6, 12, 24, 6, 105),
    ("DeepSeek R1 Distill (Llama)", ""): (23, 10, 2, 0, 22, 6, 8, 22, 0, 0),
    ("DeepSeek R1 Distill (Qwen)", ""): (26, 10, 2, 0, 22, 6, 8, 22, 0, 0),
    ("DeepSeek V3.1", "off"): (9, 12, 1, 0, 10, 2, 3, 10, 0, 0),
    ("DeepSeek V3.1", "on"): (7, 12, 1, 0, 10, 2, 3, 10, 0, 0),
    ("DeepSeek V3.2", "off"): (9, 12, 1, 0, 8, 2, 3, 19, 0, 309),
    ("DeepSeek V3.2", "on"): (7, 12, 1, 0, 8, 2, 3, 19, 0, 309),
    ("DeepSeek V4", ""): (5, 12, 1, 0, 6, 2, 3, 16, 2, 247),
    ("gpt-oss", ""): (68, 10, 9, 0, 12, 5, 5, 24, 9, 40),
    ("Gemma 2", ""): (10, 7, E, E, 12, E, 12, 26, E, 0),
    ("Mistral Nemo", ""): (4, 10, 2, 1, 5, E, E, 17, E, 39),
}
MODES = {"off": "рассуждения выключены", "on": "рассуждения включены", "": ""}
# Какой шаблон следует из имени модели. Порядок важен; дистилляты и дообученные модели не проверяются.
CLAIMS: tuple[tuple[str, str], ...] = (
    (r"qwen[-_ ]?4(?!\d)", "Qwen4"),
    (r"qwen[-_ ]?3[._][5-8](?!\d)", "Qwen3.5–3.8"),
    (r"qwen[-_ ]?3[-_ ]?coder", "Qwen3 Coder"),
    (r"qwen[-_ ]?3(?![._]?\d)", "Qwen3"),
    (r"qwen[-_ ]?2[._]5", "Qwen2.5"),
    (r"llama[-_ ]?3[._][1-3]", "Llama 3.1–3.3"),
    (r"deepseek[-_ ]?v3[._]1", "DeepSeek V3.1"),
    (r"deepseek[-_ ]?v3[._]2", "DeepSeek V3.2"),
    (r"deepseek[-_ ]?v4", "DeepSeek V4"),
    (r"gpt[-_ ]?oss", "gpt-oss"),
)
DERIVED = re.compile(r"distill|hermes|abliterat|uncensored|finetun|merge|dolphin", re.I)


@lru_cache(maxsize=1)
def _default_hashes() -> dict[str, str]:
    return load_suite("default").probe_hashes()


def _known(fp: Fingerprint, key: str) -> bool:
    raw, seen = _default_hashes().get(key), fp.probe_hashes.get(key)
    return raw is not None and seen in (raw, bound_hash(raw, fp.context_sha256 or ""))


def features(fp: Fingerprint) -> dict[str, int | str]:
    """Наблюдаемые признаки, снятые пробами набора default."""
    out: dict[str, int | str] = {}
    if fp.tokenizer_baseline is None or not _known(fp, "base:baseline"):
        return out
    out["base"] = fp.tokenizer_baseline
    if "whitespace" in fp.tokenizer_deltas and _known(fp, "tok:whitespace"):
        out["whitespace"] = fp.tokenizer_deltas["whitespace"]
    out.update({k: v for k, v in fp.template.items() if k in PROBES and _known(fp, f"tpl:{k}")})
    return out


def rank_templates(fp: Fingerprint) -> list[dict[str, Any]]:
    """Сравнивает снимок с таблицей открытых шаблонов, лучшие — первыми."""
    seen = features(fp)
    rows = []
    for (name, mode), expected in TABLE.items():
        matched, mismatches = 0, []
        for probe, want in zip(PROBES, expected):
            got = seen.get(probe)
            # Отказ там, где шаблон сообщения принимает, — проверка шлюза или движка, а не признак шаблона.
            if got is None or want is None or (got == ERROR and want != ERROR):
                continue
            if got == want:
                matched += 1
            else:
                mismatches.append({"probe": probe, "candidate": got, "reference": want})
        total = matched + len(mismatches)
        wrong = {m["probe"] for m in mismatches} - SERVER_DEPENDENT
        extra = seen["base"] - expected[0] if "base" in seen else 0
        status = "different"
        if total >= MIN_FEATURES and not wrong:
            status = "same"
        elif wrong == {"base"} and matched >= MIN_WRAPPED and extra > 0:
            status = "wrapped"
        rows.append({"template": name, "mode": mode, "matched": matched, "total": total, "status": status,
                     "extra_tokens": extra if status == "wrapped" else 0, "mismatches": mismatches})
    order = {"same": 0, "wrapped": 1, "different": 2}
    return sorted((r for r in rows if r["total"]),
                  key=lambda r: (order[r["status"]], -r["matched"], len(r["mismatches"]), r["template"]))


def template_names(fp: Fingerprint) -> list[str]:
    """Шаблоны, неотличимые от наблюдаемого. Пусто — в таблице такого нет."""
    rows = rank_templates(fp)
    best = [r for r in rows if r["status"] == rows[0]["status"] != "different"] if rows else []
    # Чем меньше проб, тем больше шаблонов подходит: оставляем совпавшие не хуже лучшего.
    return list(dict.fromkeys(r["template"] for r in best if r["matched"] == best[0]["matched"]))


def describe(fp: Fingerprint) -> str | None:
    rows = rank_templates(fp)
    names = template_names(fp)
    if not names:
        return None
    best = rows[0]
    text = f"{' или '.join(names)}, {best['matched']} из {best['total']} признаков"
    if len(names) == 1 and best["mode"]:
        text += f", {MODES[best['mode']]}"
    if best["status"] == "wrapped":
        text += f"; лишних токенов {best['extra_tokens']}: похоже на скрытый системный промпт"
    return text


def claimed_template(model: str) -> str | None:
    """Шаблон, который следует из имени модели."""
    name = model.rsplit("/", 1)[-1]
    if DERIVED.search(name):
        return None
    return next((t for pattern, t in CLAIMS if re.search(pattern, name, re.I)), None)


def name_mismatch(fp: Fingerprint) -> str | None:
    """Имя модели обещает один шаблон, а наблюдается ровно другой из таблицы."""
    claimed, names = claimed_template(fp.endpoint.model), template_names(fp)
    if claimed is None or not names or claimed in names:
        return None
    closest = min((r for r in rank_templates(fp) if r["template"] == claimed), key=lambda r: len(r["mismatches"]))
    if len({m["probe"] for m in closest["mismatches"]} - SERVER_DEPENDENT) < 2:
        return None  # одно расхождение объясняется настройкой сервера
    diffs = ", ".join(f"{m['probe']} {m['candidate']} вместо {m['reference']}" for m in closest["mismatches"][:4])
    return f"модель названа {fp.endpoint.model}, а шаблон чата — {' или '.join(names)} ({diffs})"
