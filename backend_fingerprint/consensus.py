"""Согласие снимков без доверенного эталона (ADR-0013).

Снимки одной заявленной модели сравниваются между собой по числовой пробе. Если большинство согласно,
по этой группе считаются медианы остальных метрик и видно, кто от неё отличается. Согласие не
доказывает подлинности: провайдеры могут брать модель из одного источника.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from statistics import median
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from backend_fingerprint import integrity, numbers, summary
from backend_fingerprint.compare import Thresholds, common_probes, compare, fingerprint_distance
from backend_fingerprint.fingerprint import Fingerprint

MIN_GROUP = 3
MIN_HOSTS = 2
# Проверки, по которым участник сравнивается с группой. Скорость и метаданные описывают сервер, а не модель.
MODEL_CHECKS = ("tokenizer", "template", "logprobs", "mmd", "behavior")
COMPONENTS = {"samples": "тексты", "logprobs": "logprobs", "behavior": "поведение", "tokenizer": "токенизатор"}
STATUS_TEXT = {
    "found": "большинство согласно",
    "split": "согласия нет: ни одна группа не набрала большинства",
    "too_few": f"мало снимков: нужно не меньше {MIN_GROUP} сопоставимых",
    "single_host": "согласны только снимки одного провайдера: это не независимое подтверждение",
}


def host(fp: Fingerprint) -> str:
    return urlsplit(fp.endpoint.base_url).netloc or fp.endpoint.base_url


def latest(fps: list[Fingerprint]) -> list[Fingerprint]:
    """Один голос на пару «адрес + модель» и режим сбора: повторные снимки не должны перевешивать."""
    best: dict[tuple[str, str, str], Fingerprint] = {}
    for fp in fps:
        key = (fp.endpoint.base_url, fp.endpoint.model, fp.context_sha256 or "")
        if key not in best or fp.created_at > best[key].created_at:
            best[key] = fp
    return sorted(best.values(), key=lambda f: (f.label, f.created_at))


def _cliques(nodes: list[int], linked: set[tuple[int, int]]) -> list[tuple[int, ...]]:
    """Максимальные группы, где согласны все со всеми (Брон–Кербош)."""
    near = {n: {m for m in nodes if (min(n, m), max(n, m)) in linked and m != n} for n in nodes}
    out: list[tuple[int, ...]] = []

    def grow(group: set[int], candidates: set[int], done: set[int]) -> None:
        if not candidates and not done:
            out.append(tuple(sorted(group)))
            return
        pivot = max(candidates | done, key=lambda n: len(near[n] & candidates))
        for n in sorted(candidates - near[pivot]):
            grow(group | {n}, candidates & near[n], done & near[n])
            candidates = candidates - {n}
            done = done | {n}

    grow(set(), set(nodes), set())
    return sorted(out, key=lambda g: (-len(g), g))


def _spread(values: list[float]) -> dict[str, float] | None:
    return {"median": round(median(values), 4), "min": round(min(values), 4), "max": round(max(values), 4),
            "n": len(values)} if values else None


def _absolute(fp: Fingerprint) -> dict[str, float]:
    """Метрики одного снимка, которые имеет смысл усреднять по провайдерам."""
    s = summary.build(fp)
    out = {"effective_tps": s["speed"].get("effective_tps"), "ttft_ms": s["speed"].get("ttft_ms")}
    if fp.samples:
        damage = integrity.inspect(fp.samples)
        out["garbage_share"] = damage["flagged"] / damage["total"]
    if native := (s["agent"] or {}).get("native"):
        out["tools_passed"] = native["passed"] / native["total"]
    return {k: float(v) for k, v in out.items() if v is not None}


def _mode(values: list[Any]) -> Any:
    """Значение большинства; None, если большинства нет."""
    if not values:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count * 2 > len(values) else None


def analyze(fps: list[Fingerprint], th: Thresholds | None = None) -> dict[str, Any]:
    th = th or Thresholds()
    rejected: dict[int, str] = {}
    for n, fp in enumerate(fps):
        if len(fp.numbers) < th.numbers_same_prompts:
            rejected[n] = "нет числовой пробы" if not fp.numbers else f"числовых ответов {len(fp.numbers)}"
        elif fp.samples and integrity.inspect(fp.samples)["damaged"]:
            rejected[n] = "ответы испорчены"
    usable = [n for n in range(len(fps)) if n not in rejected]

    pairs, linked, comparable = [], set(), Counter()
    for i, j in combinations(usable, 2):
        ids = [k for k in common_probes(fps[i], fps[j], "num") if k in fps[i].numbers and k in fps[j].numbers]
        if len(ids) < th.numbers_same_prompts:
            continue
        res = numbers.compare({k: fps[i].numbers[k] for k in ids}, {k: fps[j].numbers[k] for k in ids})
        comparable.update((i, j))
        same = res["p_value"] >= th.numbers_alpha
        if same:
            linked.add((i, j))
        pairs.append({"left": fps[i].id, "right": fps[j].id, "same": same, "prompts": res["prompts"],
                      "separation": round(res["separation"], 4), "p_value": round(res["p_value"], 5)})
    for n in usable:
        if not comparable[n] and len(usable) > 1:
            rejected[n] = "другие условия сбора: не с чем сравнить"
    voters = [n for n in usable if comparable[n]]

    groups = _cliques(voters, linked) if voters else []
    # Одна случайно разошедшаяся пара даёт две равные группы. Берётся их общая часть,
    # остальные участники этих групп — спорные: согласны с одними и не согласны с другими.
    tied = [set(g) for g in groups if len(g) == len(groups[0])]
    core = tuple(sorted(set.intersection(*tied))) if tied else ()
    disputed = set.union(*tied) - set(core) if tied else set()
    group: tuple[int, ...] = ()
    if len(voters) < MIN_GROUP:
        status = "too_few"
    elif len(core) < MIN_GROUP or len(core) * 2 <= len(voters):
        status = "split"
    elif len({host(fps[n]) for n in core}) < MIN_HOSTS:
        status = "single_host"
    else:
        status, group = "found", core

    out: dict[str, Any] = {"status": status, "text": STATUS_TEXT[status], "alpha": th.numbers_alpha,
                           "voters": len(voters), "group": [fps[n].id for n in group],
                           "largest_groups": [[fps[n].id for n in g] for g in groups[:3]], "pairs": pairs}
    outside = [fps[n] for n in voters if fps[n].trusted and n not in group]
    out["trusted_in_group"] = [fps[n].id for n in group if fps[n].trusted]
    out["trusted_outside"] = [f.id for f in outside] if group else []

    comps: dict[tuple[int, int], dict[str, float]] = {}
    checks: dict[tuple[int, int], dict[str, str]] = {}
    if group:
        for n in voters:
            for m in group:
                if n != m and (n, m) not in checks:
                    res = fingerprint_distance(fps[n], fps[m])
                    comps[n, m] = comps[m, n] = res[1] if res else {}
                    rep = compare(fps[n], fps[m], th, np.random.default_rng(0))
                    checks[n, m] = checks[m, n] = {c.name: c.status for c in rep.checks if c.name in MODEL_CHECKS}

    rows = []
    for n, fp in enumerate(fps):
        row: dict[str, Any] = {"id": fp.id, "label": fp.label, "host": host(fp), "model": fp.endpoint.model,
                               "trusted": fp.trusted, "in_group": n in group,
                               "disputed": bool(group) and n in disputed, "excluded": rejected.get(n)}
        if group and n in voters:
            others = [m for m in group if m != n]
            row["distance"] = {k: round(median(v), 4) for k in COMPONENTS
                               if (v := [comps[n, m][k] for m in others if k in comps[n, m]])}
            separations = [p["separation"] for p in pairs
                           if fp.id in (p["left"], p["right"]) and {p["left"], p["right"]} & {fps[m].id for m in others}]
            if separations:
                row["distance"]["numbers"] = round(median(separations), 4)
            # Отличие засчитывается, если его показало сравнение с большинством остальных участников.
            row["deviates"] = [name for name in MODEL_CHECKS
                               if sum(checks[n, m].get(name) in ("fail", "warn") for m in others) * 2 > len(others)]
            row["metrics"] = {k: round(v, 4) for k, v in _absolute(fp).items()}
        rows.append(row)
    out["snapshots"] = rows

    if group:
        members = [r for r in rows if r["in_group"]]
        out["baseline"] = {
            "distance": {k: s for k in (*COMPONENTS, "numbers")
                         if (s := _spread([r["distance"][k] for r in members if k in r["distance"]]))},
            "metrics": {k: s for k in ("effective_tps", "ttft_ms", "garbage_share", "tools_passed")
                        if (s := _spread([r["metrics"][k] for r in members if k in r["metrics"]]))},
            "tokenizer_baseline": _mode([fps[n].tokenizer_baseline for n in group]),
            "tokenizer": {k: _mode([fps[n].tokenizer_deltas[k] for n in group if k in fps[n].tokenizer_deltas])
                          for k in sorted({k for n in group for k in fps[n].tokenizer_deltas})},
            "template": {k: _mode([fps[n].template[k] for n in group if k in fps[n].template])
                         for k in sorted({k for n in group for k in fps[n].template})},
        }
    return out


def render(r: dict[str, Any]) -> str:
    lines = [f"итог: {r['text']}" + (f" ({len(r['group'])} из {r['voters']})" if r["group"] else "")]
    names = {s["id"]: f"{s['label']} @ {s['host']}" for s in r["snapshots"]}
    if r["trusted_in_group"]:
        lines.append(f"в группе есть доверенный снимок: {', '.join(names[i] for i in r['trusted_in_group'])}")
    if r["trusted_outside"]:
        lines.append(f"❗ доверенный снимок не согласен с большинством: "
                     f"{', '.join(names[i] for i in r['trusted_outside'])} — верьте ему, а не большинству")
    for s in r["snapshots"]:
        if s["excluded"]:
            lines.append(f"  —  {names[s['id']]}: не участвует, {s['excluded']}")
            continue
        icon = " " if not r["group"] else "✅" if s["in_group"] else "❔" if s["disputed"] else "❌"
        text = f"  {icon} {names[s['id']]}"
        if "distance" in s:
            text += ": " + ", ".join(f"{COMPONENTS.get(k, 'числа')} {v:.3f}" for k, v in s["distance"].items())
            if s["deviates"]:
                text += f"; отличается от большинства группы: {', '.join(s['deviates'])}"
        lines.append(text)
    if r["group"]:
        b = r["baseline"]
        lines.append("медианы группы (от — до):")
        for k, v in b["distance"].items():
            lines.append(f"  расстояние, {COMPONENTS.get(k, 'числа')}: {v['median']:.3f} ({v['min']:.3f} — {v['max']:.3f})")
        for k, title, scale in (("effective_tps", "токенов/с с учётом ожидания", 1), ("ttft_ms", "первый токен, мс", 1),
                                ("garbage_share", "мусор, %", 100), ("tools_passed", "задания с инструментами, %", 100)):
            if v := b["metrics"].get(k):
                lines.append(f"  {title}: {v['median'] * scale:.1f} ({v['min'] * scale:.1f} — {v['max'] * scale:.1f})")
    elif r["pairs"]:
        lines.append("пары по числовой пробе:")
        for p in r["pairs"]:
            lines.append(f"  {'=' if p['same'] else '≠'} {names[p['left']]} | {names[p['right']]}: "
                         f"разделение {p['separation']:.3f}, p={p['p_value']:.4f}")
    return "\n".join(lines)
