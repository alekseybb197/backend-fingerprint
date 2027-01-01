"""Эталон модели: усреднённые замеры по прогонам одной канонической модели (ADR-0015).

Эталон строится из доверенных прогонов, а если их нет — из согласного большинства провайдеров. Он хранится как
сводный отпечаток, поэтому с ним сравнивают теми же проверками, что и обычные снимки друг с другом.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from statistics import median
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from backend_fingerprint import conditions, family, integrity, likeness, numbers, stats, summary, template
from backend_fingerprint.compare import Thresholds, _common, compare, fingerprint_distance
from backend_fingerprint.consensus import _cliques
from backend_fingerprint.family import SERVER_DEPENDENT
from backend_fingerprint.fingerprint import BLANK_POLICY, EndpointInfo, Fingerprint, LatencyStats, build_alias
from backend_fingerprint.storage import ObservationStore, StaleReference, StorageError

METHOD = 5             # увеличить, если расчёт изменился: сохранённые эталоны пересчитаются
MIN_PROVIDERS = 3      # меньшее число провайдеров большинства не образует
MAX_RUNS = 5           # последних ответов источника на одну пробу: старые описывают прежнее состояние провайдера
MAX_TEXTS, MAX_REPEATS = 48, 6  # семплов и повторов logprobs на пробу от одного источника
RIVAL_MARGIN = 7       # на столько другая модель должна быть ближе заявленной, чтобы это что-то значило
MIN_TOKENIZER_DIFF = 2  # сколько проб должно разойтись, чтобы говорить о другом токенизаторе
MODE_TOKENS = 6        # на столько токенов запрос может измениться из-за самого режима рассуждений
FAVOURITES = 20        # сколько любимых чисел показывать в параметрах

KIND_TEXT = {
    "trusted": "по доверенным прогонам",
    "consensus": "по согласному большинству провайдеров; это не доказательство подлинности",
    "provisional": f"предварительный: согласных провайдеров меньше {MIN_PROVIDERS}, "
                   "поэтому видно расхождение, но не видно, кто прав",
    "none": "построить нельзя",
}
VERDICT_TEXT = {
    "match": "отличий от эталона не найдено",
    "serving": "модель похожа на эталон, но обслуживается иначе: вопрос к провайдеру",
    "model": "отвечает иначе, хотя запрос обрабатывается так же: вопрос к модели (веса, версия или квантизация)",
    "unclear": "отвечает иначе, но и запрос обрабатывается иначе: модель и провайдера не разделить",
    "differs": "расходится с предварительным эталоном; кто из них прав, неизвестно",
    "self": "эталон построен только по этой паре, сравнивать не с чем",
    "split": "эталона нет: источники расходятся между собой, и ни одна сторона не набрала большинства",
    "unknown": "данных для сравнения с эталоном мало",
}
# Замечания сводки, которые сами по себе могут изменить ответы модели.
CONFOUNDERS = ("garbage", "garbage_under_load", "hidden_prompt", "default_system", "thinking_leaks", "thinking_stays",
               "max_tokens_ignored", "template_mismatch")


@dataclass
class Run:
    """Прогон из журнала вместе со снимком."""
    fp: Fingerprint
    provider: str
    alias: str
    canonical: str
    variant: str = ""
    trusted: bool = False

    def __post_init__(self) -> None:
        self.fp = conditions.by_observation(self.fp)

    @property
    def state(self) -> str:
        return conditions.state(self.fp)

    @property
    def source(self) -> tuple[str, str]:
        """Источник прогона. Разные сборки одной модели — разные источники, усреднять их вместе нельзя."""
        return self.provider, build_alias(self.alias, self.variant)

    @cached_property
    def unusable(self) -> str | None:
        """Почему прогон не годится для эталона; поиск порчи небыстрый, поэтому результат запоминается."""
        return _unusable(self.fp)


class Pooled(Fingerprint):
    """Сводный отпечаток. В numbers лежит один ряд на пробу, все ряды с весами — в number_runs."""
    number_runs: dict[str, list[tuple[float, list[int]]]] = {}

    def number_answer(self, probe: str) -> Any:
        return self.number_runs[probe]


def _top(values: Iterable[Any]) -> Any:
    """Значение строгого большинства или None."""
    values = list(values)
    if not values:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count * 2 > len(values) else None


def _interleave(rows: list[list[Any]], limit: int) -> list[Any]:
    """По одному ответу от каждого прогона по кругу, чтобы при обрезке не пропал ни один прогон."""
    out = [row[n] for n in range(max(map(len, rows), default=0)) for row in rows if n < len(row)]
    return out[:limit]


def _balanced(sources: list[list[list[Any]]], limit: int) -> list[Any]:
    """Поровну от каждого источника: провайдер с десятью прогонами не должен перевесить провайдера с одним."""
    rows = [r for r in (_interleave(s, limit) for s in sources) if r]
    share = min(map(len, rows), default=0)
    return [x for r in rows for x in r[:share]]


def pool(sources: list[list[Fingerprint]], name: str, trusted: bool = False,
         like: Fingerprint | None = None) -> Pooled:
    """Усредняет прогоны: источники равноправны, прогоны внутри источника тоже.

    like — отпечаток, с которым будет сравнение: берутся пробы, снятые в тех же условиях, если они есть.
    """
    sources = [sorted(s, key=lambda f: (f.created_at, f.id)) for s in sources]
    fps = [fp for s in sources for fp in s]
    newest = max(fps, key=lambda f: (f.created_at, f.id))
    # Проба с другим хешем снята в других условиях, усреднять её нельзя. Берётся вариант
    # большинства источников, а при равенстве — самый новый.
    hashes: dict[str, str] = {}
    for key in {k for fp in fps for k in fp.probe_hashes}:
        if like and any(fp.probe_hashes.get(key) == like.probe_hashes.get(key) for fp in fps):
            if key in like.probe_hashes:
                hashes[key] = like.probe_hashes[key]
                continue
        votes: Counter[str] = Counter()
        for s in sources:
            votes.update({fp.probe_hashes[key] for fp in s if key in fp.probe_hashes})
        best = max(votes.values())
        tied = {h for h, n in votes.items() if n == best}
        hashes[key] = next(fp.probe_hashes[key] for fp in sorted(fps, key=lambda f: f.created_at, reverse=True)
                           if fp.probe_hashes.get(key) in tied)

    def section(kind: str, attr: str) -> dict[str, list[list[Any]]]:
        """Проба → значения по источникам."""
        out: dict[str, list[list[Any]]] = {}
        for s in sources:
            found: dict[str, list[Any]] = {}
            for fp in s:
                for pid, value in getattr(fp, attr).items():
                    if fp.probe_hashes.get(f"{kind}:{pid}") == hashes.get(f"{kind}:{pid}") is not None:
                        found.setdefault(pid, []).append(value)
            for pid, values in found.items():
                out.setdefault(pid, []).append(values[-MAX_RUNS:])
        return out

    def agreed(kind: str, attr: str) -> dict[str, Any]:
        out = {pid: _top(v for v in map(_top, by_source) if v is not None)
               for pid, by_source in section(kind, attr).items()}
        return {k: v for k, v in sorted(out.items()) if v is not None}

    base = hashes.get("base:baseline")
    number_runs = {pid: [(1 / len(by_source) / len(rows), row) for rows in by_source for row in rows]
                   for pid, by_source in sorted(section("num", "numbers").items())}
    usage = [fp for fp in fps if fp.latency.tps and fp.latency.tps_source == "usage"]
    texts = {pid: _balanced(v, MAX_TEXTS) for pid, v in sorted(section("smp", "samples").items())}
    logprobs = {pid: _balanced(v, MAX_REPEATS) for pid, v in sorted(section("lp", "logprobs").items())}
    behavior = {pid: _balanced(v, MAX_REPEATS) for pid, v in sorted(section("beh", "behavior").items())}
    return Pooled(
        id=f"reference:{name}", label=f"эталон {name}", trusted=trusted, created_at=newest.created_at,
        endpoint=EndpointInfo(base_url=newest.endpoint.base_url, model=newest.endpoint.model),
        suite_name=newest.suite_name, suite_sha256=newest.suite_sha256, context_sha256=newest.context_sha256,
        probe_hashes=dict(sorted(hashes.items())), capabilities={"logprobs": any(logprobs.values())},
        collection={"blank_policy": BLANK_POLICY},
        planned_probes={k: max(fp.planned_probes.get(k, 0) for fp in fps) for k in sorted({k for fp in fps for k in fp.planned_probes})},
        tokenizer_baseline=_top(v for s in sources if (v := _top(
            fp.tokenizer_baseline for fp in s if fp.probe_hashes.get("base:baseline") == base and fp.tokenizer_baseline is not None))
            is not None),
        tokenizer_deltas=agreed("tok", "tokenizer_deltas"), template=agreed("tpl", "template"),
        samples=texts, logprobs=logprobs, behavior=behavior,
        numbers={pid: max((row for _, row in rows), key=len) for pid, rows in number_runs.items()},
        number_runs=number_runs,
        latency=LatencyStats(tps_source="usage" if usage else None, tps=[v for fp in usage for v in fp.latency.tps],
                             ttft_ms=[v for fp in usage for v in fp.latency.ttft_ms],
                             total_ms=[v for fp in usage for v in fp.latency.total_ms]),
    )


# --- сравнение со сводным отпечатком --------------------------------------

def corrected(th: Thresholds, tests: int) -> Thresholds:
    """Поправка Бонферрони: при многих парах порог 0,01 сработал бы у кого-нибудь случайно."""
    n = max(1, tests)
    # Не строже предела, достижимого на numbers_same_prompts промптах: иначе снимки выпали бы из сравнения.
    alpha = min(th.numbers_alpha, max(th.numbers_alpha / n, 1.02 / 2 ** (th.numbers_same_prompts - 1)))
    return th.model_copy(update={
        "numbers_alpha": alpha,
        # При k промптах наименьшее p равно 1 / 2^(k-1).
        "numbers_min_prompts": max(th.numbers_min_prompts, math.floor(math.log2(1 / alpha)) + 2),
        "mmd_alpha": th.mmd_alpha / n,
        "mmd_permutations": max(th.mmd_permutations, math.ceil(2 * n / th.mmd_alpha)),
    })


def evidence(c: Fingerprint, r: Fingerprint, th: Thresholds) -> dict[str, list[str]]:
    """Раскладывает проверки: что говорит о модели, что — об обслуживании, что подтверждает сходство."""
    rep = compare(c, r, th, np.random.default_rng(0))
    checks = {x.name: x for x in rep.checks}
    out: dict[str, list[str]] = {"model": [], "serving": [], "same": []}
    for name in ("logprobs", "mmd", "numbers"):
        bad = "warn" if name == "numbers" else "fail"
        if checks[name].status == bad:
            out["model"].append(name)
        elif checks[name].status == "pass":
            out["same"].append(name)
    tok = checks["tokenizer"]
    if tok.status == "fail":
        # Одна проба расходится и у одной модели: за общим адресом бывают узлы с разными версиями движка.
        own = {m["probe"] for m in tok.metrics["mismatches"]} - SERVER_DEPENDENT
        out["model" if len(own) >= MIN_TOKENIZER_DIFF else "serving"].append("tokenizer")
    elif tok.status == "warn":
        out["serving"].append("overhead")
    if checks["template"].metrics.get("mismatches"):
        out["serving"].append("template")
    out["details"] = [f"{x.name}: {x.detail}" for x in rep.checks
                      if x.name in ("tokenizer", "template", "logprobs", "mmd", "numbers") and x.status in ("fail", "warn")]
    return out


def across_modes(a: Fingerprint, b: Fingerprint) -> dict[str, Any] | None:
    """Что известно о снимках, в одном из которых модель рассуждала, а в другом нет. None — поведение одинаковое."""
    modes = [conditions.state(fp) for fp in (a, b)]
    if conditions.UNKNOWN in modes or modes[0] == modes[1]:
        return None
    out: dict[str, Any] = {"mode": modes[0], "other_mode": modes[1]}
    ids = sorted(a.tokenizer_deltas.keys() & b.tokenizer_deltas.keys()) if a.suite_sha256 == b.suite_sha256 else []
    if ids:
        out |= {"tokenizer_total": len(ids), "tokenizer_different": [i for i in ids if a.tokenizer_deltas[i] != b.tokenizer_deltas[i]]}
        if a.tokenizer_baseline is not None and b.tokenizer_baseline is not None:
            out["extra_tokens"] = a.tokenizer_baseline - b.tokenizer_baseline
    return out


def _latest(runs: Iterable[Run]) -> Fingerprint | None:
    return max((r.fp for r in runs), key=lambda f: (f.created_at, f.id), default=None)


def _modes(x: dict[str, Any]) -> str:
    return conditions.difference(x["mode"], x["other_mode"])


def _across_lines(x: dict[str, Any], indent: str) -> list[str]:
    lines = []
    if total := x.get("tokenizer_total"):
        lost = x["tokenizer_different"]
        text = f"{indent}без учёта режима: токенизатор сходится в {total - len(lost)} из {total} проб"
        if lost:
            text += f" (кроме {', '.join(lost)})"
        if abs(x.get("extra_tokens", 0)) > MODE_TOKENS:
            text += f"; каждый запрос {'длиннее' if x['extra_tokens'] > 0 else 'короче'} на {abs(x['extra_tokens'])} токенов"
        lines.append(text)
    lines.append(f"{indent}для точного сравнения снимите доверенную модель в обоих режимах: collect … --thinking both")
    return lines


def relation(e: dict[str, list[str]]) -> str:
    return "differ" if e["model"] else "agree" if e["same"] else "unknown"


# --- построение эталона ---------------------------------------------------

@dataclass
class Reference:
    name: str
    kind: str
    sources: list[tuple[str, str]] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)
    pooled: Pooled | None = None
    excluded: dict[str, str] = field(default_factory=dict)  # id прогона → причина
    conflict: list[str] = field(default_factory=list)
    pairs: list[dict[str, Any]] = field(default_factory=list)

    def facing(self, other: Fingerprint, without: tuple[str, str] | None = None) -> Pooled | None:
        """Эталон для сравнения с other: прогоны, снятые в тех же условиях, если они есть.

        without — участник, которого надо убрать: иначе он сравнивался бы сам с собой.
        """
        rest = _by_source(r for r in self.runs if r.source != without)
        return pool(list(rest.values()), self.name, self.kind == "trusted", like=other) if rest else None


def _by_source(runs: Iterable[Run]) -> dict[tuple[str, str], list[Fingerprint]]:
    out: dict[tuple[str, str], list[Fingerprint]] = {}
    for r in sorted(runs, key=lambda r: (r.fp.created_at, r.fp.id)):
        out.setdefault(r.source, []).append(r.fp)
    return dict(sorted(out.items()))


def _unusable(fp: Fingerprint) -> str | None:
    if not (fp.samples or fp.logprobs) and len(fp.numbers) < Thresholds().numbers_min_prompts:
        return f"мало ответов: чисел {len(fp.numbers)}, остальные пробы не сняты"
    if fp.samples and integrity.inspect(fp.samples)["damaged"]:
        return "ответы испорчены"
    return None


def build(runs: list[Run], th: Thresholds | None = None) -> Reference:
    """Эталон одной канонической модели."""
    th = th or Thresholds()
    name = runs[0].canonical
    excluded = {r.fp.id: why for r in runs if (why := r.unusable)}
    usable = [r for r in runs if r.fp.id not in excluded]
    trusted = [r for r in usable if r.trusted]
    chosen = trusted or usable
    grouped = _by_source(chosen)
    if not grouped:
        return Reference(name, "none", excluded=excluded)

    keys = list(grouped)
    pooled = [pool([grouped[k]], name) for k in keys]
    strict = corrected(th, math.comb(len(keys), 2))
    pairs, linked, known = [], set(), set()
    for i, j in combinations(range(len(keys)), 2):
        e = evidence(pooled[i], pooled[j], strict)
        rel = relation(e)
        pairs.append({"left": keys[i], "right": keys[j], "relation": rel, **e})
        if rel != "unknown":
            known |= {i, j}
        if rel == "agree":
            linked.add((i, j))

    def finish(kind: str, members: Iterable[int], conflict: Iterable[int] = ()) -> Reference:
        members = sorted(members)
        kept = {keys[n]: grouped[keys[n]] for n in members}
        ids = {fp.id for v in kept.values() for fp in v}
        return Reference(name, kind, list(kept), [r for r in chosen if r.fp.id in ids],
                         pool(list(kept.values()), name, kind == "trusted") if kept else None,
                         excluded, [" / ".join(keys[n]) for n in conflict], pairs)

    everyone = list(range(len(keys)))
    if len(keys) == 1:
        return finish("trusted" if trusted else "provisional", everyone)
    if trusted:
        # Расхождение доверенных источников не усредняется: среднее не походило бы ни на один из них.
        differ = {(p["left"], p["right"]) for p in pairs if p["relation"] == "differ"}
        close = {(i, j) for i, j in combinations(everyone, 2) if (keys[i], keys[j]) not in differ}
        best = max(_cliques(everyone, close), key=lambda g: (len(g), sum(len(grouped[keys[n]]) for n in g)))
        return finish("trusted", best, set(everyone) - set(best))
    voters = [n for n in everyone if n in known]
    if not voters:  # общих проб нет: эталоном временно служит источник, о котором известно больше всего
        best = max(everyone, key=lambda n: (len(pooled[n].probe_hashes), -n))
        return finish("provisional", [best])
    groups = _cliques(voters, linked)
    tied = [set(g) for g in groups if len(g) == len(groups[0])]
    core = set.intersection(*tied)
    hosts = {keys[n][0] for n in core}
    if len(core) * 2 > len(voters) and len(hosts) >= MIN_PROVIDERS:
        return finish("consensus", core)
    if len(core) == len(voters):
        return finish("provisional", core)
    return finish("none", [])


def outliers(runs: list[Run], th: Thresholds | None = None) -> list[dict[str, Any]]:
    """Доверенные прогоны одной модели, не похожие на прежние доверенные, и те, что проверить не удалось.

    Прогоны проверяются по порядку, и непохожий в основу для следующих не входит: иначе одна ошибка бросила бы тень
    на все остальные. Из эталона они не исключаются: отличие бывает случайным или означает новую сборку.
    """
    trusted = sorted((r for r in runs if r.trusted), key=lambda r: (r.fp.created_at, r.fp.id))
    strict = corrected(th or Thresholds(), len(trusted) - 1)
    accepted: list[Run] = []
    out = []
    for r in trusted:
        item = {"run": r.fp.id, "provider": r.provider, "alias": r.source[1], "variant": r.variant, "signals": [],
                "compared_with": len(accepted), "builds": sorted({a.variant for a in accepted})}
        if why := r.unusable:
            out.append(item | {"status": "unusable", "reason": why})
            continue
        if accepted:
            base = pool(list(_by_source(accepted).values()), r.canonical, True, like=r.fp)
            e = evidence(pool([[r.fp]], r.canonical, like=base), base, strict)
            if e["model"]:
                out.append(item | {"status": "differs", "signals": e["model"]})
                continue
            if not e["same"]:  # первый прогон в новых условиях: следующие такие сравнятся уже с ним
                out.append(item | {"status": "unchecked", "across": across_modes(r.fp, _latest(accepted))})
        accepted.append(r)
    return out


def describe_outlier(o: dict[str, Any]) -> str:
    if o["status"] == "unusable":
        return f"доверенный прогон {o['run']} в эталон не вошёл: {o['reason']}"
    if o["status"] == "unchecked" and o["across"]:
        return (f"доверенный прогон {o['run']} — первый в этом режиме ({_modes(o['across'])}), сверить его не с чем; "
                "следующие такие сравнятся с ним")
    if o["status"] == "unchecked":
        return (f"доверенный прогон {o['run']} не с чем сверить: с прежними доверенными прогонами ({o['compared_with']}) "
                "мало общих проб или условия сбора другие")
    text = (f"доверенный прогон {o['run']} не похож на прежние доверенные прогоны этой модели "
            f"({o['compared_with']}): различаются {_names(o['signals'])}")
    if o["variant"] not in o["builds"]:
        text += f"; сборки разные: {o['variant'] or 'не указана'} и {', '.join(b or 'не указана' for b in o['builds'])}"
    return text


# --- параметры эталона для таблицы и отчёта --------------------------------

def _spread(values: list[float], digits: int = 4) -> dict[str, float] | None:
    return {"median": round(median(values), digits), "min": round(min(values), digits),
            "max": round(max(values), digits), "n": len(values)} if values else None


def parameters(ref: Reference) -> dict[str, Any]:
    """Читаемые параметры эталона. Разброс между прогонами показывает, насколько эталон точен."""
    p = ref.pooled
    if p is None:
        return {}
    fps = [r.fp for r in ref.runs]
    noise: dict[str, list[float]] = {}
    for a, b in combinations(fps, 2):
        for key, value in (fingerprint_distance(a, b) or (0, {}))[1].items():
            noise.setdefault(key, []).append(value)
        ids = [i for i in _common(a, b, "num") if i in a.numbers and i in b.numbers]
        if len(ids) >= Thresholds().numbers_min_prompts:
            noise.setdefault("numbers", []).append(
                numbers.compare({i: a.numbers[i] for i in ids}, {i: b.numbers[i] for i in ids})["separation"])
    speed = [s for fp in fps if (s := summary.of(fp)["speed"]).get("effective_tps")]
    garbage = [d["flagged"] / d["total"] for fp in fps if fp.samples and (d := integrity.inspect(fp.samples))]
    out: dict[str, Any] = {
        "runs": len(fps), "providers": len({s[0] for s in ref.sources}),
        "probes": {"tok": len(p.tokenizer_deltas), "tpl": len(p.template), "lp": len(p.logprobs),
                   "smp": len(p.samples), "num": len(p.number_runs), "beh": len(p.behavior)},
        "tokenizer_baseline": p.tokenizer_baseline, "tokenizer": p.tokenizer_deltas, "template": p.template,
        "spread": {k: _spread(v) for k, v in sorted(noise.items())},
        "metrics": {k: v for k, v in (
            ("effective_tps", _spread([s["effective_tps"] for s in speed], 1)),
            ("ttft_ms", _spread([s["ttft_ms"] for s in speed], 0)),
            ("garbage_share", _spread(garbage))) if v},
    }
    if p.logprobs:
        out["logprobs_noise"] = round(float(np.quantile([stats.topk_js(a, b)[0] for reps in p.logprobs.values()
                                                         for a, b in combinations(reps, 2)] or [0.0], 0.9)), 6)
    if p.number_runs:
        freq = np.zeros(numbers.HIGH + 1)
        for rows in p.number_runs.values():
            for w, row in rows:
                freq += w * np.bincount(row, minlength=numbers.HIGH + 1) / len(row)
        freq /= freq.sum()
        out["favourite_numbers"] = {str(n): round(float(freq[n]), 4) for n in np.argsort(-freq, kind="stable")[:FAVOURITES]}
    return out


# --- оценка пар «провайдер + модель» ---------------------------------------

def _serving(runs: list[Run]) -> list[dict[str, Any]]:
    """Замечания сводок пары: код, текст последнего прогона и число прогонов, где замечание есть."""
    found: dict[str, dict[str, Any]] = {}
    for r in runs:
        for f in summary.of(r.fp)["findings"]:
            if f["level"] in ("alert", "warn") and f["code"] not in ("renamed_model", "errors"):
                seen = found.setdefault(f["code"], {"code": f["code"], "runs": 0})
                seen["runs"] += 1
                seen["text"] = f["text"]
    return list(found.values())


def assess(ref: Reference, runs: list[Run], th: Thresholds | None = None) -> dict[str, Any]:
    """Пара «провайдер + та же модель» против эталона: отличается модель или провайдер."""
    runs = sorted(runs, key=lambda r: (r.fp.created_at, r.fp.id))
    source = runs[0].source
    serving = _serving(runs[-MAX_RUNS:])
    total = len(runs)
    runs = [r for r in runs if not r.unusable] or runs  # негодный прогон виден в замечаниях, но о модели не говорит
    out: dict[str, Any] = {"provider": source[0], "alias": source[1], "variant": runs[0].variant, "runs": total,
                           "in_reference": source in ref.sources, "problems": serving}
    mine = pool([[r.fp for r in runs]], ref.name, like=ref.pooled)
    base = ref.facing(mine, source if any(r in ref.runs for r in runs) else None)
    if base is None:
        split = any(p["relation"] == "differ" for p in ref.pairs)
        return out | {"verdict": "self" if ref.pooled else "split" if split else "unknown", "evidence": {"model": [], "serving": [], "same": []}, "details": []}
    e = evidence(mine, base, th or Thresholds())
    details = e.pop("details")
    confounded = e["serving"] or [p["code"] for p in serving if p["code"] in CONFOUNDERS]
    # Другой токенизатор системным сообщением не объясняется.
    if e["model"]:
        verdict = "differs" if ref.kind == "provisional" else \
            "unclear" if confounded and "tokenizer" not in e["model"] else "model"
    elif not e["same"]:
        verdict = "unknown"
        if across := across_modes(_latest(runs), _latest(r for r in ref.runs if r.source != source or r.trusted) or base):
            out["across"] = across
    else:
        verdict = "serving" if confounded or serving else "match"
    return out | {"verdict": verdict, "evidence": e, "details": details}


def rank(mine: Fingerprint, others: Iterable[list[Run]], canonical: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Все остальные пары по убыванию сходства с mine: снятые в тех же условиях и, отдельно, грубые оценки по остальным."""
    exact, roughly = [], []
    for rows in others:
        other = pool([[r.fp for r in rows]], rows[0].canonical, like=mine)
        like = likeness.likeness(mine, other) or likeness.rough(mine, other)
        if like:
            item = {"provider": rows[0].provider, "alias": rows[0].source[1], "canonical": rows[0].canonical, "variant": rows[0].variant,
                    "runs": len(rows), "trusted": any(r.trusted for r in rows), "same_model": rows[0].canonical == canonical,
                    "state": rows[-1].state}
            (roughly if like["rough"] else exact).append(item | like)
    for rows in (exact, roughly):  # сверенные только по токенизатору — в конце
        rows.sort(key=lambda x: (not x["signals"], -x["index"], not x["same_model"], x["alias"], x["provider"]))
    # Пара, снятая и в тех же условиях, и в других, оценивается по точному сравнению.
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for x in roughly:
        best.setdefault((x["provider"], x["alias"]), x)
    done = {(x["provider"], x["alias"]) for x in exact}
    return exact, [x for k, x in best.items() if k not in done]


def _sets(runs: Iterable[Run]) -> list[list[Run]]:
    """Прогоны по парам «провайдер + модель» и поведению: рассуждения и прямые ответы не смешиваются."""
    out: dict[tuple[str, ...], list[Run]] = {}
    for r in sorted(runs, key=lambda r: (r.fp.created_at, r.fp.id)):
        out.setdefault((*r.source, r.canonical, r.state), []).append(r)
    return list(out.values())


def _past(current: Run, runs: list[Run]) -> tuple[dict[str, Any] | None, Pooled, Pooled, int] | None:
    """Прогон против прежних прогонов той же пары: сходство, оба отпечатка и число прежних прогонов."""
    same = [r for r in runs if r.fp.id != current.fp.id and not r.unusable and (r.source, r.canonical) == (current.source, current.canonical)]
    if not same:
        return None
    base = pool([[r.fp for r in same]], current.canonical, like=current.fp)
    mine = pool([[current.fp]], current.canonical, like=base)
    return likeness.likeness(mine, base) or likeness.rough(mine, base), mine, base, len(same)


def judge(mine: list[Run], runs: list[Run]) -> dict[str, Any]:
    """Подтверждается ли заявленное имя: на что похожа пара и насколько.

    mine — прогоны одной пары. Из остальных исключаются её же недоверенные прогоны: провайдер не подтверждает сам себя.
    """
    source, canonical = mine[0].source, mine[0].canonical
    ids = {r.fp.id for r in mine}
    others = _sets(r for r in runs if r.fp.id not in ids and not r.unusable
                   and (r.trusted or (r.source, r.canonical) != (source, canonical)))
    best: dict[str, Any] | None = None
    weight: tuple[bool, ...] = ()
    # Пара могла быть снята в разных режимах; важнее тот, в котором есть с чем сверить заявленное имя.
    for rows in reversed(_sets(r for r in mine if not r.unusable) or _sets(mine)):
        fp = pool([[r.fp for r in rows]], canonical)
        exact, roughly = rank(fp, others, canonical)
        own = [x for x in exact + roughly if x["same_model"]]
        # Заявленное имя проверяется в одинаковых условиях, если это возможно, и лучше по доверенному прогону.
        claimed = max(own, key=lambda x: (not x["rough"], x["trusted"], x["index"]), default=None)
        found = {"ranking": exact, "rough": roughly, "claimed": claimed, "state": rows[-1].state,
                 "models": len({x["canonical"] for x in exact if not x["same_model"]})}
        score = (bool(claimed and not claimed["rough"]), bool(claimed), bool(exact), bool(roughly))
        if best is None or score > weight:
            best, weight = found, score
    usable = [r for r in mine if not r.unusable]
    past = _past(max(usable, key=lambda r: (r.fp.created_at, r.fp.id)), runs) if usable else None
    best["own"] = None
    if past and past[0] and not past[0]["rough"]:
        best["own"] = past[0] | {"provider": mine[0].provider, "alias": source[1], "runs": past[3]}
    stable = best["own"] and best["own"]["band"] in ("repeat", "sibling")
    level, text = _conclude(best, alone=bool(stable))
    newest = max((r.fp for r in mine), key=lambda f: (len(f.tokenizer_deltas), f.created_at))
    best["name_check"] = check = _name_check(newest, canonical)
    if check and not check["matches"]:
        level, text = "warn", f"{check['text']}; {text}" if level == "warn" else f"противоречит заявленному: {check['text']}; {text}"
    elif check and level == "info" and best["claimed"] is None:
        level, text = "likely", f"семейство соответствует имени: {check['text']}; {text}"
    if stable and best["claimed"] is None and level != "warn":
        text = f"та же модель, что в прошлых прогонах этой пары, сходство {best['own']['index']} из 100; {text}"
    return best | {"level": level, "conclusion": text}


def _name_check(fp: Fingerprint, canonical: str) -> dict[str, Any] | None:
    """Сверка имени со встроенными таблицами токенизаторов и шаблонов: работает и с пустой базой."""
    if mismatch := template.name_mismatch(fp):
        return {"matches": False, "text": mismatch}
    if (found := family.claim_check(fp, canonical)) is None:
        return None
    matches, text = found
    if matches and (claimed := template.claimed_template(canonical)) and claimed in template.template_names(fp):
        text += f", шаблон чата {claimed}"
    return {"matches": matches, "text": text}


def _conclude(r: dict[str, Any], alone: bool = False) -> tuple[str, str]:
    """Вывод о заявленном имени. Уровни: ok — подтверждается, likely — не противоречит, но сверено грубо,
    info — сказать нельзя, warn — противоречие. alone — пара повторяет саму себя, а других источников модели может не быть."""
    claimed = r["claimed"]
    top = next((x for x in r["ranking"] if not x["same_model"]), None)
    near = top if top and top["band"] in ("repeat", "sibling") else None  # на неё действительно похоже
    hint = next((x for x in r["rough"] if not x["same_model"]), None)

    def name(x: dict[str, Any]) -> str:
        return f"{x['canonical']} ({x['provider']}), сходство {'≈' if x['rough'] else ''}{x['index']} из 100"

    if claimed is None:
        kin = max((x for x in r["ranking"] + r["rough"] if x["kin"]), key=lambda x: (bool(x["signals"]), x["index"]), default=None)
        if near:
            return "info", f"заявленную модель сверить не с чем; больше всего похожа на {name(near)}"
        if kin:
            same = kin["tokenizer_total"] - kin["tokenizer_different"]
            return "info", (f"этой модели у других провайдеров в базе нет; родственная — {name(kin)}, "
                            f"токенизатор совпал в {same} из {kin['tokenizer_total']} проб")
        if hint and hint["band"] == "family":
            return "info", f"заявленную модель сверить не с чем; семейство, похоже, как у {name(hint)}"
        if alone:
            return "info", "независимо подтвердить нечем: ни другого провайдера этой модели, ни родственных моделей в базе нет"
        if top or hint:
            closest = max(filter(None, (top, hint)), key=lambda x: x["index"])
            return "info", f"в базе нет ни этой модели у других провайдеров, ни родственных; ближайшая из чужих — {name(closest)}"
        return "info", "сверить не с чем: в базе нет снимков с общими пробами"
    whose = "эталоном" if claimed["trusted"] else f"этой моделью у {claimed['provider']}"
    if claimed["rough"]:
        return _conclude_roughly(claimed, near, whose, name, hint, r["state"])
    score = f"сходство {claimed['index']} из 100"
    if set(claimed["signals"]) == {"numbers"}:
        score += " (только по любимым числам)"
    rival = top if top and top["index"] > claimed["index"] + RIVAL_MARGIN else None
    if claimed["band"] in ("repeat", "sibling"):
        text = f"похоже на заявленную модель, {score} с {whose}"
        if rival:
            return "info", f"{text}, но ещё ближе {name(rival)}"
        if near:
            text += f"; от {near['canonical']} ({near['index']}) этим методом не отделить"
        return "ok", text
    if rival and near:
        return "warn", f"противоречит заявленному: {score} с {whose}, зато похожа на {name(rival)}"
    if claimed["band"] == "relative":
        return "warn", f"похожа на родственную модель, а не на заявленную: {score} с {whose}"
    if not claimed["trusted"]:  # два провайдера расходятся, и кто из них прав, неизвестно
        return "warn", f"расходится с {whose}: {score}; какая из двух настоящая, без доверенного прогона не видно"
    return "warn", f"противоречит заявленному: {score} с {whose}; похожей модели в базе нет"


def _conclude_roughly(claimed: dict[str, Any], near: dict[str, Any] | None, whose: str, name: Callable[[dict[str, Any]], str],
                      hint: dict[str, Any] | None, state: str) -> tuple[str, str]:
    """Заявленная модель есть только в другом режиме: семейство проверить можно, точную модель нет."""
    score = f"сходство ≈{claimed['index']} из 100 с {whose}"
    if claimed["signals"]:
        why = conditions.difference(state, claimed["state"])
    else:
        why = "ответов для сравнения нет, сверен только токенизатор"
    if claimed["band"] == "other":
        text = f"противоречит заявленному: другое семейство, {score}"
        return "warn", f"{text}; похожа на {name(near)}" if near else text
    if near:
        return "info", f"похожа на {name(near)}; заявленную сверить можно только грубо, {score} ({why})"
    if claimed["band"] in ("unsure", "kin"):
        return "info", f"неясно, та ли модель: {score} ({why})"
    text = f"заявленному не противоречит: семейство то же, {score} ({why})"
    if hint and hint["band"] == "family" and claimed["signals"]:
        text += f"; от {hint['canonical']} (≈{hint['index']}) так не отличить"
    return "likely", text


# --- журнал и отчёт ---------------------------------------------------------

def load(store: ObservationStore, canonical: str | None = None) -> list[Run]:
    return [Run(r["fp"], r["provider"], r["alias"], r["canonical"], r["variant"] or "", bool(r["trusted"]))
            for r in store.model_runs(canonical)]


def _pairs(ref: Reference, runs: list[Run], th: Thresholds | None) -> list[dict[str, Any]]:
    """Оценки всех пар одной модели. Прогоны, вошедшие в доверенный эталон, сами не оцениваются."""
    grouped: dict[tuple[str, str], list[Run]] = {}
    for r in runs:
        if not (ref.kind == "trusted" and r in ref.runs):
            grouped.setdefault(r.source, []).append(r)
    strict = corrected(th or Thresholds(), len(grouped))
    return [assess(ref, v, strict) for _, v in sorted(grouped.items())]


def refresh(store: ObservationStore, canonical: str | None, th: Thresholds | None = None) -> bool:
    """Пересчитывает эталон модели, если изменился состав прогонов или доверие к ним."""
    if not canonical:
        return False
    inputs = store.reference_inputs(canonical)
    runs = load(store, canonical)
    if not runs:
        return False
    ref = build(runs, th)
    digest = hashlib.sha256(repr((METHOD, inputs)).encode()).hexdigest()
    try:
        return store.save_reference(canonical, inputs, ref.kind, digest, sorted(r.fp.id for r in ref.runs),
                                    len({s[0] for s in ref.sources}), parameters(ref), _pairs(ref, runs, th))
    except StaleReference:
        # Пока шёл расчёт, соседний процесс изменил состав. Он пересчитает эталон после своей записи, повтор здесь лишний.
        return False


def trust_warnings(store: ObservationStore, canonical: str | None, run_ids: Iterable[str] | None = None) -> list[str]:
    """Предупреждения о непохожих доверенных прогонах: только о run_ids либо обо всех прогонах модели."""
    runs = load(store, canonical) if canonical else []
    wanted = None if run_ids is None else set(run_ids)
    if wanted is not None and not any(r.trusted and r.fp.id in wanted for r in runs):
        return []
    return [f"{canonical}: {describe_outlier(o)}" + ("" if o["status"] == "unusable" or o.get("across") else
            f". Проверьте, та ли модель отвечала; снять доверие: library trust {o['run']} --off")
            for o in outliers(runs) if wanted is None or o["run"] in wanted]


def run_report(runs: list[Run], run_id: str, th: Thresholds | None = None) -> dict[str, Any]:
    """Один прогон против всего накопленного: на что похож, подтверждается ли имя, изменилась ли пара."""
    th = th or Thresholds()
    current = next(r for r in runs if r.fp.id == run_id)
    past = [r for r in runs if r.fp.id != run_id and not r.unusable]
    out: dict[str, Any] = {"run": run_id, "model": current.canonical, "provider": current.provider, "alias": current.source[1],
                           "variant": current.variant, "unusable": current.unusable, "mixed": conditions.mixed(current.fp)} | judge([current], runs)
    if current.unusable:
        out["level"], out["conclusion"] = "warn", f"снимок ненадёжен ({current.unusable}); {out['conclusion']}"

    before: dict[str, Any] = {"runs": 0, "like": None, "serving": []}
    if earlier := _past(current, runs):
        like, mine, base, count = earlier
        before = {"runs": count, "like": like, "serving": evidence(mine, base, th)["serving"]}
    out["before"] = before
    if before["like"] and before["like"]["band"] in ("relative", "other"):
        out["level"] = "warn"
        out["conclusion"] += f"; модель могла смениться: сходство с прошлыми прогонами пары {before['like']['index']} из 100"

    # Что именно отличается от заявленной модели: сверка тестами, а не шкалой.
    out["difference"] = None
    rivals = [r for r in past if r.canonical == current.canonical and (r.trusted or r.source != current.source)]
    if rivals:
        check = assess(build(rivals, th), [current], th)
        out["difference"] = check["evidence"] | {"across": check.get("across")}
    return out


def run_reports(path: str | Path, run_ids: list[str], th: Thresholds | None = None, *,
                warn: Callable[[str], None]) -> dict[str, dict[str, Any]]:
    """Отчёты о только что записанных прогонах. Прогоны уже сохранены, поэтому ошибка здесь — лишь предупреждение."""
    if not run_ids:
        return {}
    try:
        with ObservationStore(path, warn=warn) as store:
            runs = load(store)
        known = {r.fp.id for r in runs}
        return {i: run_report(runs, i, th) for i in run_ids if i in known}
    except Exception as e:
        warn(f"отчёт о сходстве не построен: {e if isinstance(e, StorageError) else f'{type(e).__name__}: {e}'}")
        return {}


def report(runs: list[Run], canonical: str, th: Thresholds | None = None) -> dict[str, Any]:
    """Выводы по модели: её провайдеры против эталона и похожие на неё модели под другими именами."""
    own = [r for r in runs if r.canonical == canonical]
    ref = build(own, th)
    others: dict[tuple[str, str], list[Run]] = {}
    for r in runs:
        if r.canonical != canonical:
            others.setdefault(r.source, []).append(r)
    pairs = _pairs(ref, own, th)
    # Замечание, которое есть и у других моделей провайдера, относится скорее к нему, чем к модели.
    codes: dict[str, list[set[str]]] = {}
    for (provider, _), rows in others.items():
        codes.setdefault(provider, []).append({p["code"] for p in _serving(rows[-MAX_RUNS:])})
    for pair in pairs:
        elsewhere = codes.get(pair["provider"], [])
        for problem in pair["problems"]:
            problem["other_models"] = sum(problem["code"] in c for c in elsewhere)
            problem["other_models_checked"] = len(elsewhere)
    groups: dict[tuple[str, str], list[Run]] = {}
    for run in own:
        groups.setdefault(run.source, []).append(run)
    for pair in pairs:
        mine = [run for run in groups[(pair["provider"], pair["alias"])] if not (ref.kind == "trusted" and run in ref.runs)]
        pair["judgement"] = judge(mine, runs)
    similar, seen = [], set()
    for rows in reversed(_sets(ref.runs)):  # эталон мог быть снят в нескольких режимах
        for x in rank(pool([[run.fp for run in rows]], canonical), _sets(run for run in runs if run.canonical != canonical and not run.unusable),
                      canonical)[0]:
            if (x["provider"], x["alias"]) not in seen:
                seen.add((x["provider"], x["alias"]))
                similar.append(x)
    similar.sort(key=lambda x: (-x["index"], x["alias"]))
    return {"model": canonical, "reference": {
        "kind": ref.kind, "text": KIND_TEXT[ref.kind], "trusted": ref.kind == "trusted",
        "sources": [{"provider": p, "alias": a, "variant": next(r.variant for r in ref.runs if r.source == (p, a))}
                    for p, a in ref.sources], "runs": [r.fp.id for r in ref.runs],
        "excluded": ref.excluded, "conflict": ref.conflict, "outliers": outliers(own, th), "parameters": parameters(ref),
        "pairs": [{k: p[k] for k in ("left", "right", "relation", "model", "serving", "same")} for p in ref.pairs]},
        "providers": pairs, "similar": similar, "not_comparable": len(others) - len(similar)}


RUN_ICONS = {"ok": "✅", "likely": "🟡", "info": "❔", "warn": "❗"}
SIGNALS = {"logprobs": "вероятности токенов", "mmd": "тексты ответов", "numbers": "любимые числа", "tokenizer": "токенизатор",
           "template": "шаблон чата", "overhead": "лишние токены в запросе", "samples": "тексты", "behavior": "стиль"}
def _names(codes: list[str]) -> str:
    return ", ".join(SIGNALS.get(c, c) for c in codes)


def _item(x: dict[str, Any]) -> str:
    """Строка списка сходства: индекс, кто это и чем измерено."""
    notes = [t for t, on in (("заявленная модель", x.get("same_model")), ("доверенный", x.get("trusted"))) if on] or \
        ([f"эта же пара, прошлых прогонов {x['runs']}"] if "same_model" not in x else [])
    signals = [f"{SIGNALS[k]} {v:.3f}" for k, v in x["signals"].items()]
    if x["rough"] and x["tokenizer_total"]:
        signals.append(f"токенизатор сходится в {x['tokenizer_total'] - x['tokenizer_different']} из {x['tokenizer_total']} проб")
    elif x["tokenizer_different"] >= MIN_TOKENIZER_DIFF:
        signals.append(f"токенизатор разошёлся в {x['tokenizer_different']} из {x['tokenizer_total']} проб")
    note = f" [{', '.join(notes)}]" if notes else ""
    return (f"{('≈' if x['rough'] else '') + str(x['index']):>4}  {x['provider']} / {x['alias']}{note} — "
            f"{likeness.BAND_TEXT['kin' if x['kin'] and x['band'] == 'other' else x['band']]} ({', '.join(signals)})")


def _own_shown(j: dict[str, Any]) -> bool:
    """Прошлые прогоны пары попадают в список, если их там ещё нет: доверенная пара сверяется с собой и так."""
    return bool(j["own"]) and not any((x["provider"], x["alias"]) == (j["own"]["provider"], j["own"]["alias"]) for x in j["ranking"])


def _judgement(j: dict[str, Any], top: int, indent: str) -> list[str]:
    lines = []
    everyone = sorted(j["ranking"] + j["rough"], key=lambda x: (not x["signals"], -x["index"]))
    # Чужие модели ничего не объясняют: если есть родственные, показываются они, иначе одна ближайшая.
    shown = [x for x in everyone if x["kin"] or x["band"] != "other"][:top] or everyone[:1]
    if j["claimed"] and j["claimed"] not in shown:  # заявленная модель видна всегда
        shown.append(j["claimed"])
    if _own_shown(j):
        shown.insert(0, j["own"])
    if shown:
        lines.append(f"{indent}на что похожа:" if any(x["kin"] or x["band"] != "other" for x in shown) else f"{indent}похожих нет, ближайшая:")
        lines += [f"{indent}  {_item(x)}" for x in shown]
        if j["ranking"] and not j["models"]:
            lines.append(f"{indent}  других моделей в тех же условиях в базе нет: сравнить, что ближе, можно только грубо")
    return lines


def render(r: dict[str, Any], top: int = 5) -> str:
    ref = r["reference"]
    lines = [f"модель: {r['model']}", f"эталон: {ref['text']}"]
    if ref["sources"]:
        lines.append(f"  прогонов {len(ref['runs'])}, источники: "
                     + ", ".join(f"{s['provider']} / {s['alias']}" for s in ref["sources"]))
    builds = {s["variant"] for s in ref["sources"]}
    if ref["conflict"]:
        lines.append(f"  ❗ доверенные источники расходятся, в эталон не вошли: {', '.join(ref['conflict'])}")
    lines += [f"  ❗ {describe_outlier(o)}" for o in ref["outliers"] if o["status"] == "differs"]
    # Негодные прогоны перечислены ниже вместе с остальными.
    if unchecked := [o["run"] for o in ref["outliers"] if o["status"] == "unchecked"]:
        lines.append(f"  доверенные прогоны, которые не с чем было сверить ({len(unchecked)}): {', '.join(unchecked)}")
    if spread := ref["parameters"].get("spread"):
        lines.append("  разброс между прогонами: " + ", ".join(f"{SIGNALS.get(k, k)} {v['median']:.3f} (до {v['max']:.3f})"
                                                               for k, v in spread.items()))
    lines += [f"  не использован {run_id}: {why}" for run_id, why in ref["excluded"].items()]
    if ref["kind"] == "none" and ref["pairs"]:
        lines.append("  источники расходятся между собой:")
        lines += [f"    {' / '.join(p['left'])} ≠ {' / '.join(p['right'])}: {_names(p['model'])}"
                  for p in ref["pairs"] if p["relation"] == "differ"]
    lines.append("")
    lines.append("провайдеры этой модели:" if r["providers"] else "других прогонов этой модели нет")
    for p in r["providers"]:
        build_name = f", сборка {p['variant']}" if p["variant"] else ""
        j = p["judgement"]
        lines.append(f"  {RUN_ICONS[j['level']]} {p['provider']} / {p['alias']}{build_name}, прогонов {p['runs']}: {j['conclusion']}")
        lines += _judgement(j, 3, "       ")
        e = p["evidence"]
        lines += _facts(e, p["variant"], builds, j, "       ")
        if p.get("across") and (not j["claimed"] or j["claimed"]["rough"]):
            lines += _across_lines(p["across"], "       ")
        for problem in p["problems"]:
            also = (f" [то же у {problem['other_models']} из {problem['other_models_checked']} других моделей провайдера]"
                    if problem.get("other_models") else "")
            lines.append(f"       · {problem['text']} (прогонов: {problem['runs']}){also}")
    if r["similar"]:
        lines += ["", "другие модели по сходству с эталоном:"]
        lines += [f"  {_item(x)}" for x in r["similar"][:top]]
    if r["not_comparable"] and ref["sources"]:
        lines.append(f"не с чем сравнить (другие условия или нет общих проб): {r['not_comparable']}")
    return "\n".join([*lines, "", likeness.LEGEND])


def _facts(e: dict[str, list[str]], variant: str, builds: set[str], j: dict[str, Any], indent: str) -> list[str]:
    """Чем именно пара отличается от эталона, если отличия подтверждены тестами."""
    lines = []
    if e["model"]:
        text = f"{indent}отличия от заявленной модели, которые не объяснить случайностью: {_names(e['model'])}"
        if any(builds) and variant not in builds and j["claimed"] and j["claimed"]["band"] != "other":
            text += f"; эталон снят со сборки {', '.join(sorted(filter(None, builds)))}, дело может быть в ней"
        lines.append(text)
    if e["serving"]:
        lines.append(f"{indent}запрос обрабатывается иначе: {_names(e['serving'])}")
    return lines


def render_run(r: dict[str, Any], top: int = 3) -> str:
    """Короткий отчёт о прогоне: вывод, на что похож, что изменилось."""
    lines = [f"{RUN_ICONS[r['level']]} {r['model']} у {r['provider']}: {r['conclusion']}"]
    lines += _judgement(r, top, "  ")
    b = r["before"]
    if not b["runs"]:
        lines.append("  прошлые прогоны этой пары: нет")
    elif _own_shown(r):
        if b["serving"]:
            lines.append(f"  с прошлых прогонов изменилась обработка запроса: {_names(b['serving'])}")
    elif b["like"]:
        if b["like"]["rough"]:
            b = b | {"like": b["like"] | {"index": f"≈{b['like']['index']}"}}
        what = "сняты в других условиях" if b["like"]["rough"] else {"repeat": "отвечает как раньше", "sibling": "разброс больше обычного для повтора"}.get(
            b["like"]["band"], "отвечает иначе, чем раньше")
        lines.append(f"  прошлые прогоны этой пары ({b['runs']}): сходство {b['like']['index']} из 100, {what}"
                     + (f"; запрос обрабатывается иначе: {_names(b['serving'])}" if b["serving"] else ""))
    else:
        lines.append(f"  прошлые прогоны этой пары ({b['runs']}): сняты в других условиях")
    if r["mixed"] is not None:
        lines.append(f"  модель рассуждала в {r['mixed']:.0%} ответов: в прогоне смешаны два поведения, сходство занижено")
    if d := r["difference"]:
        builds = {x["variant"] for x in r["ranking"] if x["same_model"]}
        lines += _facts(d, r["variant"], builds, r, "  ")
        if d["across"] and (not r["claimed"] or r["claimed"]["rough"]):
            own = r["claimed"] and (r["claimed"]["provider"], r["claimed"]["alias"]) == (r["provider"], r["alias"])
            lines += _across_lines(d["across"], "  ")[:-1 if own else None]  # сама доверенная пара советом не воспользуется
    if r["ranking"] or r["rough"]:
        lines.append(f"  {likeness.LEGEND}")
    return "\n".join(lines)


def render_models(rows: list[dict[str, Any]]) -> str:
    kinds = {"trusted": "доверенный", "consensus": "консенсус", "provisional": "предварительный", "none": "нет"}
    table = [("модель", "эталон", "прогонов", "версий", "имена у провайдеров (прогонов)")]
    for m in rows:
        ref = m["reference"]
        names = ", ".join(f"{a['provider']} / {a['alias']} ({a['runs']}{', доверенных ' + str(a['trusted']) if a['trusted'] else ''})"
                          for a in m["aliases"])
        table.append((m["model"], kinds[ref["kind"]] if ref else "не рассчитан", str(ref["runs_count"]) if ref else "—",
                      str(ref["versions"]) if ref else "—", names))
    widths = [max(len(r[n]) for r in table) for n in range(4)]
    return "\n".join("  ".join([*(c.ljust(w) for c, w in zip(r, widths)), r[4]]) for r in table)
