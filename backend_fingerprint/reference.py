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

from backend_fingerprint import integrity, numbers, stats, summary
from backend_fingerprint.collector import bind_request_context
from backend_fingerprint.compare import Thresholds, _common, compare, fingerprint_distance
from backend_fingerprint.consensus import _cliques
from backend_fingerprint.family import SERVER_DEPENDENT
from backend_fingerprint.fingerprint import BLANK_POLICY, EndpointInfo, Fingerprint, LatencyStats, build_alias
from backend_fingerprint.storage import ObservationStore, StaleReference, StorageError

METHOD = 3             # увеличить, если расчёт изменился: сохранённые эталоны пересчитаются
MIN_PROVIDERS = 3      # меньшее число провайдеров большинства не образует
MAX_RUNS = 5           # последних ответов источника на одну пробу: старые описывают прежнее состояние провайдера
MAX_TEXTS, MAX_REPEATS = 48, 6  # семплов и повторов logprobs на пробу от одного источника
# Наибольшие различия, ещё похожие на повтор той же модели, с запасом: у повторов наблюдались стиль 0,04, вероятности 0,09,
# тексты 0,017. Незначимый тест сам по себе значит лишь, что данных мало.
REPEAT_LIMITS = {"tokenizer": 0.0, "logprobs": 0.15, "samples": 0.025, "behavior": 0.1, "numbers": 0.01}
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


MODE_TEXT = {"off": "выключены", "minimal": "сокращены", "as-is": "не менялись"}
# Условия сбора без своего extra_body: для них известно, что отличается только режим рассуждений.
MODE_CONTEXTS = {bind_request_context({}, {}, mode=m)[1]: m for m in MODE_TEXT}


def across_modes(a: Fingerprint, b: Fingerprint) -> dict[str, Any] | None:
    """Что можно сказать о снимках, снятых в разных режимах рассуждений.

    Ответы зависят от режима и не сравниваются. Число токенов в запросе от него не зависит, поэтому токенизатор
    сверить можно. None — режимы одинаковые или условия различаются чем-то ещё.
    """
    modes = [MODE_CONTEXTS.get(fp.context_sha256) for fp in (a, b)]
    if None in modes or modes[0] == modes[1]:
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
    return f"здесь рассуждения {MODE_TEXT[x['mode']]}, там {MODE_TEXT[x['other_mode']]}"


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
    target = "minimal" if "minimal" in (x["mode"], x["other_mode"]) else "as-is"
    who = "эталон" if x["mode"] == target else "эту пару"
    lines.append(f"{indent}чтобы сравнить ответы, снимите {who} в том же режиме: collect … --thinking {target}")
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


def resemblance(ref: Reference, runs: list[Run], th: Thresholds | None = None) -> dict[str, Any] | None:
    """Пара «провайдер + другая модель»: не та ли это же модель под другим именем. None — сравнить нечего."""
    if ref.pooled is None:
        return None
    other = pool([[r.fp for r in runs]], runs[0].canonical, like=ref.pooled)
    base = ref.facing(other)
    e = evidence(other, base, th or Thresholds())
    if relation(e) == "unknown" and not e["model"]:
        return None
    dist = fingerprint_distance(other, base)
    comps = dict(dist[1]) if dist else {}
    ids = [i for i in _common(other, base, "num") if i in other.numbers and i in base.numbers]
    if len(ids) >= Thresholds().numbers_min_prompts:
        comps["numbers"] = numbers.compare({i: other.number_answer(i) for i in ids},
                                           {i: base.number_answer(i) for i in ids})["separation"]
    beyond = [k for k, v in comps.items() if v > REPEAT_LIMITS[k]]
    agree = relation(e) == "agree"
    return {"provider": runs[0].provider, "alias": runs[0].source[1], "canonical": runs[0].canonical,
            # indistinguishable — все различия не больше обычных для повтора; close — тесты разницы не нашли, но она есть.
            "indistinguishable": agree and not beyond, "close": agree and bool(beyond), "beyond_repeats": beyond,
            "same_signals": e["same"], "different_signals": e["model"],
            "distance": round(dist[0], 4) if dist else None, "components": {k: round(v, 4) for k, v in comps.items()}}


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


def _rank(s: dict[str, Any]) -> tuple[Any, ...]:
    """Сначала неотличимые, затем похожие, затем по расстоянию; снимки из одних чисел — после них, по разделению."""
    return (not s["indistinguishable"], not s["close"], s["distance"] is None,
            s["distance"] if s["distance"] is not None else s["components"].get("numbers", 1.0), s["alias"], s["provider"])


def run_report(runs: list[Run], run_id: str, th: Thresholds | None = None) -> dict[str, Any]:
    """Один прогон против всего накопленного: прошлые прогоны пары, эталон заявленной модели и остальные модели."""
    th = th or Thresholds()
    current = next(r for r in runs if r.fp.id == run_id)
    past = [r for r in runs if r.fp.id != run_id and not r.unusable]
    out: dict[str, Any] = {"run": run_id, "model": current.canonical, "provider": current.provider, "alias": current.source[1],
                           "variant": current.variant, "unusable": current.unusable}

    same_pair = [r for r in past if (r.source, r.canonical) == (current.source, current.canonical)]
    before: dict[str, Any] = {"runs": len(same_pair), "status": "first", "model": [], "serving": [], "same": []}
    if same_pair:
        base = pool([[r.fp for r in same_pair]], current.canonical, like=current.fp)
        e = evidence(pool([[current.fp]], current.canonical, like=base), base, th)
        e.pop("details")
        before |= e | {"status": {"differ": "changed", "agree": "same", "unknown": "unknown"}[relation(e)]}
    out["before"] = before

    # Свои же недоверенные прогоны в эталон не берутся: иначе провайдер подтверждал бы сам себя.
    rivals = [r for r in past if r.canonical == current.canonical and (r.trusted or r.source != current.source)]
    out["claimed"] = None
    if rivals:
        ref = build(rivals, th)
        check = assess(ref, [current], th)
        if check.get("across"):
            out["across"] = check["across"]
        out["claimed"] = {"kind": ref.kind, "verdict": check["verdict"], "evidence": check["evidence"], "runs": len(ref.runs),
                          "sources": [{"provider": p, "alias": a} for p, a in ref.sources],
                          "builds": sorted({r.variant for r in ref.runs})}

    me = Reference(current.canonical, "provisional", [current.source], [current], pool([[current.fp]], current.canonical))
    grouped: dict[tuple[str, str, str], list[Run]] = {}
    for r in past:
        if (r.source, r.canonical) != (current.source, current.canonical):
            grouped.setdefault((*r.source, r.canonical), []).append(r)
    similar = []
    for rows in grouped.values():
        if s := resemblance(me, rows, th):
            similar.append(s | {"same_model": s["canonical"] == current.canonical, "runs": len(rows),
                                "trusted": any(r.trusted for r in rows)})
    out["similar"] = sorted(similar, key=_rank)
    out["not_comparable"] = len(grouped) - len(similar)
    out["level"], out["conclusion"] = _conclude(out)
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


def _conclude(r: dict[str, Any]) -> tuple[str, str]:
    """Один вывод по прогону. Уровни: ok, info — данных мало, warn — стоит проверить."""
    if r["unusable"]:
        return "warn", f"снимок ненадёжен ({r['unusable']}), сходство ниже только для сведения"
    twins = ", ".join(dict.fromkeys(s["canonical"] for s in r["similar"] if s["indistinguishable"] and not s["same_model"]))
    verdict = r["claimed"]["verdict"] if r["claimed"] else None
    if twins and verdict in ("model", "unclear", "differs"):
        return "warn", f"от заявленной модели отличается, а от {twins} не отличить: возможно, отвечает другая модель"
    if twins and verdict in ("match", "serving"):
        return "info", f"не отличить ни от заявленной модели, ни от {twins}: нужны ещё прогоны"
    if twins:
        return "warn", f"не отличить от {twins}, а заявленную модель сверить не с чем"
    close = next((s["canonical"] for s in r["similar"] if s["close"] and not s["same_model"]), None)
    if close and verdict in ("model", "unclear", "differs"):
        return "warn", f"от заявленной модели отличается и больше похожа на {close}"
    if r["before"]["status"] == "changed":
        return "warn", "отвечает иначе, чем в прошлых прогонах этой пары: модель или её сборка могли смениться"
    if verdict in ("model", "unclear", "differs", "serving"):
        return "warn", VERDICT_TEXT[verdict]
    if verdict == "match":
        return "ok", "совпадает с эталоном заявленной модели" if r["claimed"]["kind"] != "provisional" else \
            "совпадает с этой моделью у других провайдеров; эталон пока предварительный"
    if across := r.get("across"):
        start = "отвечает так же, как в прошлых прогонах, но " if r["before"]["status"] == "same" else ""
        return "info", f"{start}с эталоном не сравнивалась: режимы разные, {_modes(across)}"
    if r["before"]["status"] == "same":
        return "ok", "отвечает так же, как в прошлых прогонах; у других провайдеров эту модель сверить не с чем"
    hint = f"; похожа на {close}" if close else ""
    if r["before"]["runs"] or r["claimed"]:
        return "info", f"прежние прогоны этой модели сняты иначе, общих проб мало, сверить её не с чем{hint}"
    return "info", f"первый снимок этой модели, сверить её не с чем{hint}"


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
    similar = [x for v in others.values() if (x := resemblance(ref, v, th))]
    similar.sort(key=_rank)
    return {"model": canonical, "reference": {
        "kind": ref.kind, "text": KIND_TEXT[ref.kind], "trusted": ref.kind == "trusted",
        "sources": [{"provider": p, "alias": a, "variant": next(r.variant for r in ref.runs if r.source == (p, a))}
                    for p, a in ref.sources], "runs": [r.fp.id for r in ref.runs],
        "excluded": ref.excluded, "conflict": ref.conflict, "outliers": outliers(own, th), "parameters": parameters(ref),
        "pairs": [{k: p[k] for k in ("left", "right", "relation", "model", "serving", "same")} for p in ref.pairs]},
        "providers": pairs, "similar": similar, "not_comparable": len(others) - len(similar)}


SIGNALS = {"logprobs": "вероятности токенов", "mmd": "тексты ответов", "numbers": "любимые числа", "tokenizer": "токенизатор",
           "template": "шаблон чата", "overhead": "лишние токены в запросе", "samples": "тексты", "behavior": "стиль"}
ICONS = {"match": "✅", "serving": "⚠️", "model": "❌", "unclear": "❔", "differs": "❔", "split": "❔", "unknown": "—", "self": "—"}


def _names(codes: list[str]) -> str:
    return ", ".join(SIGNALS.get(c, c) for c in codes)


def _difference(s: dict[str, Any]) -> str:
    if s["indistinguishable"]:
        return f"не отличить ({_names(s['same_signals'])})"
    if s["close"]:
        return f"похожа, но больше обычного разброса отличается {_names(s['beyond_repeats'])}"
    return f"отличается {_names(s['different_signals'])}"


def _closeness(s: dict[str, Any]) -> str:
    if s["distance"] is not None:
        return f"расстояние {s['distance']:.3f}"
    return f"разделение по числам {s['components']['numbers']:.3f}" if "numbers" in s["components"] else "расстояние —"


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
        lines.append(f"  {ICONS[p['verdict']]} {p['provider']} / {p['alias']}{build_name}, прогонов {p['runs']}: "
                     + (f"ответы не сравнивались, режимы разные: {_modes(p['across'])}" if p.get("across") else VERDICT_TEXT[p["verdict"]]))
        if p.get("across"):
            lines += _across_lines(p["across"], "       ")
        e = p["evidence"]
        for key, title in (("model", "отличается модель"), ("serving", "отличается обслуживание"), ("same", "сходится")):
            if e[key]:
                lines.append(f"       {title}: {_names(e[key])}")
        if e["model"] and any(builds) and p["variant"] not in builds:
            lines.append(f"       · эталон снят со сборки {', '.join(sorted(filter(None, builds)))}: отличие может объясняться ею")
        for problem in p["problems"]:
            also = (f" [то же у {problem['other_models']} из {problem['other_models_checked']} других моделей провайдера]"
                    if problem.get("other_models") else "")
            lines.append(f"       · {problem['text']} (прогонов: {problem['runs']}){also}")
    twins = [s for s in r["similar"] if s["indistinguishable"]]
    rest = [s for s in r["similar"] if not s["indistinguishable"]]
    lines.append("")
    if twins:
        lines.append("❗ другие имена, которые от эталона не отличить:")
        lines += [f"  {s['provider']} / {s['alias']}: сходится {_names(s['same_signals'])}" for s in twins]
    if rest:
        lines.append("ближайшие из остальных моделей:")
        lines += [f"  {s['provider']} / {s['alias']}: {_closeness(s)}, "
                  + _difference(s) for s in rest[:top]]
    if r["not_comparable"] and ref["sources"]:
        lines.append(f"не с чем сравнить (другие условия или нет общих проб): {r['not_comparable']}")
    return "\n".join(lines).rstrip()


def render_run(r: dict[str, Any], top: int = 3) -> str:
    """Короткий отчёт о прогоне: вывод, затем его основания."""
    icon = {"ok": "✅", "info": "❔", "warn": "❗"}[r["level"]]
    lines = [f"{icon} {r['model']} у {r['provider']}: {r['conclusion']}"]
    b = r["before"]
    if b["status"] == "first":
        lines.append("  прошлые прогоны этой пары: нет")
    else:
        what = {"same": "не отличаются, сходится " + _names(b["same"]), "changed": "отличается " + _names(b["model"]),
                "unknown": "сверить нечего, общих проб мало"}[b["status"]]
        lines.append(f"  прошлые прогоны этой пары ({b['runs']}): {what}"
                     + (f"; изменилось обслуживание: {_names(b['serving'])}" if b["serving"] else ""))
    if c := r["claimed"]:
        kind = {"trusted": "доверенный", "consensus": "консенсус", "provisional": "предварительный", "none": "нет"}[c["kind"]]
        e = c["evidence"]
        facts = [f"{title} {_names(e[key])}" for key, title in (("model", "отличается"), ("serving", "иное обслуживание:"),
                                                                ("same", "сходится")) if e[key]]
        lines.append(f"  эталон модели ({kind}, прогонов {c['runs']}): " + ("; ".join(facts) or ("сняты в другом режиме" if r.get("across") else VERDICT_TEXT[c["verdict"]])))
        if r.get("across"):
            lines += _across_lines(r["across"], "    ")
        if e["model"] and any(c["builds"]) and r["variant"] not in c["builds"]:
            lines.append(f"    эталон снят со сборки {', '.join(filter(None, c['builds']))}: отличие может объясняться ею")
    else:
        lines.append("  эталон модели: других прогонов нет")
    if r["similar"]:
        lines.append("  ближайшие в базе:")
        for n, s in enumerate(r["similar"][:top], 1):
            notes = [t for t, on in (("та же модель", s["same_model"]), ("доверенный", s["trusted"])) if on]
            note = f" [{', '.join(notes)}]" if notes else ""
            lines.append(f"    {n}. {s['provider']} / {s['alias']}{note}: "
                         f"{_closeness(s)}, {_difference(s)}")
    elif r["not_comparable"]:
        lines.append("  ближайшие в базе: нет снимков с общими пробами")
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
