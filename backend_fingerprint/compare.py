"""Сравнение отпечатка-кандидата с эталоном и идентификация по библиотеке."""
from __future__ import annotations

import math
from itertools import combinations
from statistics import median
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from backend_fingerprint import integrity, numbers, stats, template
from backend_fingerprint.family import SERVER_DEPENDENT, family_name, same_family
from backend_fingerprint.fingerprint import Fingerprint, Library, model_key, utcnow
from backend_fingerprint.probes import DIAGNOSTIC_SECTIONS

Status = Literal["pass", "warn", "fail", "skip"]
Verdict = Literal["pass", "warn", "fail", "inconclusive"]
Relation = Literal["same_model", "same_family", "different_family", "unknown"]
RELATION_TEXT: dict[str, str] = {
    "same_model": "та же модель: отличий не найдено (это не доказательство)",
    "same_family": "то же семейство, но отличается модель, сборка или настройки",
    "different_family": "другое семейство",
    "unknown": "данных недостаточно",
}
HARD_CHECKS = ("tokenizer", "logprobs", "mmd")


class Thresholds(BaseModel):
    tokenizer_min_match: float = 1.0
    tokenizer_min_probes: int = Field(5, ge=1)
    template_overhead_warn: int = 0  # |Δ baseline| больше этого — warn
    logprob_top1_tolerance: float = 0.05
    logprob_js_factor: float = 5.0
    logprob_js_floor: float = 0.02
    logprob_min_jaccard: float = 0.6
    logprob_min_probes: int = Field(5, ge=1)
    mmd_alpha: float = 0.01
    mmd_permutations: int = Field(1000, ge=99)
    mmd_min_groups: int = Field(2, ge=1)
    mmd_min_samples: int = Field(8, ge=2)
    min_probe_coverage: float = Field(0.8, gt=0.0, le=1.0)
    numbers_alpha: float = Field(0.01, gt=0.0, lt=1.0)
    numbers_min_prompts: int = Field(8, ge=8)  # при меньшем числе промптов p < 0.01 недостижимо
    numbers_same_prompts: int = Field(12, ge=8)  # при меньшем числе отсутствие различий ни о чём не говорит
    behavior_min_similarity: float = 0.3
    latency_tps_ratio_warn: float = 1.8


class CheckResult(BaseModel):
    name: str
    status: Status
    detail: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)


class Report(BaseModel):
    created_at: str
    candidate_id: str
    candidate_endpoint: str
    candidate_model: str
    reference_id: str
    reference_label: str
    verdict: Verdict
    relation: Relation = "unknown"  # справочный вывод, на verdict не влияет
    checks: list[CheckResult]
    warnings: list[str] = Field(default_factory=list)

    def check(self, name: str) -> CheckResult | None:
        return next((c for c in self.checks if c.name == name), None)


def _common(c: Fingerprint, r: Fingerprint, kind: str) -> list[str]:
    pre = f"{kind}:"
    return sorted(
        k[len(pre):] for k, h in c.probe_hashes.items()
        if k.startswith(pre) and r.probe_hashes.get(k) == h
    )


common_probes = _common  # для consensus: пробы с одинаковым хешем, то есть снятые в одних условиях


def _r(x: float, nd: int = 4) -> float | None:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(x, nd)


def _coverage(fp: Fingerprint, kind: str, common: int) -> float | None:
    planned = fp.planned_probes.get(kind, 0)
    return min(common / planned, 1.0) if planned else None


def _not_enough(name: str, count: int, coverage: float | None, th: Thresholds, minimum: int) -> CheckResult | None:
    if count < minimum:
        return CheckResult(name=name, status="skip", detail=f"мало общих проб: {count} < {minimum}")
    if coverage is not None and coverage < th.min_probe_coverage:
        return CheckResult(
            name=name, status="skip",
            detail=f"неполный снимок кандидата: покрытие {coverage:.0%} < {th.min_probe_coverage:.0%}",
            metrics={"probes": count, "coverage": _r(coverage)},
        )
    return None


# --- отдельные проверки -------------------------------------------------

def check_tokenizer(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    ids = [i for i in _common(c, r, "tok") if i in c.tokenizer_deltas and i in r.tokenizer_deltas]
    if not ids:
        return CheckResult(name="tokenizer", status="skip", detail="нет общих проб токенизатора")
    coverage = _coverage(c, "tok", len(ids))
    if insufficient := _not_enough("tokenizer", len(ids), coverage, th, th.tokenizer_min_probes):
        return insufficient
    mism = [{"probe": i, "candidate": c.tokenizer_deltas[i], "reference": r.tokenizer_deltas[i]}
            for i in ids if c.tokenizer_deltas[i] != r.tokenizer_deltas[i]]
    match = 1 - len(mism) / len(ids)
    metrics: dict[str, Any] = {
        "match": _r(match), "probes": len(ids), "coverage": _r(coverage), "mismatches": mism[:10]
    }
    overhead = None
    if (c.probe_hashes.get("base:baseline") == r.probe_hashes.get("base:baseline")
            and c.tokenizer_baseline is not None and r.tokenizer_baseline is not None):
        overhead = c.tokenizer_baseline - r.tokenizer_baseline
        metrics["template_overhead_delta"] = overhead
    if match < th.tokenizer_min_match:
        detail = f"usage несовместим с эталонным токенизатором: {len(mism)}/{len(ids)} проб расходятся"
        if {m["probe"] for m in mism} <= SERVER_DEPENDENT:
            detail += "; расходятся только пробы, зависящие от сервера, — сверьте движок и его версию с эталоном"
        return CheckResult(name="tokenizer", status="fail", metrics=metrics, detail=detail)
    if overhead is not None and abs(overhead) > th.template_overhead_warn:
        return CheckResult(name="tokenizer", status="warn", metrics=metrics,
                           detail=f"usage согласован с токенизатором, но накладные расходы шаблона отличаются на {overhead} ток. "
                                  "— скрытый системный промпт провайдера или другой chat template")
    return CheckResult(name="tokenizer", status="pass", metrics=metrics,
                       detail="usage согласован с эталонным токенизатором (не является доказательством)")


def _logprob_noise(fp: Fingerprint, ids: list[str]) -> float:
    distances = [stats.topk_js(a, b)[0] for i in ids for a, b in combinations(fp.logprobs[i], 2)]
    return float(np.quantile(distances, 0.9)) if distances else 0.0


def _logprob_signal(fp: Fingerprint, ids: list[str]) -> float:
    """Насколько распределения зависят от промпта: медиана JS между разными пробами снимка."""
    distances = [stats.topk_js(fp.logprobs[a][0], fp.logprobs[b][0])[0] for a, b in combinations(ids, 2)]
    return float(np.median(distances)) if distances else 0.0


def check_logprobs(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    c_has, r_has = c.capabilities.get("logprobs", False), r.capabilities.get("logprobs", False)
    if r_has and not c_has:
        return CheckResult(name="logprobs", status="warn",
                           detail="эталон отдаёт logprobs, а кандидат нет — проверка невозможна, это само по себе подозрительно")
    if not (c_has and r_has):
        return CheckResult(name="logprobs", status="skip", detail="logprobs недоступны")
    ids = [i for i in _common(c, r, "lp") if c.logprobs.get(i) and r.logprobs.get(i)]
    if not ids:
        return CheckResult(name="logprobs", status="skip", detail="нет общих проб logprobs")
    coverage = _coverage(c, "lp", len(ids))
    if insufficient := _not_enough("logprobs", len(ids), coverage, th, th.logprob_min_probes):
        return insufficient

    # Внутриснимочный шум эталона. Для межснимочного drift нужны отдельные
    # доверенные снимки; повторы одного collect его не измеряют.
    self_top1: list[bool] = []
    for i in ids:
        reps = r.logprobs[i]
        if len(reps) >= 2:
            self_top1.append(len({stats.top1(x) for x in reps}) == 1)
    noise = _logprob_noise(r, ids)
    candidate_noise = _logprob_noise(c, ids)
    ref_self_top1 = float(np.mean(self_top1)) if self_top1 else 1.0

    per_js, per_j, agree = [], [], []
    for i in ids:
        pairs = [stats.topk_js(rr, cc) for rr in r.logprobs[i] for cc in c.logprobs[i]]
        per_js.append(float(np.median([p[0] for p in pairs])))
        per_j.append(float(np.median([p[1] for p in pairs])))
        agree.append(stats.majority_top1(c.logprobs[i]) == stats.majority_top1(r.logprobs[i]))
    js_med = float(np.median(per_js))
    js_q90 = float(np.quantile(per_js, 0.9))
    j_med = float(np.median(per_j))
    top1 = float(np.mean(agree))
    js_limit = max(noise * th.logprob_js_factor, th.logprob_js_floor)

    signal = _logprob_signal(r, ids)

    metrics = {
        "signal_js_median": _r(signal, 6),
        "probes": len(ids), "coverage": _r(coverage), "top1_agreement": _r(top1),
        "reference_self_top1": _r(ref_self_top1), "js_median": _r(js_med, 6),
        "js_q90": _r(js_q90, 6), "js_limit": _r(js_limit, 6), "noise_js_q90": _r(noise, 6),
        "candidate_noise_js_q90": _r(candidate_noise, 6), "jaccard_median": _r(j_med),
        "worst_probes": [i for _, i in sorted(zip(per_js, ids), reverse=True)[:5]],
    }
    problems = []
    if js_med > js_limit:
        problems.append(f"медианная JS {js_med:.4g} > порога {js_limit:.4g}")
    if js_q90 > js_limit:
        problems.append(f"90-й процентиль JS {js_q90:.4g} > порога {js_limit:.4g}")
    if j_med < th.logprob_min_jaccard:
        problems.append(f"пересечение top-k токенов {j_med:.2f} < {th.logprob_min_jaccard}")
    if problems:
        if top1 < ref_self_top1 - th.logprob_top1_tolerance:
            problems.append(f"top-1 также изменился: совпадение {top1:.0%}")
        return CheckResult(name="logprobs", status="fail", metrics=metrics,
                           detail="; ".join(problems) + " — другие веса, квантизация или другой файнтюн")
    # Если у эталона разные промпты дают одно и то же распределение (служебный токен с
    # вероятностью 1), совпадение ничего не говорит о весах. Расхождение при этом значимо.
    if signal <= js_limit:
        return CheckResult(name="logprobs", status="skip", metrics=metrics,
                           detail=f"пробы неинформативны: JS между разными промптами {signal:.2g} "
                                  f"не превышает порога {js_limit:.2g}")
    # На почти равных логитах top-1 может переключаться при ничтожном изменении
    # распределения. Сам по себе такой argmax-flip не является жёстким доказательством.
    detail = "распределения logprobs в пределах внутриснимочного шума эталона"
    if top1 < ref_self_top1 - th.logprob_top1_tolerance:
        detail += f"; top-1 нестабилен на near-ties (совпадение {top1:.0%}), но JS остаётся в норме"
    return CheckResult(name="logprobs", status="pass", metrics=metrics, detail=detail)


def check_mmd(c: Fingerprint, r: Fingerprint, th: Thresholds, rng: np.random.Generator) -> CheckResult:
    ids = [
        i for i in _common(c, r, "smp")
        if len(c.samples.get(i, [])) >= th.mmd_min_samples and len(r.samples.get(i, [])) >= th.mmd_min_samples
    ]
    if not ids:
        return CheckResult(name="mmd", status="skip", detail="нет общих проб с достаточным числом семплов")
    coverage = _coverage(c, "smp", len(ids))
    if insufficient := _not_enough("mmd", len(ids), coverage, th, th.mmd_min_groups):
        return insufficient
    res = stats.mmd_test({i: c.samples[i] for i in ids}, {i: r.samples[i] for i in ids},
                         n_perm=th.mmd_permutations, rng=rng)
    if res is None:
        return CheckResult(name="mmd", status="skip", detail="недостаточно семплов")
    metrics = {k: _r(v, 6) for k, v in res.items()}
    metrics["coverage"] = _r(coverage)
    if res["p_value"] < th.mmd_alpha:
        return CheckResult(name="mmd", status="fail", metrics=metrics,
                           detail=f"распределения ответов различаются (p={res['p_value']:.4g} < α={th.mmd_alpha})")
    return CheckResult(name="mmd", status="pass", metrics=metrics,
                       detail=f"отличие не обнаружено (p={res['p_value']:.3g}); это не доказательство равенства")


def check_numbers(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    """Числовая проба. Не выше warn: чувствительность к квантизации и тюнингу ещё не измерена (ADR-0013)."""
    ids = [i for i in _common(c, r, "num") if i in c.numbers and i in r.numbers]
    if len(ids) < th.numbers_min_prompts:
        return CheckResult(name="numbers", status="skip",
                           detail=f"мало общих числовых ответов: {len(ids)} < {th.numbers_min_prompts}")
    for fp, who in ((c, "кандидата"), (r, "эталона")):
        if fp.samples and integrity.inspect(fp.samples)["damaged"]:
            return CheckResult(name="numbers", status="skip", detail=f"ответы {who} испорчены, числам верить нельзя")
    res = numbers.compare({i: c.number_answer(i) for i in ids}, {i: r.number_answer(i) for i in ids})
    metrics = {k: _r(v, 5) for k, v in res.items()}
    if res["p_value"] < th.numbers_alpha:
        return CheckResult(name="numbers", status="warn", metrics=metrics,
                           detail=f"модели предпочитают разные числа (p={res['p_value']:.4g}, "
                                  f"разделение {res['separation']:.3f})")
    if len(ids) < th.numbers_same_prompts:
        return CheckResult(name="numbers", status="skip", metrics=metrics,
                           detail=f"различий не видно (p={res['p_value']:.3g}), но общих ответов {len(ids)} < "
                                  f"{th.numbers_same_prompts}: этого мало, чтобы считать модели похожими")
    return CheckResult(name="numbers", status="pass", metrics=metrics,
                       detail=f"предпочтения чисел не различаются (p={res['p_value']:.3g}); это не доказательство равенства")


def _behavior_similarity(a: list[str], b: list[str]) -> float:
    return min(1.0, median(1.0 if x.strip() == y.strip() else stats.cosine_texts(x, y) for x in a for y in b))


def check_behavior(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    ids = [i for i in _common(c, r, "beh") if c.behavior.get(i) and r.behavior.get(i)]
    if not ids:
        return CheckResult(name="behavior", status="skip", detail="нет общих поведенческих проб")
    if insufficient := _not_enough("behavior", len(ids), _coverage(c, "beh", len(ids)), th, 1):
        return insufficient
    sims = {i: _behavior_similarity(c.behavior[i], r.behavior[i]) for i in ids}
    med = float(np.median(list(sims.values())))
    samples = {i: {"candidate": c.behavior[i][0][:160], "reference": r.behavior[i][0][:160]}
               for i in ids if i in ("self_id", "cutoff", "template_echo")}
    metrics = {"similarity_median": _r(med), "per_probe": {k: _r(v) for k, v in sims.items()}, "samples": samples}
    if med < th.behavior_min_similarity:
        return CheckResult(name="behavior", status="warn", metrics=metrics,
                           detail=f"стиль ответов заметно отличается (сходство {med:.2f})")
    return CheckResult(name="behavior", status="pass", metrics=metrics, detail=f"сходство стиля {med:.2f}")


def check_latency(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    if not any(fp.latency.ttft_ms or fp.latency.tps for fp in (c, r)):
        return CheckResult(name="latency", status="skip", detail="нет замеров латентности")
    if not _common(c, r, "lat"):
        return CheckResult(name="latency", status="skip", detail="разные пробы латентности")
    if not all(fp.latency.tps and fp.latency.tps_source == "usage" for fp in (c, r)):
        return CheckResult(name="latency", status="skip", detail="нет сопоставимых замеров в токенах/с")
    ratio = median(c.latency.tps) / max(median(r.latency.tps), 1e-6)
    metrics = {"tps_ratio": _r(ratio, 3), "candidate_tps_median": median(c.latency.tps),
               "reference_tps_median": median(r.latency.tps),
               "candidate_ttft_ms_median": _r(median(c.latency.ttft_ms) if c.latency.ttft_ms else None),
               "reference_ttft_ms_median": _r(median(r.latency.ttft_ms) if r.latency.ttft_ms else None)}
    if ratio > th.latency_tps_ratio_warn:
        return CheckResult(name="latency", status="warn", metrics=metrics,
                           detail=f"генерация в {ratio:.1f}× быстрее эталона — возможно, модель меньше "
                                  "(сравнимо, только если эталон снят на похожей инфраструктуре)")
    return CheckResult(name="latency", status="pass", metrics=metrics, detail=f"скорость {ratio:.2f}× от эталона")


def check_collection(c: Fingerprint, th: Thresholds) -> CheckResult:
    """Отделяет реальное сходство от сходства на случайно уцелевших запросах."""
    actual = {"tok": len(c.tokenizer_deltas), "lp": len(c.logprobs),
              "smp": len(c.samples), "beh": len(c.behavior), "tpl": len(c.template), "num": len(c.numbers)}
    planned = {k: v for k, v in c.planned_probes.items() if v > 0}
    if not planned:
        return CheckResult(name="collection", status="skip",
                           detail="план сбора не сохранён (снимок schema_version=1)")
    per_kind = {
        k: min(actual.get(k, 0) / planned_count, 1.0) for k, planned_count in planned.items()
    }
    total = sum(planned.values())
    complete = sum(min(actual.get(k, 0), planned[k]) for k in planned)
    coverage = complete / total
    metrics = {"coverage": _r(coverage), "per_kind": {k: _r(v) for k, v in per_kind.items()},
               "errors": len(c.errors)}
    if coverage < th.min_probe_coverage or c.errors:
        return CheckResult(name="collection", status="warn", metrics=metrics,
                           detail=f"снимок собран с {len(c.errors)} ошибками; полнота {coverage:.0%}")
    return CheckResult(name="collection", status="pass", metrics=metrics,
                       detail=f"полнота снимка {coverage:.0%}")


def check_endpoint_metadata(c: Fingerprint, r: Fingerprint) -> CheckResult:
    """Диагностика недоверенных полей ответа; на подмену сама по себе не указывает.

    Сравниваются множества значений, а не счётчики: число запросов зависит от
    probe_fraction и ошибок, поэтому сравнение словарей со счётчиками давало
    ложный warn на каждом аудите с подмножеством проб. Имена моделей сопоставимы
    только в пределах одного endpoint: локальный vLLM и провайдер называют одну
    модель по-разному.
    """
    c_models, r_models = set(c.observed_models), set(r.observed_models)
    c_sf, r_sf = set(c.observed_system_fingerprints), set(r.observed_system_fingerprints)
    metrics = {"candidate_models": c.observed_models, "reference_models": r.observed_models,
               "candidate_system_fingerprints": c.observed_system_fingerprints,
               "reference_system_fingerprints": r.observed_system_fingerprints}
    if not (c_models or c_sf):
        return CheckResult(name="endpoint_metadata", status="skip", metrics=metrics,
                           detail="endpoint не возвращает диагностические метаданные")
    problems = []
    # Несколько разных model/system_fingerprint внутри одного снимка — признак маршрутизации
    # запросов на разные бэкенды (частичная подмена), независимо от эталона.
    c_keys, r_keys = {model_key(m) for m in c_models}, {model_key(m) for m in r_models}
    if len(c_keys) > 1:
        problems.append(f"в одном снимке endpoint вернул {len(c_keys)} разных model: {sorted(c_models)}")
    if len(c_sf) > 1:
        problems.append(f"в одном снимке {len(c_sf)} разных system_fingerprint")
    same_endpoint = (c.endpoint.base_url == r.endpoint.base_url and c.endpoint.model == r.endpoint.model)
    if same_endpoint:
        if c_keys and r_keys and c_keys != r_keys:
            problems.append(f"model изменился относительно эталона: {sorted(r_models)} → {sorted(c_models)}")
        if c_sf and r_sf and not (c_sf & r_sf):
            problems.append("system_fingerprint изменился относительно эталона")
    metrics["same_endpoint"] = same_endpoint
    if problems:
        return CheckResult(name="endpoint_metadata", status="warn", metrics=metrics,
                           detail="; ".join(problems) + " (поля недоверенные, сигнал для расследования)")
    detail = ("метаданные endpoint согласованы" if same_endpoint
              else "метаданные согласованы внутри снимка; с эталоном не сравниваются (другой endpoint)")
    return CheckResult(name="endpoint_metadata", status="pass", metrics=metrics, detail=detail)


def check_diagnostics(c: Fingerprint, r: Fingerprint, name: str, kind: str) -> CheckResult:
    a, b = c.diagnostics.get(kind, {}), r.diagnostics.get(kind, {})
    ids = [i for i in _common(c, r, kind) if a.get(i) and b.get(i)]
    if not ids:
        return CheckResult(name=name, status="skip", detail="нет общих диагностических проб")
    match = {i: median(x == y for x in a[i] for y in b[i]) for i in ids}
    mismatches = [i for i, value in match.items() if value < 1]
    return CheckResult(name=name, status="warn" if mismatches else "pass",
                       detail="диагностические ответы различаются" if mismatches else "диагностические ответы совпадают",
                       metrics={"probes": len(ids), "different_probes": mismatches})


def check_integrity(c: Fingerprint, r: Fingerprint) -> CheckResult:
    """Порча ответов. Считается по семплам, поэтому работает и на снимках, снятых до появления проверки."""
    if not c.samples:
        return CheckResult(name="integrity", status="skip", detail="нет семплов")
    mine, theirs = integrity.inspect(c.samples), integrity.inspect(r.samples)
    parallel = (c.collection.get("integrity") or {}).get("parallel")
    metrics = {k: mine[k] for k in ("flagged", "total", "reasons", "probes", "examples")}
    metrics.update(reference_flagged=theirs["flagged"], reference_total=theirs["total"])
    problems = []
    if mine["damaged"] and (not theirs["damaged"] or integrity.more_damaged(mine, theirs)):
        problems.append("у кандидата " + integrity.describe(mine))
    elif theirs["damaged"] and not mine["damaged"]:
        problems.append("у эталона " + integrity.describe(theirs))
    # Порча, исчезнувшая при concurrency=1, — свойство провайдера: чистый повторный снимок её не отменяет.
    if parallel and integrity.more_damaged(parallel, mine):
        metrics["parallel_flagged"] = parallel["flagged"]
        problems.append(f"до пересъёмки с concurrency=1 у кандидата {integrity.describe(parallel)}")
    if problems:
        return CheckResult(name="integrity", status="warn", metrics=metrics, detail="; ".join(problems))
    detail = ("ответы испорчены в той же мере, что у эталона" if mine["damaged"]
              else integrity.describe_localized(mine) if mine["localized"]
              else f"порчи ответов не видно: подозрительных {mine['flagged']} из {mine['total']}")
    return CheckResult(name="integrity", status="pass", metrics=metrics, detail=detail)


def check_family(c: Fingerprint, r: Fingerprint) -> CheckResult:
    """Семейство по токенизатору. Отвечает на другой вопрос, чем вердикт, и провалить его не может."""
    status, matched, total, mismatches = same_family(c, r)
    names = {"candidate_family": family_name(c), "reference_family": family_name(r)}
    metrics = {"matched": matched, "probes": total, **names, "mismatches": mismatches[:10]}
    detail = {
        "same": f"токенизатор общий: {matched}/{total}; размер и версию модели это не подтверждает",
        "different": f"разные токенизаторы: совпало {matched}/{total}",
        "unclear": f"неясно: совпало {matched}/{total}",
        "unknown": f"мало общих проб токенизатора: {total}",
    }[status]
    return CheckResult(name="family", metrics=metrics, detail=detail,
                       status="pass" if status == "same" else "warn" if status == "different" else "skip")


def check_template(c: Fingerprint, r: Fingerprint) -> CheckResult:
    """Шаблон чата. Справочная проверка: говорит о разметке запроса, а не о весах."""
    ids = [i for i in _common(c, r, "tpl") if i in c.template and i in r.template]
    mismatches = [{"probe": i, "candidate": c.template[i], "reference": r.template[i]}
                  for i in ids if c.template[i] != r.template[i]]
    metrics = {"probes": len(ids), "candidate_template": template.describe(c),
               "reference_template": template.describe(r), "mismatches": mismatches}
    problems = []
    if mismatches:
        problems.append(f"шаблоны чата различаются: {len(mismatches)} из {len(ids)} проб")
    if text := template.name_mismatch(c):
        problems.append(text)
    if problems:
        return CheckResult(name="template", status="warn", metrics=metrics, detail="; ".join(problems))
    if not ids:
        return CheckResult(name="template", status="skip", metrics=metrics, detail="нет общих структурных проб")
    return CheckResult(name="template", status="pass", metrics=metrics, detail=f"шаблон чата общий: {len(ids)} проб")


def _relation(checks: dict[str, CheckResult]) -> Relation:
    family, lp, mmd, num = (checks[k].status for k in ("family", "logprobs", "mmd", "numbers"))
    if family == "warn":
        return "different_family"
    if "fail" not in (lp, mmd) and num != "warn":
        # Без logprobs нужны два независимых подтверждения: тексты и числа.
        if lp == "pass" or (mmd == "pass" and num == "pass"):
            return "same_model"
    if family == "pass" and ("fail" in (lp, mmd) or num == "warn"):
        return "same_family"
    return "unknown"


# --- итог ---------------------------------------------------------------

def compare(c: Fingerprint, r: Fingerprint, th: Thresholds | None = None,
            rng: np.random.Generator | None = None) -> Report:
    th = th or Thresholds()
    rng = rng or np.random.default_rng()
    checks = [
        check_collection(c, th),
        check_integrity(c, r),
        check_tokenizer(c, r, th),
        check_family(c, r),
        check_template(c, r),
        check_logprobs(c, r, th),
        check_mmd(c, r, th, rng),
        check_numbers(c, r, th),
        check_behavior(c, r, th),
        check_latency(c, r, th),
        check_endpoint_metadata(c, r),
        *(check_diagnostics(c, r, name, kind) for name, kind in DIAGNOSTIC_SECTIONS.items()),
    ]
    warnings: list[str] = []
    lp = next(x for x in checks if x.name == "logprobs")
    if lp.status == "skip":
        warnings.append(f"проверка logprobs пропущена: {lp.detail}")
    by_name = {x.name: x for x in checks}
    if by_name["mmd"].status == "fail" and by_name["integrity"].status == "warn":
        warnings.append("распределения ответов различаются, но в семплах есть порча: "
                        "провал mmd сам по себе не доказывает подмену")
    limits = [((fp.summary or {}).get("provider") or {}).get("max_tokens_respected") for fp in (c, r)]
    if False in limits and limits[0] != limits[1]:
        warnings.append(f"max_tokens не соблюдает {'кандидат' if limits[0] is False else 'эталон'}: "
                        "ответы разной длины, провал mmd может объясняться этим")
    if not r.trusted:
        warnings.append("эталон не помечен как trusted")
    if c.errors:
        warnings.append(f"у кандидата {len(c.errors)} ошибок при сборе (см. отпечаток)")
    if r.errors:
        warnings.append(f"у эталона {len(r.errors)} ошибок при сборе (см. отпечаток)")
    if c.suite_name != r.suite_name:
        warnings.append(f"разные наборы проб: {c.suite_name} vs {r.suite_name}")
    if c.context_sha256 and r.context_sha256 and c.context_sha256 != r.context_sha256:
        warnings.append("разный request context: extra_body и связанные параметры не совпадают")
    shares = [fp.collection.get("reasoning_share") for fp in (c, r)]
    if None not in shares and (shares[0] >= 0.5) != (shares[1] >= 0.5):
        warnings.append(f"разный режим рассуждений (доля ответов с рассуждением {shares[0]:.0%} и {shares[1]:.0%}): "
                        "расхождение logprobs и семплов может объясняться им, а не подменой")
    steps = [stats.logit_step([x for reps in fp.logprobs.values() for x in reps]) for fp in (c, r)]
    hints = [stats.precision_hint(s) for s in steps]
    if None not in hints and hints[0] != hints[1]:
        warnings.append(f"разная точность logits: шаг 1/{1 / steps[0]:.0f} (похоже на {hints[0]}) у кандидата и "
                        f"1/{1 / steps[1]:.0f} (похоже на {hints[1]}) у эталона — возможно, другая сборка или квантизация")
    if c.schema_version == 1 or r.schema_version == 1:
        warnings.append("снимок schema_version=1 не содержит полного контекста и плана сбора")

    hard = [x for x in checks if x.name in HARD_CHECKS]
    verdict: Verdict
    if any(x.status == "fail" for x in hard):
        verdict = "fail"
    elif not r.trusted:
        verdict = "inconclusive"
    elif not any(x.status == "pass" for x in hard):
        verdict = "inconclusive"
    elif any(x.status == "warn" for x in checks):
        verdict = "warn"
    else:
        verdict = "pass"
    return Report(
        created_at=utcnow(), candidate_id=c.id, candidate_endpoint=c.endpoint.base_url,
        candidate_model=c.endpoint.model, reference_id=r.id, reference_label=r.label,
        verdict=verdict, relation=_relation({x.name: x for x in checks}), checks=checks, warnings=warnings,
    )


WEIGHTS = {"tokenizer": 3.0, "logprobs": 3.0, "samples": 2.0, "behavior": 1.0}


def fingerprint_distance(a: Fingerprint, b: Fingerprint) -> tuple[float, dict[str, float]] | None:
    """Симметричное расстояние между отпечатками: 0 — неотличимы, 1 — максимально далеки.

    Компоненты считаются только по общим пробам (с совпадающим хешем). None — общих проб нет.
    """
    comp: dict[str, float] = {}
    tok_ids = [i for i in _common(a, b, "tok") if i in a.tokenizer_deltas and i in b.tokenizer_deltas]
    if tok_ids:
        comp["tokenizer"] = sum(a.tokenizer_deltas[i] != b.tokenizer_deltas[i] for i in tok_ids) / len(tok_ids)
    lp_ids = [i for i in _common(a, b, "lp") if a.logprobs.get(i) and b.logprobs.get(i)]
    floor = Thresholds().logprob_js_floor
    if lp_ids and (len(lp_ids) < 2 or max(_logprob_signal(a, lp_ids), _logprob_signal(b, lp_ids)) > floor):
        agree = np.mean([stats.majority_top1(a.logprobs[i]) == stats.majority_top1(b.logprobs[i]) for i in lp_ids])
        jac = median(median(stats.topk_js(x, y)[1] for x in a.logprobs[i] for y in b.logprobs[i])
                     for i in lp_ids)
        comp["logprobs"] = float(0.5 * (1 - agree) + 0.5 * (1 - jac))
    smp_ids = [i for i in _common(a, b, "smp") if a.samples.get(i) and b.samples.get(i)]
    if smp_ids:
        sim = stats.distribution_similarity({i: a.samples[i] for i in smp_ids}, {i: b.samples[i] for i in smp_ids})
        if sim is not None:
            comp["samples"] = float(1 - max(sim, 0.0))
    beh_ids = [i for i in _common(a, b, "beh") if a.behavior.get(i) and b.behavior.get(i)]
    if beh_ids:
        comp["behavior"] = float(1 - np.median([_behavior_similarity(a.behavior[i], b.behavior[i]) for i in beh_ids]))
    if not comp:
        return None
    w = sum(WEIGHTS[k] for k in comp)
    return sum(WEIGHTS[k] * v for k, v in comp.items()) / w, comp


def similarity_band(distance: float, components: dict[str, float]) -> dict[str, Any]:
    """Описывает наблюдаемое сходство, не оценивая вероятность совпадения модели."""
    hard = sorted({"tokenizer", "logprobs", "samples"} & components.keys())
    disagreement = max((components[k] for k in hard), default=0.0)
    if not hard:
        band = "недостаточно сигналов"
    elif distance <= 0.05 and disagreement <= 0.10 and len(hard) >= 2:
        band = "высокое сходство"
    elif distance <= 0.35 and disagreement <= 0.35:
        band = "частичное сходство"
    else:
        band = "заметные различия"
    return {"band": band, "hard_components": hard}


def identify(c: Fingerprint, library: Library, *, exclude_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Ранжирует эталоны библиотеки по расстоянию до кандидата (0 — идентичны, 1 — максимально далеки)."""
    skip = {c.id} | (exclude_ids or set())
    out = []
    for r in library.items.values():
        if r.id in skip:
            continue
        res = fingerprint_distance(c, r)
        if res is None:
            continue
        dist, comp = res
        out.append({"reference_id": r.id, "label": r.label, "trusted": r.trusted, "created_at": r.created_at,
                    "distance": dist, "components": {k: round(v, 4) for k, v in comp.items()},
                    "similarity": similarity_band(dist, comp)})
    out.sort(key=lambda x: x["distance"])
    for row in out:
        row["distance"] = round(row["distance"], 4)
    return out


# --- вывод для человека -------------------------------------------------

ICON = {"pass": "✅", "warn": "⚠️ ", "fail": "❌", "skip": "⏭️ ", "inconclusive": "❔"}


def render_report(rep: Report) -> str:
    lines = [
        f"Кандидат: {rep.candidate_model} @ {rep.candidate_endpoint}",
        f"Эталон:   {rep.reference_label} ({rep.reference_id})",
        f"Вердикт:  {ICON[rep.verdict]} {rep.verdict.upper()}",
        f"Вывод:    {RELATION_TEXT[rep.relation]}",
        "",
    ]
    for ch in rep.checks:
        lines.append(f"{ICON[ch.status]} {ch.name:<10} {ch.detail}")
        keys = [k for k in ch.metrics if k not in ("mismatches", "per_probe", "samples", "worst_probes", "examples")]
        if keys:
            lines.append("      " + ", ".join(f"{k}={ch.metrics[k]}" for k in keys))
        for m in ch.metrics.get("mismatches", [])[:5]:
            lines.append(f"      ≠ {m['probe']}: {m['candidate']} vs {m['reference']}")
        for e in ch.metrics.get("examples", []):
            lines.append(f"      ? {e['probe']}: {e['reason']}: {e['text']}")
    for w in rep.warnings:
        lines.append(f"⚠️  {w}")
    return "\n".join(lines)
