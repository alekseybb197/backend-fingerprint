"""Сравнение отпечатка-кандидата с эталоном и идентификация по библиотеке."""
from __future__ import annotations

import math
from itertools import combinations
from statistics import median
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from llmverify import stats
from llmverify.fingerprint import Fingerprint, Library, utcnow

Status = Literal["pass", "warn", "fail", "skip"]
Verdict = Literal["pass", "warn", "fail", "inconclusive"]
HARD_CHECKS = ("tokenizer", "logprobs", "mmd")


class Thresholds(BaseModel):
    tokenizer_min_match: float = 1.0
    template_overhead_warn: int = 0  # |Δ baseline| больше этого — warn
    logprob_top1_tolerance: float = 0.05
    logprob_kl_factor: float = 5.0
    logprob_kl_floor: float = 0.01
    logprob_min_jaccard: float = 0.6
    mmd_alpha: float = 0.01
    mmd_permutations: int = Field(1000, ge=99)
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


def _r(x: float, nd: int = 4) -> float | None:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(x, nd)


# --- отдельные проверки -------------------------------------------------

def check_tokenizer(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    ids = [i for i in _common(c, r, "tok") if i in c.tokenizer_deltas and i in r.tokenizer_deltas]
    if not ids:
        return CheckResult(name="tokenizer", status="skip", detail="нет общих проб токенизатора")
    mism = [{"probe": i, "candidate": c.tokenizer_deltas[i], "reference": r.tokenizer_deltas[i]}
            for i in ids if c.tokenizer_deltas[i] != r.tokenizer_deltas[i]]
    match = 1 - len(mism) / len(ids)
    metrics: dict[str, Any] = {"match": _r(match), "probes": len(ids), "mismatches": mism[:10]}
    overhead = None
    if (c.probe_hashes.get("base:baseline") == r.probe_hashes.get("base:baseline")
            and c.tokenizer_baseline is not None and r.tokenizer_baseline is not None):
        overhead = c.tokenizer_baseline - r.tokenizer_baseline
        metrics["template_overhead_delta"] = overhead
    if match < th.tokenizer_min_match:
        return CheckResult(name="tokenizer", status="fail", metrics=metrics,
                           detail=f"токенизатор не совпадает: {len(mism)}/{len(ids)} проб расходятся — другое семейство моделей")
    if overhead is not None and abs(overhead) > th.template_overhead_warn:
        return CheckResult(name="tokenizer", status="warn", metrics=metrics,
                           detail=f"токенизатор совпадает, но накладные расходы шаблона отличаются на {overhead} ток. "
                                  "— скрытый системный промпт провайдера или другой chat template")
    return CheckResult(name="tokenizer", status="pass", metrics=metrics, detail="токенизатор совпадает")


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

    # Шумовой пол эталона: насколько он расходится сам с собой между повторами.
    noise_kls: list[float] = []
    self_top1: list[bool] = []
    for i in ids:
        reps = r.logprobs[i]
        if len(reps) >= 2:
            noise_kls.extend(stats.kl_overlap(a, b)[0] for a, b in combinations(reps, 2))
            self_top1.append(len({stats.top1(x) for x in reps}) == 1)
    finite_noise = [k for k in noise_kls if math.isfinite(k)]
    noise_kl = median(finite_noise) if finite_noise else 0.0
    ref_self_top1 = float(np.mean(self_top1)) if self_top1 else 1.0

    per_kl, per_j, agree = [], [], []
    for i in ids:
        pairs = [stats.kl_overlap(rr, cc) for rr in r.logprobs[i] for cc in c.logprobs[i]]
        per_kl.append(float(np.median([p[0] for p in pairs])))
        per_j.append(float(np.median([p[1] for p in pairs])))
        agree.append(stats.majority_top1(c.logprobs[i]) == stats.majority_top1(r.logprobs[i]))
    kl_med = float(np.median(per_kl))
    j_med = float(np.median(per_j))
    top1 = float(np.mean(agree))
    kl_limit = max(noise_kl * th.logprob_kl_factor, th.logprob_kl_floor)

    metrics = {
        "probes": len(ids), "top1_agreement": _r(top1), "reference_self_top1": _r(ref_self_top1),
        "kl_median": _r(kl_med, 6), "kl_limit": _r(kl_limit, 6), "noise_kl": _r(noise_kl, 6),
        "jaccard_median": _r(j_med),
        "worst_probes": [i for _, i in sorted(zip(per_kl, ids), reverse=True)[:5]],
    }
    problems = []
    if top1 < ref_self_top1 - th.logprob_top1_tolerance:
        problems.append(f"top-1 совпадает в {top1:.0%} проб (у эталона с самим собой {ref_self_top1:.0%})")
    if kl_med > kl_limit:
        problems.append(f"медианная KL {kl_med:.4g} > порога {kl_limit:.4g}")
    if j_med < th.logprob_min_jaccard:
        problems.append(f"пересечение top-k токенов {j_med:.2f} < {th.logprob_min_jaccard}")
    if problems:
        return CheckResult(name="logprobs", status="fail", metrics=metrics,
                           detail="; ".join(problems) + " — другие веса, квантизация или другой файнтюн")
    return CheckResult(name="logprobs", status="pass", metrics=metrics,
                       detail="распределения logprobs в пределах шума эталона")


def check_mmd(c: Fingerprint, r: Fingerprint, th: Thresholds, rng: np.random.Generator) -> CheckResult:
    ids = [i for i in _common(c, r, "smp") if c.samples.get(i) and r.samples.get(i)]
    if not ids:
        return CheckResult(name="mmd", status="skip", detail="нет общих проб семплирования")
    res = stats.mmd_test({i: c.samples[i] for i in ids}, {i: r.samples[i] for i in ids},
                         n_perm=th.mmd_permutations, rng=rng)
    if res is None:
        return CheckResult(name="mmd", status="skip", detail="недостаточно семплов")
    metrics = {k: _r(v, 6) for k, v in res.items()}
    if res["p_value"] < th.mmd_alpha:
        return CheckResult(name="mmd", status="fail", metrics=metrics,
                           detail=f"распределения ответов различаются (p={res['p_value']:.4g} < α={th.mmd_alpha})")
    return CheckResult(name="mmd", status="pass", metrics=metrics,
                       detail=f"отличие не обнаружено (p={res['p_value']:.3g})")


def check_behavior(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    ids = [i for i in _common(c, r, "beh") if c.behavior.get(i) and r.behavior.get(i)]
    if not ids:
        return CheckResult(name="behavior", status="skip", detail="нет общих поведенческих проб")
    sims = {i: stats.cosine_texts(c.behavior[i][0], r.behavior[i][0]) for i in ids}
    med = float(np.median(list(sims.values())))
    samples = {i: {"candidate": c.behavior[i][0][:160], "reference": r.behavior[i][0][:160]}
               for i in ids if i in ("self_id", "cutoff", "template_echo")}
    metrics = {"similarity_median": _r(med), "per_probe": {k: _r(v) for k, v in sims.items()}, "samples": samples}
    if med < th.behavior_min_similarity:
        return CheckResult(name="behavior", status="warn", metrics=metrics,
                           detail=f"стиль ответов заметно отличается (сходство {med:.2f})")
    return CheckResult(name="behavior", status="pass", metrics=metrics, detail=f"сходство стиля {med:.2f}")


def check_latency(c: Fingerprint, r: Fingerprint, th: Thresholds) -> CheckResult:
    if not (c.latency.tps and r.latency.tps):
        return CheckResult(name="latency", status="skip", detail="нет замеров латентности")
    ratio = median(c.latency.tps) / max(median(r.latency.tps), 1e-6)
    metrics = {"tps_ratio": _r(ratio, 3), "candidate_tps_median": median(c.latency.tps),
               "reference_tps_median": median(r.latency.tps),
               "candidate_ttft_ms_median": median(c.latency.ttft_ms), "reference_ttft_ms_median": median(r.latency.ttft_ms)}
    if ratio > th.latency_tps_ratio_warn:
        return CheckResult(name="latency", status="warn", metrics=metrics,
                           detail=f"генерация в {ratio:.1f}× быстрее эталона — возможно, модель меньше "
                                  "(сравнимо, только если эталон снят на похожей инфраструктуре)")
    return CheckResult(name="latency", status="pass", metrics=metrics, detail=f"скорость {ratio:.2f}× от эталона")


# --- итог ---------------------------------------------------------------

def compare(c: Fingerprint, r: Fingerprint, th: Thresholds | None = None,
            rng: np.random.Generator | None = None) -> Report:
    th = th or Thresholds()
    rng = rng or np.random.default_rng()
    checks = [
        check_tokenizer(c, r, th),
        check_logprobs(c, r, th),
        check_mmd(c, r, th, rng),
        check_behavior(c, r, th),
        check_latency(c, r, th),
    ]
    warnings: list[str] = []
    if not r.trusted:
        warnings.append("эталон не помечен как trusted")
    if c.errors:
        warnings.append(f"у кандидата {len(c.errors)} ошибок при сборе (см. отпечаток)")
    if c.suite_name != r.suite_name:
        warnings.append(f"разные наборы проб: {c.suite_name} vs {r.suite_name}")

    hard = [x for x in checks if x.name in HARD_CHECKS]
    verdict: Verdict
    if any(x.status == "fail" for x in checks):
        verdict = "fail"
    elif not any(x.status == "pass" for x in hard):
        verdict = "inconclusive"
    elif any(x.status == "warn" for x in checks):
        verdict = "warn"
    else:
        verdict = "pass"
    return Report(
        created_at=utcnow(), candidate_id=c.id, candidate_endpoint=c.endpoint.base_url,
        candidate_model=c.endpoint.model, reference_id=r.id, reference_label=r.label,
        verdict=verdict, checks=checks, warnings=warnings,
    )


WEIGHTS = {"tokenizer": 3.0, "logprobs": 3.0, "samples": 2.0, "behavior": 1.0}


def identify(c: Fingerprint, library: Library) -> list[dict[str, Any]]:
    """Ранжирует эталоны библиотеки по расстоянию до кандидата (0 — идентичны, 1 — максимально далеки)."""
    out = []
    for r in library.items.values():
        if r.id == c.id:
            continue
        comp: dict[str, float] = {}
        tok_ids = [i for i in _common(c, r, "tok") if i in c.tokenizer_deltas and i in r.tokenizer_deltas]
        if tok_ids:
            comp["tokenizer"] = sum(c.tokenizer_deltas[i] != r.tokenizer_deltas[i] for i in tok_ids) / len(tok_ids)
        lp_ids = [i for i in _common(c, r, "lp") if c.logprobs.get(i) and r.logprobs.get(i)]
        if lp_ids:
            agree = np.mean([stats.majority_top1(c.logprobs[i]) == stats.majority_top1(r.logprobs[i]) for i in lp_ids])
            jac = np.median([stats.kl_overlap(c.logprobs[i][0], r.logprobs[i][0])[1] for i in lp_ids])
            comp["logprobs"] = float(0.5 * (1 - agree) + 0.5 * (1 - jac))
        smp_ids = [i for i in _common(c, r, "smp") if c.samples.get(i) and r.samples.get(i)]
        if smp_ids:
            sim = stats.distribution_similarity({i: c.samples[i] for i in smp_ids}, {i: r.samples[i] for i in smp_ids})
            if sim is not None:
                comp["samples"] = float(1 - max(sim, 0.0))
        beh_ids = [i for i in _common(c, r, "beh") if c.behavior.get(i) and r.behavior.get(i)]
        if beh_ids:
            comp["behavior"] = float(1 - np.median([stats.cosine_texts(c.behavior[i][0], r.behavior[i][0]) for i in beh_ids]))
        if not comp:
            continue
        w = sum(WEIGHTS[k] for k in comp)
        dist = sum(WEIGHTS[k] * v for k, v in comp.items()) / w
        out.append({"reference_id": r.id, "label": r.label, "trusted": r.trusted,
                    "distance": round(dist, 4), "components": {k: round(v, 4) for k, v in comp.items()}})
    return sorted(out, key=lambda x: x["distance"])


# --- вывод для человека -------------------------------------------------

ICON = {"pass": "✅", "warn": "⚠️ ", "fail": "❌", "skip": "⏭️ ", "inconclusive": "❔"}


def render_report(rep: Report) -> str:
    lines = [
        f"Кандидат: {rep.candidate_model} @ {rep.candidate_endpoint}",
        f"Эталон:   {rep.reference_label} ({rep.reference_id})",
        f"Вердикт:  {ICON[rep.verdict]} {rep.verdict.upper()}",
        "",
    ]
    for ch in rep.checks:
        lines.append(f"{ICON[ch.status]} {ch.name:<10} {ch.detail}")
        keys = [k for k in ch.metrics if k not in ("mismatches", "per_probe", "samples", "worst_probes")]
        if keys:
            lines.append("      " + ", ".join(f"{k}={ch.metrics[k]}" for k in keys))
        for m in ch.metrics.get("mismatches", [])[:5]:
            lines.append(f"      ≠ {m['probe']}: {m['candidate']} vs {m['reference']}")
    for w in rep.warnings:
        lines.append(f"⚠️  {w}")
    return "\n".join(lines)
