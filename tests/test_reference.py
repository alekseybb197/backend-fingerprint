"""Канонические модели, эталоны и отчёт (ADR-0015)."""
from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from backend_fingerprint import cli, conditions, family, likeness, numbers, reference, stats
from backend_fingerprint.collector import bind_request_context
from backend_fingerprint.compare import Thresholds
from backend_fingerprint.fingerprint import BLANK_POLICY, EndpointInfo, Fingerprint, canonical_model, default_label
from backend_fingerprint.probes import bound_hash, load_suite
from backend_fingerprint.reference import Run, assess, build, corrected, pool, report
from backend_fingerprint.storage import ObservationStore, StorageError, database_path
from test_storage import _cli_root, downgrade

PROMPTS = [f"p{n}" for n in range(14)]


def taste(seed: int) -> np.ndarray:
    """Вероятности чисел у выдуманной модели."""
    p = np.random.default_rng(seed).gamma(0.5, size=355)
    return p / p.sum()


def snap(model: int, run: int, *, prompts: int = 14, url: str = "https://x.test/v1", name: str = "m",
         template: int = 5, tokens: int = 7, **extra) -> Fingerprint:
    rng = np.random.default_rng([model, run])
    return Fingerprint(
        id=f"{model}-{run}-{url.split('/')[2]}-{name.replace('/', '-')}", label=name, created_at=f"2027-01-01T00:00:{run % 60:02d}Z",
        endpoint=EndpointInfo(base_url=url, model=name), suite_name="t", suite_sha256="s",
        probe_hashes={**{f"num:{p}": p for p in PROMPTS}, **{f"tok:t{n}": "h" for n in range(6)}, "tpl:a": "h",
                      "base:baseline": "h"},
        planned_probes={"num": 14, "tok": 6, "tpl": 1}, collection={"blank_policy": BLANK_POLICY},
        tokenizer_baseline=10, tokenizer_deltas={f"t{n}": tokens + n for n in range(6)}, template={"a": template},
        numbers={p: (rng.choice(355, 230, p=taste(model)) + 1).tolist() for p in PROMPTS[:prompts]}, **extra)


def run(model: int, n: int, provider: str, *, trusted: bool = False, canonical: str = "m", **kw) -> Run:
    return Run(snap(model, n, url=f"https://{provider}.test/v1", name=canonical, **kw), provider, canonical, canonical,
               trusted=trusted)


@pytest.mark.parametrize("name, expected", [
    ("qwen/qwen3.8-flash", ("qwen3.8-flash", "")),
    ("qwen3.8-flash-next-iq3_xxs", ("qwen3.8-flash-next", "iq3_xxs")),
    ("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL", ("qwen3.8-27b", "gguf-ud-q4_k_xl")),
    ("Qwen3.6-35B-A3B-Q8_0.gguf", ("qwen3.6-35b-a3b", "q8_0-gguf")),
    ("meta-llama/Llama-3.3-70B-Instruct-FP8", ("llama-3.3-70b-instruct", "fp8")),
    ("qwen2.5-7b-instruct-gptq-int4", ("qwen2.5-7b-instruct", "gptq-int4")),
    ("qwen2.5-coder-32b@bf16", ("qwen2.5-coder-32b", "bf16")),
    ("x/model-4bit", ("model", "4bit")),
    ("deepseek/deepseek-r1:free", ("deepseek-r1", "")),
    # Версия, дата и размер описывают другую модель и остаются.
    ("deepseek-v4.1-flash-1017", ("deepseek-v4.1-flash-1017", "")),
    ("llama3.1:8b", ("llama3.1:8b", "")),
    ("gpt-oss-120b", ("gpt-oss-120b", "")),
    ("q4_k_m", ("q4_k_m", "")),
])
def test_canonical_name(name, expected):
    assert canonical_model(name) == expected


# --- усреднение -------------------------------------------------------------

def test_profile_averages_features_not_counts():
    a, b = [1, 2, 3] * 30, [5, 6] * 100
    mean = numbers.profile([(0.5, a), (0.5, b)])
    assert np.allclose(mean, (numbers.features(a) + numbers.features(b)) / 2)


def test_pool_gives_sources_equal_weight():
    many = [snap(1, n, samples={"s": [f"a{n}{k}" for k in range(4)]}) for n in range(5)]
    one = [snap(2, 9, samples={"s": ["b1", "b2"]})]
    for fp in (*many, *one):
        fp.probe_hashes["smp:s"] = "h"
    p = pool([many, one], "m")
    weights = [w for w, _ in p.number_runs["p0"]]
    assert sum(weights[:5]) == pytest.approx(0.5) and weights[5] == pytest.approx(0.5)
    assert len([t for t in p.samples["s"] if t.startswith("a")]) == len([t for t in p.samples["s"] if t.startswith("b")]) == 2


def test_pool_limits_runs_per_probe_not_per_snapshot():
    """Поздние прогоны из одних чисел не должны вытеснять ранние полные снимки."""
    full = snap(1, 0, samples={"s": ["текст"]})
    full.probe_hashes["smp:s"] = "h"
    p = pool([[full, *(snap(1, n) for n in range(1, 9))]], "m")
    assert p.samples["s"] == ["текст"] and len(p.number_runs["p0"]) == reference.MAX_RUNS


def test_pool_prefers_conditions_of_the_other_side():
    old, new = snap(1, 1), snap(1, 2)
    new.probe_hashes = {k: v + "!" for k, v in new.probe_hashes.items()}
    assert pool([[old, new]], "m").probe_hashes["num:p0"] == "p0!"
    assert pool([[old, new]], "m", like=old).probe_hashes["num:p0"] == "p0"


def test_correction_stays_reachable():
    th = corrected(Thresholds(), 100)
    assert th.numbers_min_prompts == th.numbers_same_prompts == 12 and 1 / 2 ** 11 < th.numbers_alpha < 0.01
    assert corrected(Thresholds(), 1).numbers_alpha == 0.01 and corrected(Thresholds(), 1).numbers_min_prompts == 8


# --- построение эталона -----------------------------------------------------

def test_trusted_reference_separates_model_from_provider():
    runs = [run(1, 0, "home", trusted=True), run(1, 1, "home", trusted=True), run(1, 2, "good"),
            run(1, 3, "wrapped", template=9), run(2, 4, "fake"), run(2, 5, "both", template=9)]
    ref = build(runs)
    assert ref.kind == "trusted" and ref.sources == [("home", "m")] and len(ref.runs) == 2
    verdicts = {p["provider"]: p["verdict"] for p in report(runs, "m")["providers"]}
    assert verdicts == {"good": "match", "wrapped": "serving", "fake": "model", "both": "unclear"}


def test_majority_replaces_missing_trusted():
    runs = [run(1, n, f"p{n}") for n in range(3)] + [run(2, 9, "fake")]
    ref = build(runs)
    assert ref.kind == "consensus" and ("fake", "m") not in ref.sources
    r = report(runs, "m")
    assert {p["provider"]: p["verdict"] for p in r["providers"]} == {"p0": "match", "p1": "match", "p2": "match", "fake": "model"}
    assert not r["reference"]["trusted"]


def test_many_runs_of_one_provider_are_one_vote():
    runs = [run(2, n, "loud") for n in range(6)] + [run(1, 10 + n, f"p{n}") for n in range(3)]
    ref = build(runs)
    assert ref.kind == "consensus" and ("loud", "m") not in ref.sources


def test_two_providers_never_blame_each_other():
    same = build([run(1, 1, "a"), run(1, 2, "b")])
    assert same.kind == "provisional" and len(same.sources) == 2
    runs = [run(1, 1, "a"), run(2, 2, "b")]
    r = report(runs, "m")
    assert r["reference"]["kind"] == "none" and {p["verdict"] for p in r["providers"]} == {"split"}
    assert "источники расходятся" in reference.render(r)


def test_provisional_reference_reports_difference_without_blame():
    ref = build([run(1, 1, "a"), run(1, 2, "b")])
    assert assess(ref, [run(2, 3, "c")])["verdict"] == "differs"


def test_single_pair_is_not_compared_with_itself():
    r = report([run(1, 1, "a")], "m")
    assert r["providers"][0]["verdict"] == "self"


def test_disagreeing_trusted_sources_are_not_averaged():
    runs = [run(1, 1, "a", trusted=True), run(1, 2, "a", trusted=True), run(2, 3, "b", trusted=True)]
    ref = build(runs)
    assert ref.sources == [("a", "m")] and ref.conflict == ["b / m"]
    assert "доверенные источники расходятся" in reference.render(report(runs, "m"))


def test_damaged_and_empty_runs_do_not_enter_reference():
    bad = run(1, 1, "a")
    bad.fp.samples = {f"s{n}": ["testing, testing, testing"] * 8 for n in range(8)}
    few = run(1, 2, "b", prompts=3)
    ref = build([bad, few, run(1, 3, "c")])
    assert ref.sources == [("c", "m")] and ref.excluded[bad.fp.id] == "ответы испорчены"
    assert "мало ответов" in ref.excluded[few.fp.id]


def test_outlier_does_not_shadow_the_others():
    runs = [run(1, 1, "home", trusted=True), run(2, 2, "home", trusted=True), run(1, 3, "home", trusted=True),
            run(1, 4, "home", trusted=True), run(3, 5, "cloud")]
    found = reference.outliers(runs)
    assert [(o["run"], o["signals"], o["compared_with"]) for o in found] == [(runs[1].fp.id, ["numbers"], 1)]
    assert f"доверенный прогон {runs[1].fp.id} не похож" in reference.render(report(runs, "m"))
    assert reference.outliers(runs[:1]) == reference.outliers(runs[4:]) == []


def test_unchecked_trusted_run_is_not_silent():
    """Другие условия сбора: молчание выглядело бы как успешная проверка."""
    runs = [run(1, 1, "home", trusted=True), run(1, 2, "home", trusted=True), run(2, 3, "home", trusted=True),
            run(2, 4, "home", trusted=True), run(1, 5, "home", trusted=True), run(1, 6, "home", trusted=True, prompts=3)]
    for r in runs[2:4]:
        r.fp.probe_hashes = {k: v + "!" for k, v in r.fp.probe_hashes.items()}
    found = reference.outliers(runs)
    assert [(o["run"], o["status"]) for o in found] == [(runs[2].fp.id, "unchecked"), (runs[5].fp.id, "unusable")]
    assert f"не с чем было сверить (1): {runs[2].fp.id}" in reference.render(report(runs, "m"))
    # Чужие условия самых новых прогонов не мешают сравнивать остальных провайдеров.
    pairs = report([*runs[:2], *runs[2:4], run(1, 7, "good"), run(2, 8, "fake")], "m")["providers"]
    assert {p["provider"]: p["verdict"] for p in pairs} == {"good": "match", "fake": "model"}


def test_outlier_names_different_builds():
    runs = [run(1, 1, "home", trusted=True), run(2, 2, "home", trusted=True)]
    runs[0].variant = "iq3_xxs"
    assert "сборки разные: не указана и iq3_xxs" in reference.describe_outlier(reference.outliers(runs)[0])


def test_warning_is_limited_to_new_runs(tmp_path, capsys):
    lib = ["--library", str(tmp_path)]
    with ObservationStore(database_path(tmp_path)) as store:
        for model, n in ((1, 1), (2, 2), (1, 3)):
            put(store, tmp_path, snap(model, n), "home", trusted=True)
        assert reference.trust_warnings(store, "m", ["1-3-x.test-m"]) == []
        assert len(reference.trust_warnings(store, "m", ["2-2-x.test-m"])) == len(reference.trust_warnings(store, "m")) == 1
    assert cli.main(["library", "trust", "1-3-x.test-m", "--note", "x", *lib]) == 0
    assert "не похож" not in capsys.readouterr().err
    assert cli.main(["models", "rebuild", *lib]) == 0
    assert "library trust 2-2-x.test-m --off" in capsys.readouterr().err
    assert cli.main(["library", "trust", "2-2-x.test-m", "--off", *lib]) == 0
    assert capsys.readouterr().err == ""


def test_collect_warns_about_unlike_trusted_run(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    assert collect(root, suite, "--trusted", "--probe-fraction", "1") == 0
    assert "не похож" not in capsys.readouterr().err
    for name, warned in (("alpha", False), ("beta", True)):
        assert cli.main(["collect", "--canonical", "alpha", "--root", str(root), "--model", f"local.{name}", "--canonical", "alpha", "--label", "x",
                         "--suite", str(suite), "--probe-fraction", "1", "--trusted", "-q"]) == 0
        assert ("не похож на прежние доверенные" in capsys.readouterr().err) is warned


def test_likeness_is_graded():
    """Сходство — шкала: повтор выше, чужая модель внизу, а не «отличается» в обоих случаях."""
    a, twin, other = (pool([[r.fp]], "m") for r in (run(1, 1, "a"), run(1, 2, "b"), run(3, 3, "c")))
    near, far = likeness.likeness(a, twin), likeness.likeness(a, other)
    assert near["band"] == "repeat" and far["band"] == "other" and near["index"] - far["index"] > 50
    assert near["index"] == likeness.likeness(twin, a)["index"]
    indexes = [float(np.interp(x, *zip(*likeness.SCALE["samples"]))) for x in (.005, .04, .1, .3)]
    assert [likeness.band(i) for i in indexes] == ["repeat", "sibling", "relative", "other"]
    other.probe_hashes = {}
    assert likeness.likeness(a, other) is None


def test_band_follows_shown_index(monkeypatch):
    """89,6 показывалось как 90, но со ступенью «60–90»."""
    monkeypatch.setitem(likeness.SCALE, "samples", ((0.0, 89.6), (1.0, 89.6)))
    for signal, value in (("_texts", 0.1), ("_logprobs", None), ("_numbers", None)):
        monkeypatch.setattr(likeness, signal, lambda *a, value=value: value)
    a, b = (pool([[run(1, n, "a").fp]], "m") for n in (1, 2))
    like = likeness.likeness(a, b)
    assert (like["index"], like["band"]) == (90, "repeat")


def test_other_tokenizer_caps_likeness():
    a, b = (pool([[run(1, n, "a").fp]], "m") for n in (1, 2))
    for fp in (a, b):
        fp.tokenizer_deltas = {f"t{n}": n for n in range(10)}
        fp.probe_hashes |= {f"tok:t{n}": "h" for n in range(10)}
    assert likeness.likeness(a, b)["band"] == "repeat"
    b.tokenizer_deltas = {k: v + 5 for k, v in b.tokenizer_deltas.items()}
    assert likeness.likeness(a, b)["band"] == "other"


def test_report_shows_problem_common_to_provider():
    wait = {"latency": {"ttft_ms": [20_000.0] * 2, "tps": [20.0] * 2, "total_ms": [30_000.0] * 2, "tps_source": "usage"}}
    runs = [run(1, 1, "home", trusted=True), run(1, 2, "slow", **wait), run(3, 3, "slow", canonical="n", **wait)]
    pair = next(p for p in report(runs, "m")["providers"] if p["provider"] == "slow")
    problem = next(p for p in pair["problems"] if p["code"] == "slow_first_token")
    assert pair["verdict"] == "serving" and (problem["other_models"], problem["other_models_checked"]) == (1, 1)


# --- отчёт о прогоне ---------------------------------------------------------

def about(runs, current):
    return reference.run_report([*runs, current], current.fp.id)


def test_run_report_first_same_and_changed():
    first = about([], run(1, 1, "a"))
    assert (first["level"], first["before"]["runs"], first["claimed"]) == ("info", 0, None)
    same = about([run(1, 1, "a")], run(1, 2, "a"))
    assert same["before"]["like"]["band"] == "repeat" and same["claimed"] is None
    assert "та же модель, что в прошлых прогонах" in same["conclusion"]
    assert "a / m [эта же пара, прошлых прогонов 1]" in reference.render_run(same) and "похожих нет" not in reference.render_run(same)
    changed = about([run(1, 1, "a"), run(1, 2, "a")], run(2, 3, "a"))
    assert changed["level"] == "warn" and "модель могла смениться" in changed["conclusion"]


def test_run_report_provider_does_not_confirm_itself():
    """Подмена, которая повторяется из прогона в прогон, всё равно видна по другим провайдерам."""
    others = [run(1, n, f"p{n}") for n in range(3)]
    r = about([*others, run(2, 5, "fake"), run(2, 6, "fake")], run(2, 7, "fake"))
    assert r["before"]["like"]["index"] > 60 and r["claimed"]["band"] == "other" and r["level"] == "warn"
    assert {x["provider"] for x in r["ranking"]} == {"p0", "p1", "p2"}
    assert "без доверенного прогона не видно" in r["conclusion"]


def test_run_report_confirms_claim_and_ranks_others():
    data = [run(1, 1, "home", trusted=True), run(3, 2, "x", canonical="n"), run(1, 4, "z", canonical="близнец")]
    r = about(data, run(1, 3, "prov"))
    assert r["level"] == "ok" and "похоже на заявленную модель" in r["conclusion"] and "не отделить" in r["conclusion"]
    assert r["claimed"]["trusted"] and r["ranking"][-1]["canonical"] == "n" and r["models"] == 2
    text = reference.render_run(r)
    assert "[заявленная модель, доверенный]" in text and "других моделей в тех же условиях" not in text
    assert "других моделей в тех же условиях в базе нет" in reference.render_run(about(data[:1], run(1, 3, "prov")))


def test_run_report_finds_model_behind_other_name():
    data = [run(1, 1, "home", trusted=True), run(2, 2, "home", trusted=True, canonical="cheap")]
    r = about(data, run(2, 3, "prov"))
    assert r["level"] == "warn" and "противоречит заявленному" in r["conclusion"] and "похожа на cheap" in r["conclusion"]
    assert r["ranking"][0]["canonical"] == "cheap" and "заявленная модель, доверенный" in reference.render_run(r)
    pair, = [p for p in report([*data, run(2, 3, "prov")], "m")["providers"] if p["provider"] == "prov"]
    assert pair["judgement"]["level"] == "warn"


def test_run_report_without_claimed_model_names_nearest():
    r = about([run(2, 1, "x", canonical="n"), run(3, 2, "x", canonical="k")], run(2, 3, "prov"))
    assert r["level"] == "info" and "больше всего похожа на n (x)" in r["conclusion"]
    r = about([run(3, 2, "x", canonical="k")], run(2, 3, "prov"))
    assert r["level"] == "info" and "ни родственных; ближайшая из чужих — k (x)" in r["conclusion"]


def test_same_mode_of_another_provider_beats_trusted_in_other_mode():
    """Домашний прогон с рассуждениями сверяется с провайдером в том же режиме, а не объявляется ненайденным."""
    data = [in_mode(run(1, 1, "home", trusted=True), OFF), in_mode(run(1, 2, "cloud"), MINIMAL)]
    r = about(data, in_mode(run(1, 3, "home", trusted=True), MINIMAL))
    assert r["level"] == "ok" and r["claimed"]["provider"] == "cloud"


OFF, MINIMAL = (bind_request_context({}, {}, mode=m)[1] for m in ("off", "minimal"))


def in_mode(r, context):
    r.fp.context_sha256 = context
    r.fp.probe_hashes = {k: v + context for k, v in r.fp.probe_hashes.items()}
    return r


def test_other_reasoning_mode_is_named_not_counted_as_difference():
    """Ответы в разных режимах не сравнить, и отчёт должен сказать это прямо, а не «данных мало»."""
    home = [in_mode(run(1, n, "home", trusted=True), OFF) for n in range(2)]
    cloud = [in_mode(run(1, n, "cloud"), MINIMAL) for n in (5, 6)]
    cloud[1].fp.tokenizer_baseline = 38
    cloud[1].fp.tokenizer_deltas["t0"] = 99
    r = about([*home, cloud[0]], cloud[1])
    text = reference.render_run(r)
    assert r["level"] == "info" and not r["ranking"]
    assert "токенизатор сходится в 5 из 6 проб (кроме t0); каждый запрос длиннее на 28 токенов" in text
    assert "снимите доверенную модель в обоих режимах: collect … --thinking both" in text
    assert "для точного сравнения" in reference.render(report([*home, *cloud], "m"))
    # Эталон в нужном режиме сразу делает пару сравнимой, а прежние прогоны не мешают.
    matched = in_mode(run(1, 9, "home", trusted=True), MINIMAL)
    r = about([*home, matched, cloud[0]], cloud[1])
    assert r["level"] == "ok" and r["claimed"]["trusted"] and not r["difference"]["across"]
    warning, = reference.outliers([*home, matched])
    assert "первый в этом режиме" in reference.describe_outlier(warning)
    # Чужой extra_body — не режим: что именно отличается, неизвестно.
    assert reference.across_modes(home[0].fp, in_mode(run(1, 1, "x"), "другой").fp) is None


def real(n, provider, requested, share, answers, *, tokens=0, canonical="m", trusted=False, extra=None):
    """Прогон с пробами набора default: answers — словарь ответов, share — в какой доле ответов модель рассуждала."""
    raw = {k: v for k, v in load_suite("default").probe_hashes().items() if k.split(":")[0] in ("tok", "smp")}
    hashes, context = bind_request_context(raw, extra or {}, mode=requested)
    smp = [k[4:] for k in raw if k.startswith("smp:")]
    fp = Fingerprint(id=f"{provider}-{n}", label=provider, created_at=f"2027-01-01T00:00:{n:02d}Z", suite_name="default",
                     suite_sha256="s", probe_hashes=hashes, context_sha256=context,
                     endpoint=EndpointInfo(base_url=f"https://{provider}.test/v1", model=canonical),
                     collection={"reasoning_share": share, "blank_policy": BLANK_POLICY},
                     tokenizer_deltas={k[4:]: i + 3 + tokens for i, k in enumerate(k for k in raw if k.startswith("tok:"))},
                     samples={p: [f"{answers} {p} вариант {(n + i) % 3}" for i in range(9)] for p in smp} if answers else {})
    return Run(fp, provider, canonical, canonical, trusted=trusted)


SHORT, LONG = "короткий прямой ответ модели про", "короткий, но обдуманный ответ модели про"


def test_runs_are_matched_by_behaviour_not_by_requested_parameter():
    """Провайдер проигнорировал «без рассуждений»: прогон сверяется с теми, где модель тоже рассуждала."""
    home = real(1, "home", "minimal", 1.0, LONG, trusted=True)
    r = about([home], real(2, "cloud", "minimal", 0.95, LONG))
    assert r["level"] == "ok" and r["claimed"]["band"] == "repeat" and r["mixed"] is None
    # Посторонний параметр запроса сравнению не мешает.
    plain = real(6, "home", "off", 0.0, SHORT, trusted=True)
    assert about([plain], real(3, "cloud", "as-is", 0.0, SHORT, extra={"top_k": 5}))["level"] == "ok"
    # Рассуждение без запаса токенов обрывает ответы: gpt-oss так расходился сам с собой на 0,29. Это не противоречие.
    for requested in ("off", "as-is"):
        r = about([home], real(7, "cloud", requested, 0.95, "обрывок"))
        assert r["level"] in ("likely", "info") and r["claimed"]["rough"] and "ответы обрываются" in r["conclusion"]
    r = about([home], real(4, "cloud", "minimal", 0.62, LONG))
    assert r["mixed"] == 0.62 and "рассуждала в 62% ответов" in reference.render_run(r)


def test_other_mode_still_confirms_family_and_catches_foreign_model():
    home = real(1, "home", "off", 0.0, SHORT, trusted=True)
    same = about([home], real(2, "cloud", "minimal", 1.0, LONG))
    assert same["level"] == "likely" and same["claimed"]["rough"] and "семейство то же" in same["conclusion"]
    assert "--thinking both" in reference.render_run(same)
    assert "--thinking both" not in reference.render_run(about([home], real(5, "home", "minimal", 1.0, LONG, trusted=True)))
    foreign = about([home], real(3, "cloud", "minimal", 1.0, LONG, tokens=7))
    assert foreign["level"] == "warn" and "другое семейство" in foreign["conclusion"]
    # Тексты разошлись, токенизатор общий: вывод осторожный.
    r = about([home], real(4, "cloud", "minimal", 1.0, "ZXQ 12345 !!"))
    assert r["claimed"]["band"] == "kin" and r["level"] == "info"


def test_run_without_answers_is_judged_by_tokenizer():
    home = real(1, "home", "off", 0.0, SHORT, trusted=True)
    for tokens, text in ((0, "сверен только токенизатор"), (7, "другое семейство")):
        r = about([home], real(2, "cloud", "off", 0.95, None, tokens=tokens))
        assert r["level"] == "warn" and "снимок ненадёжен" in r["conclusion"] and text in r["conclusion"]


def known(r, name):
    """Прогону достаётся токенизатор из встроенной таблицы."""
    r.fp.tokenizer_deltas = dict(zip(family.PROBES, family.TABLE[name]))
    return r


def test_name_is_checked_without_any_reference():
    """Второй прогон gpt-oss-120b: в базе сверить не с чем, но токенизатор известен."""
    o200k = "GPT-4o и gpt-oss (o200k)"
    r = about([], known(real(1, "kl", "off", 0.0, SHORT, canonical="gpt-oss-120b"), o200k))
    assert r["level"] == "likely" and "семейство соответствует имени: токенизатор GPT-4o" in r["conclusion"]
    r = about([], known(real(1, "x", "off", 0.0, SHORT, canonical="gpt-oss-120b"), "Qwen3.5+"))
    assert r["level"] == "warn" and "это токенизатор Qwen3.5+" in r["conclusion"]
    for name in ("gpt-pro-5.1", "gpt-oss-distill", "m"):  # имя ничего не обещает
        assert about([], known(real(1, "x", "off", 0.0, SHORT, canonical=name), "Qwen3.5+"))["name_check"] is None


def test_kin_is_named_before_nearer_foreign_model():
    """GigaChat 4 и 3 Pro: токенизатор общий, но отчёт называл ближайшей Qwen."""
    kin = real(1, "airu", "off", 0.0, SHORT, canonical="g-3")
    foreign = real(2, "home", "minimal", 1.0, LONG, canonical="q", tokens=7)
    r = about([kin, foreign], real(3, "airu", "minimal", 1.0, LONG, canonical="g-4"))
    text = reference.render_run(r)
    assert r["level"] == "info" and "родственная — g-3 (airu)" in r["conclusion"] and "токенизатор совпал в" in r["conclusion"]
    assert "другая модель (" not in text
    assert "похожих нет, ближайшая:" in reference.render_run(about([foreign], real(3, "airu", "minimal", 1.0, LONG, canonical="g-4")))


def test_repeat_of_pair_is_not_called_unfound():
    """Повтор gpt-oss-120b у того же провайдера: сходство 100, а отчёт писал «похожих нет»."""
    data = [real(1, "kl", "minimal", 1.0, LONG), real(2, "x", "minimal", 1.0, "ZXQ 12345 !!", canonical="n", tokens=7)]
    r = about(data, real(3, "kl", "minimal", 1.0, LONG))
    assert r["level"] == "info" and "независимо подтвердить нечем" in r["conclusion"] and "ближайшая из чужих" not in r["conclusion"]
    assert r["own"]["band"] == "repeat" and r["claimed"] is None  # сам себя провайдер не подтверждает
    pair, = report([*data, real(3, "kl", "minimal", 1.0, LONG)], "m")["providers"]
    assert "та же модель, что в прошлых прогонах" in pair["judgement"]["conclusion"]
    # Доверенная пара и так сверяется с собой: второй раз в списке её нет.
    home = [real(n, "home", "off", 0.0, SHORT, trusted=True) for n in (1, 2)]
    assert "эта же пара" not in reference.render_run(about(home[:1], home[1]))


def test_short_run_id(tmp_path, capsys):
    db = database_path(tmp_path)
    ids = ["a-20270101T000000Z-aaaaaa", "b-20270101T000000Z-bbbbbb", "c-20270101T000000Z-bbbbbb", "свой-id"]
    with ObservationStore(db) as store:
        for n, i in enumerate(ids):
            fp = snap(1, n + 1)
            fp.id, fp.created_at = i, f"2027-01-01T00:00:0{n}Z"
            put(store, tmp_path, fp, "p")
        assert [store.resolve_run(x) for x in ("aaaaaa", "AAAAAA", ids[1], "свой-id", "last")] == [ids[0], ids[0], ids[1], ids[3], ids[3]]
        with pytest.raises(StorageError, match="несколько прогонов.*b-2027.*c-2027"):
            store.resolve_run("bbbbbb")
        with pytest.raises(StorageError, match="команда history"):
            store.resolve_run("cccccc")
    lib = ["--library", str(tmp_path)]
    assert cli.main(["history", "m", *lib]) == 0
    out = capsys.readouterr().out
    assert "  aaaaaa  " in out and "  свой-id  " in out
    assert cli.main(["report", "--run", "aaaaaa", *lib]) == cli.main(["library", "trust", "aaaaaa", *lib]) == 0
    with ObservationStore(db) as store:
        assert [r["id"] for r in store.runs() if r["trusted"]] == [ids[0]]


def test_custom_suite_keeps_strict_hashes():
    fp = real(1, "home", "off", 0.0, SHORT).fp
    fp.probe_hashes = {"smp:своя": bound_hash("своя проба", fp.context_sha256), "base:baseline": "b"}
    assert conditions.by_observation(fp).probe_hashes == fp.probe_hashes


def test_collect_both_modes(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    assert collect(root, suite, "--probe-fraction", "1", "--thinking", "both") == 0
    assert "прогон 2 не нужен: модель и без параметров отвечает сразу" in capsys.readouterr().out
    done = []

    async def one(a, thinking):
        done.append(thinking)
        return real(1, "home", "off", share, SHORT).fp.model_copy(update={"collection": {"reasoning_share": share, "thinking_via": "x"}, "summary": {"thinking": {"mode": "minimal" if share else "off"}}})
    monkeypatch.setattr(cli, "_collect_one", one)
    for share, expected in ((0.0, ["auto", "minimal"]), (1.0, ["auto"])):
        done.clear()
        assert collect(root, suite, "--thinking", "both") == 0 and done == expected
    assert collect(root, suite, "--thinking", "both", "--out", str(tmp_path / "x.json")) == 1
    assert collect(root, suite, "--thinking", "both", "--extra-body", '{"enable_thinking": true}') == 1


def test_one_tokenizer_probe_does_not_accuse_the_model():
    """У pvapi одна проба менялась от прогона к прогону: за адресом разные узлы."""
    for changed, verdict in ((1, "serving"), (2, "model")):
        other = run(1, 5, "cloud")
        for n in range(changed):
            other.fp.tokenizer_deltas[f"t{n}"] = 99
        pair, = report([run(1, 1, "home", trusted=True), other], "m")["providers"]
        assert pair["verdict"] == verdict


def test_failed_run_does_not_speak_for_the_pair():
    bad = run(1, 5, "cloud", prompts=0)
    bad.fp.tokenizer_deltas = {k: 99 for k in bad.fp.tokenizer_deltas}
    pair, = report([run(1, 1, "home", trusted=True), bad, run(1, 6, "cloud")], "m")["providers"]
    assert pair["verdict"] == "match" and pair["runs"] == 2


def test_edge_whitespace_is_not_a_difference():
    plain = {"s": ["Ответ модели.", "Другой ответ."]}
    spaced = {"s": ["\n\n" + t for t in plain["s"]]}
    assert stats.distribution_similarity(plain, spaced) == stats.distribution_similarity(plain, plain)


def test_run_report_with_unusable_snapshots():
    bad = run(1, 1, "a", prompts=3)
    r = about([run(1, 2, "b")], bad)
    assert r["level"] == "warn" and "снимок ненадёжен" in r["conclusion"]
    assert about([bad], run(1, 3, "a"))["before"]["runs"] == 0


def test_cli_collect_prints_report_and_report_run(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    assert collect(root, suite, "--probe-fraction", "1") == 0
    assert "в базе нет снимков с общими пробами" in capsys.readouterr().out
    assert collect(root, suite, "--probe-fraction", "1") == 0
    assert "[эта же пара, прошлых прогонов 1]" in capsys.readouterr().out
    assert collect(root, suite, "--probe-fraction", "1", "--no-report") == 0
    assert "сходство с накопленными" not in capsys.readouterr().out
    lib = ["--library", str(root / "fingerprints")]
    with ObservationStore(database_path(root / "fingerprints")) as store:
        run_id = store.runs()[0]["id"]
    assert cli.main(["report", "--run", run_id, "--json", *lib]) == 0
    before = json.loads(capsys.readouterr().out)["before"]
    assert before["runs"] == 2 and before["like"]["band"] == "repeat" and before["serving"] == []
    assert cli.main(["report", *lib]) == cli.main(["report", "alpha", "--run", run_id, *lib]) == 1
    assert cli.main(["report", "--run", "нет", *lib]) == 1


def test_broken_report_does_not_break_collecting(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    monkeypatch.setattr(reference, "run_report", lambda *a, **k: 1 / 0)
    assert collect(root, suite) == 0
    assert "отчёт о сходстве не построен: ZeroDivisionError" in capsys.readouterr().err


# --- журнал ------------------------------------------------------------------

def put(store, tmp_path, fp, provider, trusted=False):
    path = fp.save(tmp_path / f"{fp.id}.json")
    store.start_run(fp.id, provider=provider, base_url=fp.endpoint.base_url, model=fp.endpoint.model,
                    requested_model=fp.endpoint.model, label=fp.label, trusted=trusted)
    store.complete_run(fp.id, fp, path)


def test_reference_is_versioned_and_recalculated_only_on_change(tmp_path):
    with ObservationStore(database_path(tmp_path)) as store:
        put(store, tmp_path, snap(1, 1, name="v/m"), "a")
        assert reference.refresh(store, "m") and not reference.refresh(store, "m")
        put(store, tmp_path, snap(1, 2, name="m-q4_k_m"), "b")
        assert reference.refresh(store, "m")
        m, = store.models()
        assert m["model"] == "m" and m["reference"]["versions"] == 2 and m["reference"]["runs_count"] == 2
        assert {(a["alias"], a["variant"]) for a in m["aliases"]} == {("v/m", ""), ("m-q4_k_m", "q4_k_m")}
        assert m["reference"]["parameters"]["spread"]["numbers"]["n"] == 1
        store.set_trust(["1-1-x.test-v-m"], True, "веса")
        assert reference.refresh(store, "m") and store.models()[0]["reference"]["kind"] == "trusted"
        with pytest.raises(StorageError, match="нет"):
            store.set_trust(["unknown"], True)


def test_history_keeps_builds_apart(tmp_path):
    with ObservationStore(database_path(tmp_path)) as store:
        put(store, tmp_path, snap(1, 1, name="m-q4_k_m"), "a")
        put(store, tmp_path, snap(1, 2, name="m-q8_0"), "a")
        assert [(r["model"], r["canonical"]) for r in store.runs()] == [("m-q4_k_m", "m"), ("m-q8_0", "m")]


def test_builds_behind_one_name_are_separate_sources():
    """Локальный сервер под именем default раздаёт то одну сборку, то другую: усреднять их вместе нельзя."""
    runs = [run(1, 1, "home"), run(2, 2, "home")]
    runs[0].variant, runs[1].variant = "iq3_xxs", "q4_k_m"
    r = reference.run_report(runs, runs[1].fp.id)
    assert r["before"]["runs"] == 0 and r["claimed"]["band"] == "other"
    assert build(runs).kind == "none" and r["alias"] == "m [q4_k_m]"


def test_link_applies_to_future_providers_unless_limited(tmp_path):
    with ObservationStore(database_path(tmp_path)) as store:
        put(store, tmp_path, snap(1, 1, name="m-35b"), "a")
        put(store, tmp_path, snap(1, 2, name="n-35b"), "a")
        assert store.link_model("m-35b", "m-35b-a3b") == {"m-35b", "m-35b-a3b"}
        store.link_model("n-35b", "other", "a")
        put(store, tmp_path, snap(1, 3, name="v/m-35b-fp8"), "b")
        put(store, tmp_path, snap(1, 4, name="n-35b"), "b")
        assert {(r["provider"], r["model"]): r["canonical"] for r in store.runs()} == {
            ("a", "m-35b"): "m-35b-a3b", ("b", "v/m-35b-fp8"): "m-35b-a3b", ("a", "n-35b"): "other", ("b", "n-35b"): "n-35b"}
        assert store.resolve_model("V/M-35B-FP8") == "m-35b-a3b" and store.resolve_model("нет") is None
        with pytest.raises(StorageError, match="в журнале нет"):
            store.link_model("zzz", "m")


def as_v2(path, names):
    """База прежней версии: каноническим именем служило имя у провайдера."""
    downgrade(path, 2)
    with closing(sqlite3.connect(path)) as db, db:
        for alias, name in names.items():
            db.execute("INSERT OR IGNORE INTO models(canonical_name) VALUES (?)", (name,))
            model_id = db.execute("SELECT id FROM models WHERE canonical_name=?", (name,)).fetchone()[0]
            db.execute("UPDATE runs SET model_id=? WHERE requested_model=?", (model_id, alias))
            db.execute("UPDATE model_aliases SET model_id=? WHERE alias=?", (model_id, alias))


def test_old_database_gets_canonical_names(tmp_path):
    path = database_path(tmp_path)
    with ObservationStore(path) as store:
        put(store, tmp_path, snap(1, 1, name="v/m"), "a")
        put(store, tmp_path, snap(1, 2, name="m-iq3_xxs"), "home")
        put(store, tmp_path, snap(1, 3, name="custom"), "b")
    as_v2(path, {"v/m": "v/m", "m-iq3_xxs": "m-iq3_xxs", "custom": "ручная"})
    sent = tmp_path / "sent.sqlite3"
    shutil.copy(path, sent)
    before = sent.read_bytes()
    with ObservationStore(sent, copy=True) as store:
        assert [m["model"] for m in store.models()] == ["m", "ручная"]
    assert sent.read_bytes() == before
    with ObservationStore(path) as store:
        assert {r["model"]: r["canonical"] for r in store.runs()} == {"v/m": "m", "m-iq3_xxs": "m", "custom": "ручная"}
        assert store._db().execute("PRAGMA foreign_key_check").fetchall() == []


def test_cli_collect_updates_reference(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    for _ in range(2):
        assert cli.main(["collect", "--canonical", "alpha", "--root", str(root), "--model", "local.alpha", "--label", "alpha", "--suite", str(suite),
                         "--probe-fraction", "1", "--trusted", "-q"]) == 0
    lib = ["--library", str(root / "fingerprints")]
    capsys.readouterr()
    assert cli.main(["models", "list", "--json", *lib]) == 0
    m, = json.loads(capsys.readouterr().out)
    assert m["reference"]["kind"] == "trusted" and m["reference"]["runs_count"] == m["reference"]["versions"] == 2
    assert cli.main(["report", "alpha", "--json", *lib]) == 0
    assert len(json.loads(capsys.readouterr().out)["reference"]["runs"]) == 2
    assert cli.main(["report", "нет такой", *lib]) == 1


def collect(root, suite, *extra):
    return cli.main(["collect", "--canonical", "alpha", "--root", str(root), "--model", "local.alpha", "--label", "alpha", "--suite", str(suite), "-q", *extra])


def test_cli_canonical_belongs_to_the_run(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    for name in ("Qwen/Qwen3.8-27B-IQ3_XXS", "qwen3.8-27b-q4_k_m", "other"):  # сервер раздаёт разные модели под одним именем
        assert collect(root, suite, "--canonical", name) == 0
    assert "каноническая модель: qwen3.8-27b\n" in capsys.readouterr().out
    with ObservationStore(database_path(root / "fingerprints")) as store:
        assert [r["canonical"] for r in store.runs()] == ["qwen3.8-27b", "qwen3.8-27b", "other"]
        assert [r["variant"] for r in store.model_runs()] == ["iq3_xxs", "q4_k_m", ""]
        assert {m["model"]: m["aliases"][0]["runs"] for m in store.models()} == {"other": 1, "qwen3.8-27b": 2}
        assert store.link_model("alpha", "third") == {"other", "third"}
        assert [r["canonical"] for r in store.runs()] == ["qwen3.8-27b", "qwen3.8-27b", "third"]
    # Имя и сборка хранятся и в JSON, поэтому не теряются при импорте в другую базу.
    assert cli.main(["library", "import", str(root / "fingerprints"), "--library", str(tmp_path / "new")]) == 0
    with ObservationStore(database_path(tmp_path / "new")) as store:
        assert sorted((r["canonical"], r["variant"]) for r in store.model_runs()) == [
            ("other", ""), ("qwen3.8-27b", "iq3_xxs"), ("qwen3.8-27b", "q4_k_m")]


def test_cli_canonical_is_required_and_label_is_not(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    args = ["collect", "--root", str(root), "--model", "local.alpha", "--suite", str(suite), "-q"]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "--canonical" in capsys.readouterr().err and not (root / "fingerprints").exists()
    for _ in range(2):
        assert cli.main([*args, "--canonical", "m"]) == 0
    files = sorted((root / "fingerprints").glob("*.json"))
    assert len(files) == 2 and all(f.name.startswith("local-alpha-20") for f in files)
    with ObservationStore(database_path(root / "fingerprints")) as store:
        assert {r["label"] for r in store.runs()} == {"local-alpha"}
        assert [tuple(r) for r in store.conn.execute("SELECT pair, model, runs FROM pairs")] == [("local-alpha", "m", 2)]


@pytest.mark.parametrize("provider, model, label", [
    ("airu", "qwen/qwen3.8-flash", "airu-qwen-qwen3.8-flash"),
    ("http://127.0.0.1:8002/v1", "qwen", "127.0.0.1-8002-qwen"),
])
def test_default_label(provider, model, label):
    assert default_label(provider, model) == label


@pytest.mark.parametrize("bad", ["", "  ", "a\nb", "vendor/", "x" * 121])
def test_cli_rejects_bad_canonical_before_collecting(tmp_path, monkeypatch, bad):
    root, suite = _cli_root(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        collect(root, suite, "--canonical", bad)
    assert not (root / "fingerprints").exists()


def test_explicit_canonical_keeps_general_link(tmp_path):
    with ObservationStore(database_path(tmp_path)) as store:
        put(store, tmp_path, snap(1, 1, name="m-35b"), "a")
        store.link_model("m-35b", "m-35b-a3b")
        store.start_run("again", provider="a", base_url="https://a.test/v1", model="m-35b", requested_model="m-35b",
                        label="l", trusted=False, canonical="m-35b-a3b")
        put(store, tmp_path, snap(1, 2, name="m-35b"), "b")
        assert {r["canonical"] for r in store.runs()} == {"m-35b-a3b"}


def test_import_with_canonical(tmp_path):
    path = snap(1, 1, name="default").save(tmp_path / "a.json")
    with ObservationStore(database_path(tmp_path / "lib")) as store:
        assert store.import_file(path, "home", "m-q8_0") == "m"


def test_failed_recalculation_keeps_the_run(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    monkeypatch.setattr(reference, "build", lambda *a, **k: 1 / 0)
    assert cli.main(["collect", "--canonical", "alpha", "--root", str(root), "--model", "local.alpha", "--label", "alpha", "--suite", str(suite), "-q"]) == 0
    assert "эталон модели не пересчитан" in capsys.readouterr().err
    with ObservationStore(database_path(root / "fingerprints")) as store:
        assert store.runs()[0]["status"] == "complete"


def test_cli_import_trust_and_report(tmp_path, capsys):
    src, lib = tmp_path / "in", ["--library", str(tmp_path / "lib")]
    fps = [snap(1, 1, url="https://home.test/v1", name="m-iq3_xxs"), snap(2, 2, url="https://cloud.test/v1")]
    for fp, name in zip(fps, ("m-iq3_xxs", "")):
        fp.canonical_model = name
        fp.save(src / f"{fp.id}.json")
    (src / "broken.json").write_text("{}")
    assert cli.main(["library", "import", str(src / f"{fps[1].id}.json"), *lib]) == 1
    assert "задайте --canonical, например m" in capsys.readouterr().err  # угадывать имя нельзя
    fps[1].canonical_model = "m"
    fps[1].save(src / f"{fps[1].id}.json")
    assert cli.main(["library", "import", str(src), *lib]) == 1
    assert "добавлено снимков 2" in capsys.readouterr().out
    assert cli.main(["library", "import", str(src / f"{fps[0].id}.json"), *lib]) == 0
    assert "уже были в журнале 1" in capsys.readouterr().out
    assert cli.main(["library", "trust", fps[0].id, "--note", "веса", *lib]) == 0
    capsys.readouterr()
    assert cli.main(["report", "m", *lib]) == 0
    out = capsys.readouterr().out
    assert "противоречит заявленному" in out and "сходство" in out
    # Файл базы команды чтения не меняют, а команды изменения меняют.
    db = tmp_path / "x.sqlite3"
    shutil.copy(tmp_path / "lib" / "observations.sqlite3", db)
    before = db.read_bytes()
    assert cli.main(["report", "m", "--library", str(db)]) == cli.main(["models", "list", "--library", str(db)]) == 0
    assert db.read_bytes() == before
    assert cli.main(["library", "trust", fps[0].id, "--off", "--library", str(db)]) == 0
    with ObservationStore(db, copy=True) as store:
        assert not any(r["trusted"] for r in store.runs())
