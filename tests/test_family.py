"""Семейство по токенизатору и справочный вывод relation."""
from __future__ import annotations

import itertools
import json

import pytest

from backend_fingerprint import cli, stats
from backend_fingerprint.collector import bind_request_context
from backend_fingerprint.compare import compare, render_report
from backend_fingerprint.family import PROBES, TABLE, classify, describe_family, family_name, rank_families, same_family
from backend_fingerprint.fingerprint import EndpointInfo, Fingerprint
from backend_fingerprint.probes import load_suite
from conftest import collect_sync


def snapshot(family: str, *, mode: str = "off", fid: str = "x", **changes) -> Fingerprint:
    deltas = {**dict(zip(PROBES, TABLE[family])), "special_tokens": 22, "korean_arabic_hindi": 15, **changes}
    raw = {k: v for k, v in load_suite("default").probe_hashes().items() if k.startswith("tok:")}
    hashes, context = bind_request_context(raw, {}, mode=mode)
    return Fingerprint(id=fid, label=fid, trusted=True, created_at="2026-12-29T00:00:00Z", suite_name="default",
                       suite_sha256="0" * 64, endpoint=EndpointInfo(base_url="http://x/v1", model="m"),
                       probe_hashes=hashes, context_sha256=context, tokenizer_deltas=deltas, planned_probes={"tok": 16})


@pytest.mark.parametrize("family", TABLE)
def test_each_tokenizer_is_recognised(family):
    fp = snapshot(family)
    assert family_name(fp) == family
    best = rank_families(fp)[0]
    assert best["accuracy"] == 1.0 and best["mismatches"] == []
    assert "точность 100%" in describe_family(fp)


def test_weighted_accuracy_describes_server_difference_without_softening_status():
    # Наблюдение pvapi: токенизатор Qwen3.5+, но whitespace соответствует другому шаблону.
    fp = snapshot("Qwen3.5+", whitespace=10)
    best = rank_families(fp)[0]
    assert family_name(fp) == "Qwen3.5+" and best["status"] == "same"
    assert best["accuracy"] == pytest.approx(80 / 82)
    assert best["mismatches"] == [{"probe": "whitespace", "candidate": 10, "reference": 6}]
    assert "13 из 14 проб, точность 98%" in describe_family(fp)


def test_weighted_ranking_breaks_raw_match_tie():
    # Четыре высокоинформативных признака изменены: по числу совпадений Llama и GPT-4 равны.
    fp = snapshot("Llama 3.x", cjk=23, diacritics=24, emoji_zwj=35, rare_english=20)
    rows = rank_families(fp)
    assert rows[0]["family"] == "Llama 3.x" and rows[1]["family"] == "GPT-4 (cl100k)"
    assert rows[0]["matched"] == rows[1]["matched"] == 10
    assert rows[0]["accuracy"] == pytest.approx(52 / 82)
    assert rows[1]["accuracy"] == pytest.approx(51 / 82)
    assert family_name(fp) is None and "приблизительное совпадение" in describe_family(fp)


def test_table_rows_are_separated():
    close = {frozenset(p) for p in itertools.combinations(TABLE, 2)
             if classify(sum(x == y for x, y in zip(TABLE[p[0]], TABLE[p[1]])), len(PROBES)) != "different"}
    assert close == {frozenset({"Gemma 2", "Gemma 3"})}
    assert classify(10, 14) == "unclear"


def test_server_dependent_probes_and_mode_do_not_matter():
    a = snapshot("Qwen3.5+", mode="off")
    b = snapshot("Qwen3.5+", mode="as-is", special_tokens=38, korean_arabic_hindi=11)
    assert not set(a.probe_hashes.values()) & set(b.probe_hashes.values())
    assert same_family(a, b)[:3] == ("same", 14, 14)
    rep = compare(snapshot("Qwen3.5+", special_tokens=38), a)
    assert "зависящие от сервера" in rep.check("tokenizer").detail


def test_different_family_and_few_probes():
    a, b = snapshot("Llama 3.x"), snapshot("Qwen3.5+", fid="y")
    assert compare(a, b).relation == "different_family"
    a.tokenizer_deltas = {k: a.tokenizer_deltas[k] for k in PROBES[:7]}
    assert same_family(a, b)[0] == "unknown" and family_name(a) is None
    assert "недостаточно проб" in describe_family(a)


def test_foreign_suite_is_not_matched_against_table(suite):
    assert rank_families(collect_sync("alpha", suite, label="a", seed=1)) == []


def with_answers(fp: Fingerprint, source: Fingerprint) -> Fingerprint:
    fp.logprobs, fp.samples, fp.capabilities = source.logprobs, source.samples, source.capabilities
    fp.probe_hashes |= {k: v for k, v in source.probe_hashes.items() if k.startswith(("lp:", "smp:"))}
    return fp


def test_relation_separates_model_from_family(suite):
    ref = with_answers(snapshot("Llama 3.x", fid="ref"), collect_sync("alpha", suite, label="r", seed=1))
    same = with_answers(snapshot("Llama 3.x"), collect_sync("alpha", suite, label="s", seed=2))
    other = with_answers(snapshot("Llama 3.x"), collect_sync("beta", suite, label="o", seed=2))
    assert (compare(same, ref).relation, compare(same, ref).verdict) == ("same_model", "pass")
    rep = compare(other, ref)
    assert (rep.relation, rep.verdict) == ("same_family", "fail")
    assert "то же семейство" in render_report(rep)


def grid(step: float) -> list[dict[str, float]]:
    return [{f"t{i}": -0.1234567 - ((i * 37 + n * 11) % 90) * step for i in range(20)} for n in range(10)]


def test_logit_step():
    assert stats.precision_hint(stats.logit_step(grid(1 / 16))) == "BF16"
    assert stats.precision_hint(stats.logit_step(grid(1 / 128))) == "FP16"
    torn = [{"\ufffd": -0.0063, **{k: v - 0.0011 for k, v in d.items()}} for d in grid(1 / 16)[:3]]
    assert stats.precision_hint(stats.logit_step(grid(1 / 16) + torn)) == "BF16"
    assert stats.logit_step(grid(0.0123457)) is None and stats.logit_step(grid(1 / 16)[:2]) is None


def test_family_command(tmp_path, capsys):
    path = snapshot("Llama 3.x").save(tmp_path / "f.json")
    assert cli.main(["family", str(path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["family"] == out["best_family"] == "Llama 3.x" and out["ranking"][0]["matched"] == 14
    assert out["ranking"][0]["accuracy"] == 1.0 and "точность 100%" in out["match"]
    assert cli.main(["family", str(path)]) == 0 and "14/14  100%  Llama 3.x" in capsys.readouterr().out
