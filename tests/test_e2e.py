"""Сквозные сценарии на фейковом провайдере."""
import math

import numpy as np
import pytest

from conftest import collect_sync
from backend_fingerprint.compare import Thresholds, check_logprobs, compare, identify
from backend_fingerprint.fingerprint import Fingerprint, Library


@pytest.fixture(scope="module")
def ref_alpha():
    from backend_fingerprint.probes import Suite
    from conftest import SMALL_SUITE
    return collect_sync("alpha", Suite.model_validate(SMALL_SUITE), label="alpha@bf16", seed=1, trusted=True)


def _cmp(cand, ref):
    return compare(cand, ref, rng=np.random.default_rng(0))


def test_fingerprint_contents(ref_alpha):
    fp = ref_alpha
    assert fp.capabilities["logprobs"] is True
    assert len(fp.tokenizer_deltas) == 6
    assert all(len(v) == 3 for v in fp.logprobs.values()) and len(fp.logprobs) == 12
    assert all(len(v) == 24 for v in fp.samples.values())
    assert len(fp.latency.tps) == 2 and fp.capabilities["stream_usage"] is True
    assert not fp.errors


def test_same_model_passes(ref_alpha, suite):
    cand = collect_sync("alpha", suite, label="cand", seed=2)
    rep = _cmp(cand, ref_alpha)
    assert rep.verdict == "pass", rep.model_dump_json(indent=2)


def test_quantized_detected_by_logprobs(ref_alpha, suite):
    cand = collect_sync("alpha-q", suite, label="cand", seed=3)
    rep = _cmp(cand, ref_alpha)
    assert rep.check("tokenizer").status == "pass"
    assert rep.check("logprobs").status == "fail"
    assert rep.verdict == "fail"


def test_partial_substitution_is_detected(ref_alpha, suite):
    cand = collect_sync("alpha-mix", suite, label="cand", seed=13)
    rep = _cmp(cand, ref_alpha)
    assert rep.check("tokenizer").status == "pass"
    assert rep.check("logprobs").status == "fail", rep.model_dump_json(indent=2)
    assert rep.verdict == "fail"


def test_hidden_system_prompt_warns(ref_alpha, suite):
    cand = collect_sync("alpha-sys", suite, label="cand", seed=4)
    tok = _cmp(cand, ref_alpha).check("tokenizer")
    assert tok.status == "warn"
    assert tok.metrics["template_overhead_delta"] == 17


def test_other_family_fails_tokenizer(ref_alpha, suite):
    cand = collect_sync("beta", suite, label="cand", seed=5)
    rep = _cmp(cand, ref_alpha)
    assert rep.check("tokenizer").status == "fail"
    assert rep.check("mmd").status == "fail"
    assert rep.verdict == "fail"


def test_identify_ranks_true_model_first(ref_alpha, suite, tmp_path):
    ref_beta = collect_sync("beta", suite, label="beta@bf16", seed=6, trusted=True)
    lib = Library({ref_alpha.id: ref_alpha, ref_beta.id: ref_beta})
    cand = collect_sync("beta", suite, label="unknown", seed=7)
    ranking = identify(cand, lib)
    assert ranking[0]["label"] == "beta@bf16"
    assert ranking[0]["distance"] < ranking[1]["distance"]


def test_no_logprobs_on_candidate_warns(ref_alpha, suite):
    cand = collect_sync("alpha", suite, label="cand", seed=8)
    cand.capabilities["logprobs"] = False
    cand.logprobs = {}
    assert _cmp(cand, ref_alpha).check("logprobs").status == "warn"


def test_suite_param_change_excludes_probes(ref_alpha, suite):
    s2 = suite.model_copy(deep=True)
    s2.sampling.temperature = 0.7
    cand = collect_sync("alpha", s2, label="cand", seed=9)
    assert _cmp(cand, ref_alpha).check("mmd").status == "skip"


def test_roundtrip(ref_alpha, tmp_path):
    p = ref_alpha.save(tmp_path / "x.json")
    assert Fingerprint.load(p).model_dump() == ref_alpha.model_dump()


def test_extra_body_is_part_of_comparison_context(ref_alpha, suite):
    cand = collect_sync("alpha", suite, label="cand", seed=10,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    rep = _cmp(cand, ref_alpha)
    assert rep.check("logprobs").status == "skip"
    assert rep.check("mmd").status == "skip"
    assert rep.verdict == "inconclusive"
    assert any("request context" in w for w in rep.warnings)


def test_incomplete_candidate_cannot_silently_pass_logprobs(ref_alpha, suite):
    cand = collect_sync("alpha", suite, label="cand", seed=11)
    for key in list(cand.logprobs)[6:]:
        cand.logprobs.pop(key)
        cand.probe_hashes.pop(f"lp:{key}")
    cand.errors.append("lp: synthetic incomplete collection")
    rep = _cmp(cand, ref_alpha)
    assert rep.check("logprobs").status == "skip"
    assert rep.check("collection").status == "warn"
    assert rep.verdict == "warn"


def test_near_tie_argmax_flip_is_not_hard_fail(ref_alpha):
    candidate = ref_alpha.model_copy(deep=True)
    reference = ref_alpha.model_copy(deep=True)
    probe = next(iter(reference.logprobs))
    reference.logprobs[probe] = [
        {"a": math.log(0.5001), "b": math.log(0.4999)} for _ in range(3)
    ]
    candidate.logprobs[probe] = [
        {"a": math.log(0.4999), "b": math.log(0.5001)} for _ in range(3)
    ]
    result = check_logprobs(candidate, reference, Thresholds())
    assert result.status == "pass"
    assert result.metrics["top1_agreement"] < 1.0


def test_untrusted_reference_is_inconclusive(ref_alpha, suite):
    cand = collect_sync("alpha", suite, label="cand", seed=12)
    untrusted = ref_alpha.model_copy(deep=True)
    untrusted.trusted = False
    assert _cmp(cand, untrusted).verdict == "inconclusive"
