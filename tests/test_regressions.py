"""Регрессионные тесты на ошибки, найденные при ревью 0.2.0."""
import random

import numpy as np
import pytest

from conftest import SMALL_SUITE, collect_sync
from backend_fingerprint.compare import check_endpoint_metadata, compare
from backend_fingerprint.probes import Suite


@pytest.fixture(scope="module")
def ref():
    return collect_sync("alpha", Suite.model_validate(SMALL_SUITE), label="alpha@bf16", seed=1, trusted=True)


def test_subset_audit_of_same_model_passes(ref, suite):
    """Счётчики observed_models зависят от числа запросов и не должны давать warn."""
    cand = collect_sync("alpha", suite.subset(0.5, random.Random(5)), label="cand", seed=2)
    rep = compare(cand, ref, rng=np.random.default_rng(0))
    assert rep.check("endpoint_metadata").status == "pass"
    assert rep.verdict == "pass", rep.model_dump_json(indent=2)


def test_mixed_backends_inside_snapshot_warn(ref):
    cand = ref.model_copy(deep=True)
    cand.observed_models = {"qwen-32b": 40, "qwen-7b": 12}
    assert check_endpoint_metadata(cand, ref).status == "warn"


def test_model_names_not_compared_across_endpoints(ref):
    cand = ref.model_copy(deep=True)
    cand.endpoint = cand.endpoint.model_copy(update={"base_url": "https://provider.example/v1", "model": "qwen-coder"})
    cand.observed_models = {"qwen-coder": 10}
    res = check_endpoint_metadata(cand, ref)
    assert res.status == "pass" and res.metrics["same_endpoint"] is False


def test_provider_without_logprobs_is_not_a_collection_error(suite):
    ref_nolp = collect_sync("alpha-nolp", suite, label="alpha-nolp", seed=1, trusted=True)
    assert ref_nolp.capabilities["logprobs"] is False
    assert not ref_nolp.errors and ref_nolp.notices
    cand = collect_sync("alpha-nolp", suite, label="cand", seed=2)
    rep = compare(cand, ref_nolp, rng=np.random.default_rng(0))
    assert rep.check("collection").status == "pass"
    assert rep.check("logprobs").status == "skip"
    assert rep.verdict == "pass", rep.model_dump_json(indent=2)


def test_tokens_with_equal_text_are_summed():
    """Части эмодзи приходят с пустым текстом: раньше оставался только последний, самый слабый."""
    import math

    from backend_fingerprint.collector import parse_top_logprobs

    top = [{"token": "", "logprob": math.log(0.6)}, {"token": "Monday", "logprob": math.log(0.1)},
           {"token": "", "logprob": math.log(0.2)}, {"token": "", "logprob": -9999.0}]
    out = parse_top_logprobs({"choices": [{"logprobs": {"content": [{"token": "", "top_logprobs": top}]}}]})
    assert math.isclose(math.exp(out[""]), 0.8) and math.isclose(math.exp(out["Monday"]), 0.1)
