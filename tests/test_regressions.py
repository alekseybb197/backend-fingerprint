"""Регрессионные тесты на ошибки, найденные при ревью 0.2.0."""
import asyncio
import math
import random
import threading

import numpy as np
import pytest

from conftest import SMALL_SUITE, collect_sync
from fake_provider import message_tokens
from backend_fingerprint import service as service_mod
from backend_fingerprint.compare import CheckResult, Report, check_endpoint_metadata, compare
from backend_fingerprint.probes import Suite
from backend_fingerprint.service import Metrics, ServiceConfig, ServiceState, SSEUsageExtractor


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


def test_sse_unterminated_final_event():
    ex = SSEUsageExtractor()
    ex.feed(b'data: {"choices":[]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":7}}')
    assert ex.usage is None
    ex.close()
    assert ex.usage == {"prompt_tokens": 7}


def test_tokenizer_loaded_outside_event_loop(monkeypatch, tmp_path):
    main_thread = threading.get_ident()
    seen = {}

    def fake_loader(model_id):
        seen["thread"] = threading.get_ident()
        return lambda msgs: message_tokens("alpha", msgs)

    monkeypatch.setattr(service_mod, "hf_token_counter", fake_loader)
    cfg = ServiceConfig.model_validate({
        "library_dir": str(tmp_path), "reports_dir": str(tmp_path / "r"),
        "proxy": {"enabled": True, "upstream_base_url": "http://x/v1", "hf_tokenizer": "any/model",
                  "template_overhead": 5},
    })
    state = ServiceState(cfg)
    body = {"messages": [{"role": "user", "content": "hello"}]}
    resp = {"usage": {"prompt_tokens": 5 + message_tokens("alpha", body["messages"])}}
    asyncio.run(state.check_tokens(body, resp))
    assert seen["thread"] != main_thread
    assert state.metrics.proxy_mismatch._value.get() == 0


def _report(checks):
    return Report(created_at="t", candidate_id="c", candidate_endpoint="e", candidate_model="m",
                  reference_id="r", reference_label="l", verdict="pass", checks=checks)


def test_skipped_check_clears_stale_gauge():
    from prometheus_client import CollectorRegistry
    m = Metrics(CollectorRegistry())
    m.observe_report("t", _report([CheckResult(name="logprobs", status="pass", metrics={"js_median": 0.01})]), 0)
    assert m.js.labels("t")._value.get() == 0.01
    m.observe_report("t", _report([CheckResult(name="logprobs", status="skip")]), 0)
    assert math.isnan(m.js.labels("t")._value.get())


def test_stale_timestamp_initialised_at_start(tmp_path):
    cfg = ServiceConfig.model_validate({
        "library_dir": str(tmp_path), "reports_dir": str(tmp_path / "r"),
        "targets": [{"name": "t", "base_url": "http://x/v1", "model": "m", "reference": "r", "interval": "1h"}],
    })
    state = ServiceState(cfg)
    assert state.metrics.last_ts.labels("t")._value.get() > 0
