"""Регрессии по ревью сравнения, диагностики и эксплуатации."""
import asyncio
import json
import random
import threading

import httpx
import yaml

from conftest import FAKE_BASE, SMALL_SUITE, collect_sync, fake_http
from backend_fingerprint import cli, service
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import (
    Thresholds, check_behavior, check_latency, check_logprobs, compare, fingerprint_distance, similarity_band,
)
from backend_fingerprint.fingerprint import EndpointInfo, Fingerprint
from backend_fingerprint.probes import load_suite
from backend_fingerprint.stability import summarize


def snapshot(id_, *, trusted=False):
    return Fingerprint(id=id_, label="alpha", created_at="2026-12-22T00:00:00Z", trusted=trusted,
                       endpoint=EndpointInfo(base_url="http://fake.local", model="alpha"), suite_name="test",
                       suite_sha256="test", probe_hashes={"tok:x": "hash"}, tokenizer_deltas={"x": 1},
                       planned_probes={"tok": 1})


def test_distance_and_behavior_ignore_first_replica_outlier():
    a, b = snapshot("a"), snapshot("b")
    for fp in (a, b):
        fp.probe_hashes.update({"lp:p": "p", "beh:p": "p"})
    a.logprobs = {"p": [{"z": 0}, {"a": 0}, {"a": 0}]}
    b.logprobs = {"p": [{"a": 0}] * 3}
    a.behavior = {"p": ["xxxxx", "одинаковый ответ", "одинаковый ответ"]}
    b.behavior = {"p": ["одинаковый ответ"] * 3}
    assert fingerprint_distance(a, b)[0] == 0
    assert check_behavior(a, b, Thresholds()).metrics["similarity_median"] == 1


def test_candidate_noise_does_not_raise_js_limit(suite):
    a = collect_sync("alpha-mix", suite, label="mix", seed=13)
    b = collect_sync("alpha", suite, label="ref", seed=1, trusted=True)
    result = check_logprobs(a, b, Thresholds())
    assert result.metrics["candidate_noise_js_q90"] > result.metrics["js_limit"]
    assert result.status == "fail"


def test_behavior_repeats_keep_hashes_and_are_collected(suite):
    old = suite.probe_hashes()
    suite.behavior.repeats = 3
    suite.logprobs.repeats = 1
    assert suite.probe_hashes() == old
    fp = collect_sync("alpha", suite, label="candidate", seed=11)
    assert fp.collection["behavior_repeats"] == 3
    assert all(len(rows) == 3 for rows in fp.behavior.values())


def test_latency_requires_known_units_and_matching_probe():
    a, b = snapshot("a"), snapshot("b")
    for fp in (a, b):
        fp.probe_hashes["lat:latency"] = "lat"
        fp.latency.tps = [100]
    assert check_latency(a, b, Thresholds()).status == "skip"
    a.latency.tps_source = b.latency.tps_source = "usage"
    assert check_latency(a, b, Thresholds()).status == "pass"
    b.probe_hashes["lat:latency"] = "another"
    assert check_latency(a, b, Thresholds()).status == "skip"


def test_stability_rejects_incomplete_series_even_with_equal_hashes():
    a, b = snapshot("a"), snapshot("b")
    assert summarize([a, b], 0.1)["verdict"] == "stable"
    b.tokenizer_deltas["x"] = 2
    assert summarize([a, b], 0.1)["verdict"] == "unstable"
    b.tokenizer_deltas.clear()
    result = summarize([a, b], 0.1)
    assert result["verdict"] == "inconclusive" and result["suggested_threshold"] is None


def test_calibrate_and_show(tmp_path, capsys):
    for id_ in ("a", "b", "c"):
        snapshot(id_, trusted=True).save(tmp_path / f"{id_}.json")
    assert cli.main(["calibrate", "alpha", "--library", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["suggested_threshold"] == 0.02
    assert cli.main(["fingerprint", "show", "a", "--library", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["probe_counts"]["tok"] == 1


def test_diagnostics_do_not_produce_fail_or_hard_pass():
    suite = load_suite("diagnostics").subset(0.5, random.Random(0))
    a = collect_sync("alpha", suite, label="candidate", seed=1)
    b = collect_sync("alpha", suite, label="reference", seed=1, trusted=True)
    assert set(a.diagnostics) == {"kn", "es", "cap"}
    b.diagnostics["kn"][next(iter(b.diagnostics["kn"]))] = ["иной ответ"]
    result = compare(a, b)
    assert result.check("knowledge").status == "warn"
    assert result.verdict == "inconclusive"
    assert any("logprobs пропущена" in warning for warning in result.warnings)


def test_reports_retention_preserves_current_and_unpaired_files(tmp_path):
    state = service.ServiceState(service.ServiceConfig(reports_dir=str(tmp_path), max_reports_per_target=1))
    paths = []
    for i in range(3):
        stem = f"audit-example-20261222T00000{i}Z-123abc"
        paths.append(tmp_path / f"{stem}.report.json")
        paths[-1].write_text("{}")
        if i < 2:
            (tmp_path / f"{stem}.fingerprint.json").write_text("{}")
    state._prune_reports(tmp_path, paths[1])
    assert not paths[0].exists()
    assert paths[1].exists() and paths[2].exists()
    assert len(list(tmp_path.glob("*.fingerprint.json"))) == 1


def test_tokenizer_timeout_is_cached(monkeypatch):
    release = threading.Event()
    seen = []

    def load(_model, *, local_files_only):
        seen.append(local_files_only)
        release.wait(1)

    monkeypatch.setattr(service, "hf_token_counter", load)
    state = service.ServiceState(service.ServiceConfig(proxy={"hf_tokenizer": "local", "hf_local_files_only": True,
                                                               "hf_load_timeout_s": 0.02}))

    async def run():
        try:
            assert await state.token_counter() is None
            assert await state.token_counter() is None
            assert seen == [True]
        finally:
            release.set()

    asyncio.run(run())


def test_stability_cli_reuses_one_subset(tmp_path, capsys, monkeypatch):
    suite_path = tmp_path / "small.yaml"
    suite_path.write_text(yaml.safe_dump(SMALL_SUITE))
    monkeypatch.setattr(cli, "ChatClient", lambda *args, **kw: ChatClient(*args, **kw, http=fake_http(), own_http=True))
    real_collect = cli.collect
    signatures = []

    async def capture(client, suite, **options):
        signatures.append(suite.probe_hashes())
        assert suite.latency is None
        return await real_collect(client, suite, **options)

    monkeypatch.setattr(cli, "collect", capture)
    assert cli.main(["stability", "--base-url", FAKE_BASE, "--model", "alpha", "--suite", str(suite_path),
                     "--runs", "3", "--threshold", "1"]) == 0
    assert len(signatures) == 3 and signatures[0] == signatures[1] == signatures[2]
    assert json.loads(capsys.readouterr().out)["pairwise_count"] == 3


def test_latency_without_usage_preserves_ttft_only(suite):
    def respond(_request):
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"several words"}}]}\n\ndata: [DONE]\n\n')

    async def run():
        only_latency = suite.model_copy(update={"tokenizer": None, "sampling": None, "logprobs": None, "behavior": None})
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            async with ChatClient(FAKE_BASE, "alpha", http=http) as client:
                return await collect(client, only_latency, label="test")

    result = asyncio.run(run())
    assert len(result.latency.ttft_ms) == suite.latency.runs
    assert result.latency.tps == [] and result.latency.tps_source is None
    assert check_latency(result, result, Thresholds()).status == "skip"


def test_similarity_does_not_hide_an_individual_disagreement():
    assert similarity_band(0.0, {"behavior": 0.0})["band"] == "недостаточно сигналов"
    result = similarity_band(0.04, {"tokenizer": 0.0, "logprobs": 0.5})
    assert result["band"] == "заметные различия"
