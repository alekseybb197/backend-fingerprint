"""Сводка в начале отпечатка."""
from __future__ import annotations

import json

import httpx
import pytest

from backend_fingerprint import cli, summary, template
from backend_fingerprint.compare import compare
from backend_fingerprint.fingerprint import EndpointInfo, Fingerprint, LatencyStats
from conftest import collect_sync
from test_integrity import run as run_provider
from test_template import snapshot


def codes(fp: Fingerprint) -> dict[str, str]:
    return {f["code"]: f["level"] for f in summary.build(fp)["findings"]}


def blank(**kw) -> Fingerprint:
    return Fingerprint(id="x", label="x", created_at="2026-12-29T00:00:00Z", suite_name="s", suite_sha256="0" * 64,
                       endpoint=EndpointInfo(base_url="http://x/v1", model="org/model-a"), probe_hashes={}, **kw)


def latency(ttft: float, total: float, tokens: int = 200) -> LatencyStats:
    return LatencyStats(tps_source="usage", ttft_ms=[ttft] * 3, total_ms=[total] * 3,
                        tps=[round((tokens - 1) / ((total - ttft) / 1000), 2)] * 3)


def test_summary_is_first_in_file(suite, tmp_path):
    fp = collect_sync("alpha", suite, label="a", seed=1)
    data = json.loads(fp.save(tmp_path / "x.json").read_text(encoding="utf-8"))
    assert next(iter(data)) == "summary" and next(iter(data["summary"])) == "verdict"
    assert data["summary"]["verdict"] == "без замечаний"
    traffic = data["summary"]["provider"]["traffic"]
    assert traffic["requests"] > 100 and traffic["completion_tokens"] > 0
    assert Fingerprint.load(tmp_path / "x.json").summary == fp.summary


def test_damage_under_load_is_suspicion(suite):
    fp, _ = run_provider(suite, "load")
    s = fp.summary
    assert s["verdict"] == "подозрительно" and s["findings"][0]["code"] == "garbage_under_load"
    g = s["provider"]["garbage"]
    assert (g["before_concurrency"], g["final_concurrency"]) == (4, 1) and g["final"].startswith("0/")
    assert s["provider"]["traffic"]["discarded_requests"] > 100


def test_constant_damage_is_a_remark(suite):
    fp, _ = run_provider(suite, "always")
    assert codes(fp)["garbage"] == "warn" and "garbage_under_load" not in codes(fp)
    fp, _ = run_provider(suite, "one_probe")
    assert codes(fp)["garbage_localized"] == "info"


def test_speed_counts_waiting():
    s = summary.build(blank(latency=latency(200, 4200)))
    assert s["speed"]["effective_tps"] == pytest.approx(47.6, abs=0.1) and not s["speed"]["buffered_stream"]


def test_buffering_is_not_confused_with_queue():
    assert "buffered_stream" in codes(blank(latency=latency(3900, 4500)))
    queue = codes(blank(latency=latency(53_000, 63_000)))
    assert "slow_first_token" in queue and "buffered_stream" not in queue
    assert codes(blank(latency=latency(3900, 4000, tokens=10))) == {}


def test_model_identity_findings():
    assert codes(snapshot(model="qwen3.6-35b"))["template_mismatch"] == "alert"
    assert codes(snapshot("Llama 3.1–3.3", "", extra=81))["hidden_prompt"] == "warn"
    assert codes(blank(tokenizer_baseline=1216))["hidden_prompt"] == "warn" and codes(blank(tokenizer_baseline=94)) == {}
    assert "thinking_leaks" not in codes(blank(collection={"thinking": "off", "thinking_via": "x", "reasoning_share": 0.003}))
    assert codes(blank(observed_models={"model-a": 1, "model-b": 1}))["mixed_models"] == "alert"
    assert codes(blank(observed_models={"other": 1}))["renamed_model"] == "warn"
    assert codes(blank(observed_models={"model-a-20261229": 1})) == {}
    assert codes(blank(observed_models={"qwen/model-a": 58, "model-a": 382})) == {}


def test_system_message_added_only_when_missing():
    fp = blank(tokenizer_baseline=26, template={"sys": -7, "sys_empty": -13, "developer": -7, "dialog": 16})
    found = {f["code"]: f for f in summary.build(fp)["findings"]}
    assert found["default_system"]["level"] == "warn" and "около 13 токенов" in found["default_system"]["text"]
    assert template.default_system_tokens(blank(template={"sys": 6, "sys_empty": 0})) is None
    assert template.default_system_tokens(blank(template={"sys_empty": template.ERROR})) is None
    assert template.default_system_tokens(snapshot()) is None


def test_provider_that_disables_thinking_itself():
    fp = snapshot()
    fp.collection.update(thinking="off", thinking_via="не требуется")
    assert "выключает провайдер" in summary.build(fp)["thinking"]["text"]


def test_ignored_max_tokens_is_found_and_explains_mmd(suite, monkeypatch):
    ref = collect_sync("alpha", suite, label="ref", seed=1, trusted=True)
    original = httpx.Response.json

    def longer(self, **kw):
        data = original(self, **kw)
        if isinstance(data, dict) and data.get("usage", {}).get("completion_tokens", 0) >= 12:
            data["usage"]["completion_tokens"] = 90
        return data

    monkeypatch.setattr(httpx.Response, "json", longer)
    fp = collect_sync("alpha", suite, label="cand", seed=2)
    assert codes(fp)["max_tokens_ignored"] == "warn" and fp.summary["provider"]["max_tokens_respected"] is False
    assert any("max_tokens не соблюдает кандидат" in w for w in compare(fp, ref).warnings)


def test_agent_status_is_reported():
    run = {"ok": False, "steps": 0, "calls": [], "reason": "сервер не принимает tools: HTTP 400", "rejected": True}
    s = summary.build(blank(agent={"native": {"single": [run]}}))
    assert s["agent"]["status"] == "unsupported" and s["findings"][0]["code"] == "agent_unsupported"


def test_show_builds_summary_for_old_snapshot(tmp_path, capsys):
    path = blank(latency=latency(200, 4200)).save(tmp_path / "x.json")
    assert cli.main(["fingerprint", "show", str(path)]) == 0
    assert capsys.readouterr().out.startswith("итог: без замечаний")
    assert cli.main(["fingerprint", "show", str(path), "--json"]) == 0
    assert next(iter(json.loads(capsys.readouterr().out))) == "summary"
