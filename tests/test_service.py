"""Сервис: аудит по запросу, метрики, авторизация, прокси с проверкой токенов."""
import asyncio

import httpx
import pytest

from conftest import FAKE_BASE, SMALL_SUITE, collect_sync, fake_http
from fake_provider import message_tokens
from backend_fingerprint.probes import Suite
from backend_fingerprint.service import ServiceConfig, create_app


@pytest.fixture
def env(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    ref = collect_sync("alpha", Suite.model_validate(SMALL_SUITE), label="alpha@bf16", seed=1, trusted=True)
    ref.save(lib / f"{ref.id}.json")
    suite_path = tmp_path / "suite.yaml"
    import yaml
    suite_path.write_text(yaml.safe_dump(SMALL_SUITE, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("ADMIN_TOKEN", "adm")
    monkeypatch.setenv("UP_KEY", "upstream-secret")
    monkeypatch.setenv("CLIENT_TOKEN", "cli")
    return tmp_path, lib, suite_path


def make_cfg(tmp_path, lib, suite_path, model, proxy=None):
    return ServiceConfig.model_validate({
        "library_dir": str(lib), "reports_dir": str(tmp_path / "reports"), "admin_token_env": "ADMIN_TOKEN",
        "targets": [{"name": "prov", "base_url": FAKE_BASE, "model": model, "reference": "alpha@bf16",
                     "suite": str(suite_path), "interval": "1h", "probe_fraction": 1.0}],
        "proxy": proxy or {},
    })


def request(app, method, url, **kw):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://svc") as c:
            return await c.request(method, url, **kw)
    return asyncio.run(go())


def test_audit_detects_substitution(env):
    tmp_path, lib, suite_path = env
    app = create_app(make_cfg(tmp_path, lib, suite_path, "alpha-q"), http_factory=fake_http, start_scheduler=False)
    r = request(app, "POST", "/api/audits/prov")
    assert r.status_code == 401
    r = request(app, "POST", "/api/audits/prov", headers={"Authorization": "Bearer adm"})
    assert r.status_code == 200, r.text
    assert r.json()["verdict"] == "fail"
    m = request(app, "GET", "/metrics").text
    assert 'backend_fingerprint_audit_verdict{target="prov"} 2.0' in m
    assert 'backend_fingerprint_audit_consecutive_failures{target="prov"} 1.0' in m
    r = request(app, "POST", "/api/audits/prov", headers={"Authorization": "Bearer adm"})
    assert r.json()["verdict"] == "fail"
    m = request(app, "GET", "/metrics").text
    assert 'backend_fingerprint_audit_consecutive_failures{target="prov"} 2.0' in m
    files = request(app, "GET", "/api/reports/prov").json()
    assert files and request(app, "GET", f"/api/reports/prov/{files[0]}").status_code == 200
    assert request(app, "GET", "/api/reports/prov/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)


def test_audit_genuine_passes(env):
    tmp_path, lib, suite_path = env
    app = create_app(make_cfg(tmp_path, lib, suite_path, "alpha"), http_factory=fake_http, start_scheduler=False)
    r = request(app, "POST", "/api/audits/prov", headers={"Authorization": "Bearer adm"})
    assert r.json()["verdict"] == "pass", r.text


def _proxy_app(env, model_overhead=5):
    tmp_path, lib, suite_path = env
    proxy = {"enabled": True, "upstream_base_url": FAKE_BASE, "upstream_api_key_env": "UP_KEY",
             "client_token_env": "CLIENT_TOKEN", "sample_rate": 1.0, "template_overhead": model_overhead}
    cfg = make_cfg(tmp_path, lib, suite_path, "alpha", proxy=proxy)
    counter = lambda msgs: message_tokens("alpha", msgs)  # noqa: E731
    return create_app(cfg, http_factory=fake_http, token_counter=counter, start_scheduler=False)


def test_proxy_auth_and_token_check(env):
    app = _proxy_app(env)
    body = {"model": "alpha", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 4}
    assert request(app, "POST", "/v1/chat/completions", json=body).status_code == 401
    r = request(app, "POST", "/v1/chat/completions", json=body, headers={"Authorization": "Bearer cli"})
    assert r.status_code == 200 and r.json()["choices"]
    body["model"] = "alpha-sys"  # провайдер подмешивает скрытый промпт
    request(app, "POST", "/v1/chat/completions", json=body, headers={"Authorization": "Bearer cli"})
    m = request(app, "GET", "/metrics").text
    assert "backend_fingerprint_proxy_token_mismatch_total 1.0" in m
    assert "backend_fingerprint_proxy_prompt_token_delta_count 2.0" in m


def test_proxy_stream(env):
    app = _proxy_app(env)
    body = {"model": "alpha-sys", "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5, "stream": True, "stream_options": {"include_usage": True}}
    r = request(app, "POST", "/v1/chat/completions", json=body, headers={"Authorization": "Bearer cli"})
    assert r.status_code == 200 and "[DONE]" in r.text
    m = request(app, "GET", "/metrics").text
    assert "backend_fingerprint_proxy_prompt_token_delta_count 1.0" in m
    assert "backend_fingerprint_proxy_token_mismatch_total 1.0" in m


def test_proxy_requires_client_token_config():
    with pytest.raises(ValueError):
        ServiceConfig.model_validate({"proxy": {"enabled": True, "upstream_base_url": "http://x/v1",
                                                "upstream_api_key_env": "K"}})
