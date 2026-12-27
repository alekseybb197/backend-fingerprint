"""Конфиг бэкендов в формате backend-adapter: разбор, маршрутизация, корень настроек, CLI."""
import asyncio
import json
import os

import httpx
import pytest
import yaml

from conftest import FAKE_BASE, SMALL_SUITE, collect_sync, fake_http
from backend_fingerprint import backends, cli, service
from backend_fingerprint.client import ChatClient
from backend_fingerprint.probes import Suite
from backend_fingerprint.service import ServiceConfig, create_app

VALID = {
    "backend": [
        {"name": "local", "base": "http://localhost:8000", "key": "LOCAL_KEY"},
        {"name": "home", "base": "http://127.0.0.1:8002/", "key": "sk-literal-token"},
        {"name": "kl", "base": "https://llm.example.com", "key": "KL_KEY", "probe": True},
    ]
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("ADAPTER_BACKEND_CONFIG", "ADAPTER_DATA_ROOT", backends.ROOT_ENV,
                "LOCAL_KEY", "KL_KEY", "EXPLICIT_VAR", "ONLY_IN_FILE",
                "BACKEND_FINGERPRINT_LIBRARY"):
        monkeypatch.delenv(key, raising=False)


def write_root(tmp_path, cfg=VALID, env_lines=None):
    (tmp_path / "adapter.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "adapter.env").write_text(
        "\n".join(env_lines or []) + ("\n" if env_lines else ""), encoding="utf-8")
    return tmp_path


# --- разбор YAML и ключи ----------------------------------------------------

def test_parse_backend_yaml_skips_broken_and_dedupes():
    raw = {"backend": [
        {"name": "ok", "base": "http://localhost:8000", "key": "K"},
        {"name": "bad name", "base": "http://localhost:8001"},
        {"name": "nobase", "base": "localhost:8002"},
        {"name": "ftp", "base": "ftp://host"},
        {"name": "ok", "base": "http://localhost:8003"},
        "строка",
    ]}
    cfg, warnings = backends.parse_backend_yaml(raw, env={})
    assert [b.name for b in cfg] == ["ok"]
    assert cfg[0].base == "http://localhost:8000"
    assert len(warnings) == 5


def test_parse_backend_yaml_requires_list():
    cfg, warnings = backends.parse_backend_yaml({"backend": "нет"}, env={})
    assert cfg == [] and warnings


def test_resolve_key_env_vs_literal():
    env = {"MY_KEY": "secret-value"}
    assert backends.resolve_key("MY_KEY", env) == ("secret-value", "MY_KEY")
    assert backends.resolve_key("MISSING_KEY", env) == ("MISSING_KEY", "MISSING_KEY")
    assert backends.resolve_key("sk-abc", env) == ("sk-abc", "sk-abc")
    assert backends.resolve_key("", env) == (None, None)
    assert backends.resolve_key(None, env) == (None, None)


def test_parse_env_file_export_quotes_comments(tmp_path):
    p = tmp_path / "adapter.env"
    p.write_text(
        "# comment\n"
        "export FOO=bar\n"
        "QUOTED=\"a b c\"\n"
        "SINGLE='x=y'\n"
        "INLINE=value  # комментарий\n"
        "export ADAPTER_DATA_ROOT='/some/root'\n"
        "NO EQUALS\n"
        "1BAD=ignored\n",
        encoding="utf-8",
    )
    env = backends.parse_env_file(p)
    assert env == {"FOO": "bar", "QUOTED": "a b c", "SINGLE": "x=y", "INLINE": "value",
                   "ADAPTER_DATA_ROOT": "/some/root"}


# --- маршрутизация ----------------------------------------------------------

def _cfg():
    items, _ = backends.parse_backend_yaml(VALID, env={"KL_KEY": "kl-secret"})
    return backends.BackendConfig(backends=items)


def test_api_base_appends_v1_once():
    assert backends.api_base("http://host:8000") == "http://host:8000/v1"
    assert backends.api_base("http://host:8000/v1") == "http://host:8000/v1"
    assert backends.api_base("http://host:8000/v1/") == "http://host:8000/v1"


def test_route_model_prefix_and_fallback():
    cfg = _cfg()
    r = backends.route_model(cfg, "kl.qwen-coder")
    assert r.backend.name == "kl" and r.model == "qwen-coder" and r.prefixed
    assert r.base_url == "https://llm.example.com/v1" and r.api_key == "kl-secret"
    fb = backends.route_model(cfg, "plain-model")
    assert fb.backend.name == "local" and fb.model == "plain-model" and not fb.prefixed
    # префикс без модели не считается маршрутом
    assert backends.route_model(cfg, "local.").backend.name == "local"
    assert backends.route_model(cfg, "local.").model == "local."


def test_route_backend_explicit_and_unknown():
    cfg = _cfg()
    r = backends.route_backend(cfg, "home", "m")
    assert r.backend.name == "home" and r.model == "m" and r.base_url == "http://127.0.0.1:8002/v1"
    with pytest.raises(ValueError, match="не найден"):
        backends.route_backend(cfg, "nope", "m")


def test_route_model_requires_backends():
    with pytest.raises(ValueError):
        backends.route_model(backends.BackendConfig(), "alpha")


# --- корень настроек --------------------------------------------------------

def test_find_root_explicit_cwd_and_home(tmp_path, monkeypatch):
    monkeypatch.delenv(backends.ROOT_ENV, raising=False)
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    assert backends.find_root(explicit) == explicit.resolve()
    assert backends.find_root(tmp_path / "missing") == (tmp_path / "missing").resolve()

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert backends.find_root() is None
    (work / "adapter.env").write_text("A=1\n", encoding="utf-8")
    assert backends.find_root() == work.resolve()

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    home = tmp_path / "home"
    (home / ".ba").mkdir(parents=True)
    (home / ".ba" / "adapter.yaml").write_text("backend: []\n", encoding="utf-8")
    assert backends.find_root() == (home / ".ba").resolve()

    monkeypatch.setenv(backends.ROOT_ENV, str(work))
    assert backends.find_root() == work.resolve()


def test_apply_env_defaults_does_not_override_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("EXPLICIT_VAR", "from-env")
    monkeypatch.delenv("ONLY_IN_FILE", raising=False)
    monkeypatch.delenv("ADAPTER_DATA_ROOT", raising=False)
    monkeypatch.delenv("ADAPTER_BACKEND_CONFIG", raising=False)
    root = write_root(tmp_path, env_lines=["EXPLICIT_VAR=from-file", "ONLY_IN_FILE=f"])
    applied = backends.apply_env_defaults(root)
    assert "ONLY_IN_FILE" in applied and "EXPLICIT_VAR" not in applied
    assert os.environ["EXPLICIT_VAR"] == "from-env"
    assert os.environ["ONLY_IN_FILE"] == "f"
    assert os.environ["ADAPTER_DATA_ROOT"] == str(root)
    assert os.environ["ADAPTER_BACKEND_CONFIG"] == str(root / "adapter.yaml")


def test_load_backends_from_root(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    root = write_root(tmp_path, env_lines=["KL_KEY=kl-from-file"])
    cfg, warnings, found = backends.load_backends(root)
    assert found == root.resolve() and not warnings
    assert [b.name for b in cfg.backends] == ["local", "home", "kl"]
    assert cfg.backends[0].key == "local-secret"
    assert cfg.backends[1].key == "sk-literal-token"
    assert cfg.backends[2].key == "kl-from-file"


def test_load_backends_broken_yaml_warns(tmp_path):
    (tmp_path / "adapter.yaml").write_text("backend: [неверный\n", encoding="utf-8")
    cfg, warnings, root = backends.load_backends(tmp_path)
    assert cfg.backends == [] and warnings and root == tmp_path.resolve()


def test_load_backends_root_missing(tmp_path, monkeypatch):
    monkeypatch.delenv(backends.ROOT_ENV, raising=False)
    monkeypatch.delenv("ADAPTER_BACKEND_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    cfg, warnings, root = backends.load_backends()
    assert cfg.backends == [] and root is None


def test_backend_config_path_uses_env(tmp_path, monkeypatch):
    alt = tmp_path / "custom.yaml"
    alt.write_text(yaml.safe_dump(VALID), encoding="utf-8")
    monkeypatch.setenv("ADAPTER_BACKEND_CONFIG", "custom.yaml")
    assert backends.backend_config_path(tmp_path) == alt


# --- diagnose ---------------------------------------------------------------

def test_diagnose_ok_and_env_key_warning(tmp_path, monkeypatch):
    write_root(tmp_path, env_lines=["LOCAL_KEY=x", "KL_KEY=y"])
    res = backends.diagnose(tmp_path)
    assert not res.errors
    assert len(res.backends.backends) == 3

    monkeypatch.delenv("KL_KEY", raising=False)
    write_root(tmp_path, env_lines=["LOCAL_KEY=x"])
    res = backends.diagnose(tmp_path)
    assert any("KL_KEY" in w for w in res.warnings)


def test_diagnose_missing_and_broken(tmp_path):
    res = backends.diagnose(tmp_path / "absent")
    assert any("не найден" in e for e in res.errors)
    (tmp_path / "adapter.yaml").write_text("- не объект\n", encoding="utf-8")
    res = backends.diagnose(tmp_path)
    assert any("валидного бэкенда" in e for e in res.errors)
    file_root = tmp_path / "file_root"
    file_root.write_text("x", encoding="utf-8")
    res = backends.diagnose(file_root)
    assert any("не каталог" in e for e in res.errors)


# --- CLI --------------------------------------------------------------------

def _setup_suite(tmp_path):
    p = tmp_path / "suite.yaml"
    p.write_text(yaml.safe_dump(SMALL_SUITE), encoding="utf-8")
    return p


def test_cli_backends_list_masks_secrets(tmp_path, capsys, monkeypatch):
    root = write_root(tmp_path, env_lines=["LOCAL_KEY=super-secret"])
    assert cli.main(["backends", "list", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "local" in out and "home" in out and "http://localhost:8000" in out
    assert "super-secret" not in out and "sk-literal-token" not in out
    assert "LOCAL_KEY (из env)" in out
    assert "*** (литерал)" in out

    assert cli.main(["backends", "list", "--root", str(root), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["root"] == str(root.resolve())
    assert [b["name"] for b in data["backends"]] == ["local", "home", "kl"]
    assert "super-secret" not in json.dumps(data)


def test_cli_backends_check_exit_codes(tmp_path, capsys):
    write_root(tmp_path)
    assert cli.main(["backends", "check", "--root", str(tmp_path)]) == 0
    assert cli.main(["backends", "check", "--root", str(tmp_path / "absent")]) == 1
    assert "ошибка" in capsys.readouterr().err


def _fake_client(monkeypatch):
    monkeypatch.setattr(cli, "ChatClient", lambda *args, **kw: ChatClient(*args, **kw, http=fake_http(), own_http=True))
    real_collect = cli.collect

    async def capture(client, suite, **options):
        capture.calls.append((client.base_url, client.model))
        return await real_collect(client, suite, **options)

    capture.calls = []
    monkeypatch.setattr(cli, "collect", capture)
    return capture


def test_cli_collect_routes_through_backend_config(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", "k1")
    # base без /v1 → api_base добавит /v1; адрес совпадает с фейковым провайдером
    root = write_root(tmp_path, {"backend": [
        {"name": "local", "base": "http://fake.local", "key": "LOCAL_KEY"},
        {"name": "other", "base": "http://other.local", "key": "k2"},
    ]})
    suite_path = _setup_suite(tmp_path)
    capture = _fake_client(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    rc = cli.main(["collect", "--root", str(root), "--model", "local.alpha", "--label", "alpha@test",
                   "--suite", str(suite_path), "--probe-fraction", "1", "--out", str(out)])
    assert rc == 0, capsys.readouterr().err
    assert capture.calls == [(FAKE_BASE, "alpha")]
    files = list(out.glob("*.json"))
    assert len(files) == 1

    # без префикса — fallback на первый бэкенд
    capture.calls.clear()
    rc = cli.main(["collect", "--root", str(root), "--model", "alpha", "--label", "alpha@fallback",
                   "--suite", str(suite_path), "--probe-fraction", "1", "--out", str(out)])
    assert rc == 0
    assert capture.calls == [(FAKE_BASE, "alpha")]


def test_cli_collect_explicit_backend_and_conflicts(tmp_path, capsys, monkeypatch):
    root = write_root(tmp_path, {"backend": [
        {"name": "other", "base": "http://other.local"},
        {"name": "local", "base": "http://fake.local"},
    ]})
    suite_path = _setup_suite(tmp_path)
    capture = _fake_client(monkeypatch)
    rc = cli.main(["collect", "--root", str(root), "--backend", "local", "--model", "alpha",
                   "--label", "a", "--suite", str(suite_path), "--probe-fraction", "1", "--out", str(tmp_path)])
    assert rc == 0, capsys.readouterr().err
    assert capture.calls == [(FAKE_BASE, "alpha")]

    # --backend вместе с --base-url — ошибка ввода
    assert cli.main(["collect", "--base-url", FAKE_BASE, "--backend", "local", "--model", "alpha",
                     "--label", "a", "--suite", str(suite_path)]) == 1
    # --api-key-env без --base-url — ошибка ввода
    assert cli.main(["collect", "--root", str(root), "--api-key-env", "X", "--model", "alpha",
                     "--label", "a", "--suite", str(suite_path)]) == 1
    # неизвестный бэкенд
    assert cli.main(["collect", "--root", str(root), "--backend", "nope", "--model", "alpha",
                     "--label", "a", "--suite", str(suite_path)]) == 1
    assert "nope" in capsys.readouterr().err


def test_cli_stability_through_backend_config(tmp_path, monkeypatch):
    root = write_root(tmp_path, {"backend": [{"name": "local", "base": "http://fake.local"}]})
    suite_path = _setup_suite(tmp_path)
    capture = _fake_client(monkeypatch)
    rc = cli.main(["stability", "--root", str(root), "--model", "local.alpha",
                   "--suite", str(suite_path), "--runs", "2", "--threshold", "1"])
    assert rc == 0
    assert capture.calls and all(c == (FAKE_BASE, "alpha") for c in capture.calls)


# --- сервис -----------------------------------------------------------------

def test_service_target_by_backend(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    ref = collect_sync("alpha", Suite.model_validate(SMALL_SUITE), label="alpha@bf16", seed=1, trusted=True)
    ref.save(lib / f"{ref.id}.json")
    suite_path = _setup_suite(tmp_path)
    monkeypatch.setenv("ADMIN_TOKEN", "adm")
    # адрес local совпадает с фейковым провайдером (api_base добавит /v1)
    write_root(tmp_path, {"backend": [{"name": "local", "base": "http://fake.local"}]})
    cfg = ServiceConfig.model_validate({
        "library_dir": str(lib), "reports_dir": str(tmp_path / "reports"),
        "admin_token_env": "ADMIN_TOKEN",
        "root": str(tmp_path),
        "targets": [{"name": "prov", "backend": "local", "model": "alpha", "reference": "alpha@bf16",
                     "suite": str(suite_path), "interval": "1h", "probe_fraction": 1.0}],
    })

    async def go():
        app = create_app(cfg, http_factory=fake_http, start_scheduler=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://svc") as c:
            return await c.post("/api/audits/prov", headers={"Authorization": "Bearer adm"})

    r = asyncio.run(go())
    assert r.status_code == 200, r.text
    assert r.json()["verdict"] == "pass"


def test_service_target_validation():
    with pytest.raises(ValueError):
        ServiceConfig.model_validate({"targets": [{"name": "t", "model": "m", "reference": "r"}]})
    with pytest.raises(ValueError):
        ServiceConfig.model_validate({"targets": [{"name": "t", "base_url": "http://x/v1", "backend": "b",
                                                   "model": "m", "reference": "r"}]})
    with pytest.raises(ValueError):
        ServiceConfig.model_validate({"targets": [{"name": "t", "backend": "b", "api_key_env": "K",
                                                   "model": "m", "reference": "r"}]})


# --- библиотека внутри корня настроек --------------------------------------

def test_default_library_dir_follows_root(tmp_path, monkeypatch):
    monkeypatch.delenv(backends.ROOT_ENV, raising=False)
    monkeypatch.delenv("ADAPTER_BACKEND_CONFIG", raising=False)
    explicit = tmp_path / "root"
    explicit.mkdir()
    assert backends.default_library_dir(explicit) == (explicit / "fingerprints").resolve()

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert backends.default_library_dir() == (tmp_path / "home" / ".ba" / "fingerprints").resolve()
    (work / "adapter.yaml").write_text("backend: []\n", encoding="utf-8")
    assert backends.default_library_dir() == (work / "fingerprints").resolve()

    monkeypatch.setenv(backends.ROOT_ENV, str(explicit))
    assert backends.default_library_dir() == (explicit / "fingerprints").resolve()


def test_cli_library_defaults_to_root_fingerprints(tmp_path, monkeypatch, capsys):
    root = write_root(tmp_path, {"backend": [{"name": "local", "base": "http://fake.local"}]})
    lib = root / "fingerprints"
    lib.mkdir()
    (lib / "a.json").write_text("{}", encoding="utf-8")  # битый файл пропускается
    assert cli.main(["library", "list", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert f"библиотека {lib} пуста" in out

    # --library сильнее корня
    other = tmp_path / "other"
    other.mkdir()
    assert cli.main(["library", "list", "--root", str(root), "--library", str(other)]) == 0
    assert f"библиотека {other} пуста" in capsys.readouterr().out

    # env сильнее корня, но слабее --library
    monkeypatch.setenv("BACKEND_FINGERPRINT_LIBRARY", str(other))
    assert cli.main(["library", "list", "--root", str(root)]) == 0
    assert f"библиотека {other} пуста" in capsys.readouterr().out


def test_cli_collect_without_out_goes_to_root_library(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", "k1")
    root = tmp_path / "root"
    root.mkdir()
    write_root(root, {"backend": [{"name": "local", "base": "http://fake.local", "key": "LOCAL_KEY"}]})
    suite_path = _setup_suite(tmp_path)
    _fake_client(monkeypatch)
    rc = cli.main(["collect", "--root", str(root), "--model", "local.alpha", "--label", "alpha@test",
                   "--suite", str(suite_path), "--probe-fraction", "1"])
    assert rc == 0, capsys.readouterr().err
    files = list((root / "fingerprints").glob("*.json"))
    assert len(files) == 1
    assert not (tmp_path / "fingerprints").exists()


def test_service_default_library_dir_from_root(tmp_path, monkeypatch):
    monkeypatch.delenv(backends.ROOT_ENV, raising=False)
    monkeypatch.delenv("BACKEND_FINGERPRINT_LIBRARY", raising=False)
    root = write_root(tmp_path)
    cfg = ServiceConfig.model_validate({"root": str(root), "reports_dir": str(tmp_path / "reports")})
    state = service.ServiceState(cfg)
    assert state.library_dir == str((root / "fingerprints").resolve())
    assert state.library.items == {}

    explicit = tmp_path / "explicit"
    cfg2 = ServiceConfig.model_validate({"root": str(root), "library_dir": str(explicit)})
    assert service.ServiceState(cfg2).library_dir == str(explicit)
