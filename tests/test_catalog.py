"""Пакетный сбор (scan), выбор эталона, матрица и команды library."""
import asyncio
import json
import sqlite3

import pytest
import yaml

from conftest import FAKE_BASE, SMALL_SUITE, fake_http
from backend_fingerprint import cli
from backend_fingerprint.catalog import distance_matrix, load_scan_config, scan
from backend_fingerprint.fingerprint import Library
from backend_fingerprint.probes import DEFAULT_SUITE_PATH, resolve_suite_path
from backend_fingerprint.storage import database_path


@pytest.fixture
def scan_env(tmp_path, monkeypatch):
    (tmp_path / "suites").mkdir()
    (tmp_path / "suites" / "small.yaml").write_text(yaml.safe_dump(SMALL_SUITE, allow_unicode=True), encoding="utf-8")
    models = {
        "defaults": {"suite": "suites/small.yaml", "concurrency": 8},
        "endpoints": {
            "local": {"base_url": FAKE_BASE},
            "prov": {"base_url": FAKE_BASE, "api_key_env": "PROV_KEY"},
            "broken": {"base_url": FAKE_BASE, "api_key_env": "MISSING_KEY_FOR_TEST"},
        },
        "models": [
            {"label": "alpha@bf16", "endpoint": "local", "model": "alpha", "canonical": "alpha", "trusted": True},
            {"label": "beta@bf16", "endpoint": "local", "model": "beta", "canonical": "beta", "trusted": True},
            {"label": "prov/alpha", "endpoint": "prov", "model": "alpha-q", "canonical": "alpha", "reference": "alpha@bf16"},
            {"label": "prov/mystery", "endpoint": "prov", "model": "beta", "canonical": "beta"},
            {"label": "broken/x", "endpoint": "broken", "model": "alpha", "canonical": "alpha"},
        ],
    }
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(models, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("PROV_KEY", "k")
    monkeypatch.delenv("MISSING_KEY_FOR_TEST", raising=False)
    return tmp_path, path


def run_scan(cfg, lib, **kw):
    return asyncio.run(scan(cfg, lib, http_factory=fake_http, **kw))


def test_scan_collects_matches_and_compares(scan_env):
    tmp_path, path = scan_env
    cfg = load_scan_config(path)
    items, library = run_scan(cfg, tmp_path / "lib")
    by = {i.spec.label: i for i in items}

    # сбой одной модели не срывает остальные
    assert by["broken/x"].error and "MISSING_KEY_FOR_TEST" in by["broken/x"].error
    assert len(library) == 4 and len(list((tmp_path / "lib").glob("*.json"))) == 4
    with sqlite3.connect(database_path(tmp_path / "lib")) as db:
        statuses = dict(db.execute("SELECT status, count(*) FROM runs GROUP BY status"))
        assert statuses == {"complete": 4, "failed": 1}
        assert db.execute("SELECT count(DISTINCT provider_id) FROM runs").fetchone()[0] == 3
        assert db.execute("SELECT count(*) FROM runs WHERE file_path IS NOT NULL").fetchone()[0] == 4

    # первый доверенный снимок метки: сравнивать не с чем, а не FAIL против чужого эталона
    assert by["alpha@bf16"].report is None and "первый" in by["alpha@bf16"].reference_note
    assert by["beta@bf16"].report is None

    # явно заявленный эталон: квантизация у провайдера обнаружена
    rep = by["prov/alpha"].report
    assert rep.reference_label == "alpha@bf16" and rep.verdict == "fail"

    # без reference: ближайший доверенный — beta, и он совпадает
    mystery = by["prov/mystery"]
    assert mystery.nearest[0]["label"] in ("beta@bf16",)
    assert mystery.report.reference_label == "beta@bf16" and mystery.report.verdict == "pass"


def test_rescan_trusted_checks_drift_and_skip_existing(scan_env):
    tmp_path, path = scan_env
    cfg = load_scan_config(path)
    run_scan(cfg, tmp_path / "lib", only=["alpha@bf16"])
    items, _ = run_scan(cfg, tmp_path / "lib", only=["alpha@bf16"])
    assert items[0].report is not None and items[0].report.reference_label == "alpha@bf16"
    assert items[0].report.verdict == "pass"
    items, _ = run_scan(cfg, tmp_path / "lib", only=["alpha@bf16"], skip_existing=True)
    assert items[0].skipped


def test_scan_config_validation(tmp_path):
    bad = {"endpoints": {"a": {"base_url": "http://x/v1"}},
           "models": [{"label": "m", "endpoint": "nope", "model": "x", "canonical": "x"}]}
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="неизвестные endpoint"):
        load_scan_config(p)
    dup = {"endpoints": {"a": {"base_url": "http://x/v1"}},
           "models": [{"label": "m", "endpoint": "a", "model": "x", "canonical": "x"}, {"label": "m", "endpoint": "a", "model": "y", "canonical": "y"}]}
    p.write_text(yaml.safe_dump(dup))
    with pytest.raises(ValueError, match="повторяющиеся label"):
        load_scan_config(p)


def test_unknown_only_label_rejected(scan_env):
    tmp_path, path = scan_env
    with pytest.raises(ValueError, match="неизвестные label"):
        run_scan(load_scan_config(path), tmp_path / "lib", only=["nope"])


def test_matrix_and_library_cli(scan_env, capsys):
    tmp_path, path = scan_env
    lib_dir = tmp_path / "lib"
    run_scan(load_scan_config(path), lib_dir, only=["alpha@bf16", "beta@bf16", "prov/alpha"])
    fps = Library.load_dir(lib_dir).latest_per_label()
    m = distance_matrix(fps)
    assert all(m[i][i] == 0.0 for i in range(len(fps)))
    assert all(m[i][j] == m[j][i] for i in range(len(fps)) for j in range(len(fps)))
    labels = [f.label for f in fps]
    a, b, q = labels.index("alpha@bf16"), labels.index("beta@bf16"), labels.index("prov/alpha")
    assert m[a][q] < m[a][b]  # квантизованная alpha ближе к alpha, чем beta

    assert cli.main(["library", "list", "--library", str(lib_dir)]) == 0
    assert "всего: 3" in capsys.readouterr().out
    assert cli.main(["library", "matrix", "--library", str(lib_dir), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["matrix"]) == 3
    assert cli.main(["library", "match", "prov/alpha", "--library", str(lib_dir), "--top", "1"]) == 0
    assert "alpha@bf16" in capsys.readouterr().out
    assert cli.main(["library", "compare", "prov/alpha", "alpha@bf16", "--library", str(lib_dir)]) == 2
    capsys.readouterr()
    assert cli.main(["library", "match", "no-such", "--library", str(lib_dir)]) == 1
    assert "не найден" in capsys.readouterr().err


def test_suite_resolution(tmp_path):
    assert resolve_suite_path("default") == DEFAULT_SUITE_PATH
    (tmp_path / "x.yaml").write_text("name: x\n")
    assert resolve_suite_path("x.yaml", tmp_path) == tmp_path / "x.yaml"
    with pytest.raises(FileNotFoundError):
        resolve_suite_path("no-such-suite")


def test_scan_canonical_field():
    from backend_fingerprint.catalog import ModelSpec
    assert ModelSpec(label="a", endpoint="e", model="default", canonical="qwen3.8-27b").canonical == "qwen3.8-27b"
    with pytest.raises(ValueError, match="каноническое имя"):
        ModelSpec(label="a", endpoint="e", model="default", canonical=" ")
    with pytest.raises(ValueError, match="модель a: задайте canonical"):
        ModelSpec(label="a", endpoint="e", model="default")
    assert ModelSpec(endpoint="airu", model="qwen/qwen3.8-flash", canonical="q").label == "airu-qwen-qwen3.8-flash"


def test_scan_reports_similarity_to_everything(scan_env):
    from backend_fingerprint.catalog import render_scan, scan_summary
    tmp_path, path = scan_env
    items, _ = run_scan(load_scan_config(path), tmp_path / "lib")
    by = {i.spec.label: i for i in items}
    assert by["broken/x"].similarity is None
    # Снимки одного сканирования видят друг друга независимо от порядка.
    assert by["beta@bf16"].similarity["ranking"] and by["prov/mystery"].similarity["claimed"]["band"] == "repeat"
    row = next(r for r in scan_summary(items)["items"] if r["label"] == "prov/mystery")
    assert json.loads(json.dumps(row))["similarity"]["level"] == "ok"
    assert "beta у prov: похоже на заявленную модель" in render_scan(items)
    items, _ = run_scan(load_scan_config(path), tmp_path / "lib", only=["prov/mystery"])
    assert items[0].similarity["before"]["like"]["band"] == "repeat"
    items, _ = run_scan(load_scan_config(path), tmp_path / "lib", only=["prov/mystery"], run_compare=False)
    assert items[0].similarity is None
