"""Чтение SQLite-журнала и работа без него."""
from __future__ import annotations

import json
import sqlite3

import pytest

from backend_fingerprint import cli, history
from backend_fingerprint.catalog import load_scan_config
from backend_fingerprint.storage import ObservationStore, database_path, record_run
from conftest import collect_sync
from test_catalog import run_scan, scan_env  # noqa: F401
from test_storage import _cli_root

START = {"base_url": "http://x/v1", "model": "alpha", "requested_model": "alpha", "label": "alpha@p", "trusted": False}


def add(lib, fp, *, day: int, provider="p", **changes):
    """Прогон с заданной датой; changes — правка сводки по точечному пути."""
    fp = fp.model_copy(deep=True)
    fp.id = f"run-{provider}-{day}"
    for path, value in changes.items():
        node, *rest = path.split("__")
        target = fp.summary
        for key in [node, *rest][:-1]:
            target = target[key]
        target[[node, *rest][-1]] = value
    fp.collection["reduced"] = True  # сводка правлена вручную, пересобирать её нельзя
    file = fp.save(lib / f"{fp.id}.json")
    with record_run(database_path(lib), fp.id, warn=pytest.fail, provider=provider, **START) as rec:
        rec.complete(fp, file)
    with sqlite3.connect(database_path(lib)) as db:
        db.execute("UPDATE runs SET created_at=? WHERE id=?", (f"2026-12-{day:02}T10:00:00Z", fp.id))
    return file


def read(lib, **kw):
    with ObservationStore(database_path(lib)) as store:
        return store.runs(**kw)


@pytest.fixture
def alpha(suite):
    return collect_sync("alpha", suite, label="alpha@p", seed=1)


@pytest.fixture
def beta(suite):
    return collect_sync("beta", suite, label="alpha@p", seed=2)


def test_changes_between_runs(tmp_path, alpha):
    add(tmp_path, alpha, day=1)
    add(tmp_path, alpha, day=2, model__chat_template="Qwen4",
        findings=[{"level": "alert", "code": "template_mismatch", "text": "…"}, {"level": "info", "code": "x", "text": ""}])
    add(tmp_path, alpha, day=3, provider="other")
    pairs = history.build(read(tmp_path))
    assert [(p["provider"], p["total"]) for p in pairs] == [("other", 1), ("p", 2)]
    first, second = pairs[1]["runs"]
    assert "changes" not in first
    assert second["changes"] == ["шаблон: не определён → Qwen4", "новые замечания: template_mismatch"]
    assert "↳ шаблон" in history.render_pair(pairs[1])
    assert "other" in history.render_overview(pairs)


def test_limit_keeps_comparison_with_hidden_run(tmp_path, alpha):
    add(tmp_path, alpha, day=1)
    add(tmp_path, alpha, day=2, thinking__mode="off")
    pair = history.build(read(tmp_path), limit=1)[0]
    assert pair["total"] == 2 and len(pair["runs"]) == 1 and pair["runs"][0]["changes"]


def test_drift_finds_replaced_model(tmp_path, alpha, beta):
    add(tmp_path, alpha, day=1)
    add(tmp_path, alpha, day=2)
    add(tmp_path, beta, day=3)
    runs = history.build(read(tmp_path), drift=True)[0]["runs"]
    assert "drift" not in runs[0]
    assert "та же модель" in runs[1]["drift"]["text"]
    assert runs[2]["drift"]["verdict"] == "fail" and "не прошли" in runs[2]["drift"]["text"]


def test_drift_explains_why_it_is_impossible(tmp_path, alpha):
    first = add(tmp_path, alpha, day=1)
    second = add(tmp_path, alpha, day=2)
    second.write_text(second.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert history.build(read(tmp_path), drift=True)[0]["runs"][1]["drift"]["text"] == "файл снимка изменён после записи"
    first.unlink()
    assert history.build(read(tmp_path), drift=True)[0]["runs"][1]["drift"]["text"] == "файл снимка не найден"
    other = alpha.model_copy(deep=True)
    other.context_sha256 = "иной"
    add(tmp_path, other, day=3)
    assert "условия" in history.build(read(tmp_path), drift=True)[0]["runs"][2]["drift"]["text"]


def test_filters_and_failed_runs(tmp_path, alpha):
    add(tmp_path, alpha, day=1)
    with pytest.raises(RuntimeError):
        with record_run(database_path(tmp_path), "bad", warn=pytest.fail, provider="p", **START):
            raise RuntimeError("сбой сети")
    with ObservationStore(database_path(tmp_path)) as store:
        store.start_run("lost", provider="p", **START)
    with sqlite3.connect(database_path(tmp_path)) as db:
        db.execute("UPDATE runs SET created_at='2026-12-02T10:00:00Z' WHERE id='lost'")
    assert read(tmp_path, model="ALPHA") and not read(tmp_path, model="beta") and not read(tmp_path, provider="zzz")
    pair = history.build(read(tmp_path))[0]
    assert pair["failed"] == 2 and {r["status"] for r in pair["runs"]} == {"complete", "failed", "interrupted"}
    assert "сбой сети" in history.render_pair(pair)


def test_cli(tmp_path, alpha, capsys):
    assert cli.main(["history", "--library", str(tmp_path)]) == 1
    assert "журнала нет" in capsys.readouterr().err
    add(tmp_path, alpha, day=1)
    assert cli.main(["history", "--library", str(tmp_path)]) == 0
    assert "провайдер" in capsys.readouterr().out
    assert cli.main(["history", "alpha", "--drift", "--json", "--library", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["runs"][0]["verdict"]


def test_collect_survives_broken_journal(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    lib = tmp_path / "lib"
    database_path(lib).mkdir(parents=True)  # каталог вместо файла базы
    out = tmp_path / "snap.json"
    args = ["collect", "--canonical", "alpha", "--root", str(root), "--model", "local.alpha", "--label", "a", "--suite", str(suite),
            "--library", str(lib), "--out", str(out)]
    assert cli.main(args) == 0 and out.is_file()
    captured = capsys.readouterr()
    assert "прогон не будет записан" in captured.err and "журнал SQLite" not in captured.out


def test_scan_survives_broken_journal(scan_env, caplog):  # noqa: F811
    tmp_path, path = scan_env
    database_path(tmp_path / "lib").mkdir(parents=True)
    items, library = run_scan(load_scan_config(path), tmp_path / "lib", only=["alpha@bf16"])
    assert items[0].error is None and len(library) == 1 and "не будет записан" in caplog.text


def test_failure_to_finish_record_keeps_snapshot(tmp_path, alpha):
    warnings = []
    file = alpha.save(tmp_path / "x.json")
    with record_run(database_path(tmp_path), "r", warn=warnings.append, provider="p", **START) as rec:
        with sqlite3.connect(database_path(tmp_path)) as db:
            db.execute("DELETE FROM runs")
        rec.complete(alpha, file)
    assert file.is_file() and not rec.recorded and "прогон не записан" in warnings[0]
