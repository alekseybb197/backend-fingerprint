"""SQLite-журнал наблюдений: справочники, append-only прогоны и CLI-интеграция."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
import zlib

import pytest
import yaml

from backend_fingerprint import cli
from backend_fingerprint.client import APIError, ChatClient
from backend_fingerprint.fingerprint import EndpointInfo, Fingerprint
from backend_fingerprint import history
from backend_fingerprint.fingerprint import Library
from backend_fingerprint.storage import ObservationStore, StorageError, database_path, read_snapshots
from conftest import FAKE_BASE, SMALL_SUITE, fake_http


def snapshot(run_id: str) -> Fingerprint:
    return Fingerprint(
        id=run_id,
        label="qwen@test",
        created_at="2026-12-30T00:00:00Z",
        endpoint=EndpointInfo(base_url="https://example.test/v1", model="qwen"),
        suite_name="test",
        suite_sha256="suite-hash",
        context_sha256="context-hash",
        probe_hashes={"tok:x": "probe-hash"},
        tokenizer_deltas={"x": 1},
        planned_probes={"tok": 1},
        summary={"verdict": "info"},
    )


def test_store_appends_runs_and_deduplicates_dimensions(tmp_path):
    db_path = database_path(tmp_path)
    with ObservationStore(db_path) as store:
        for n in range(3):
            run_id = f"run-{n}"
            fp = snapshot(run_id)
            path = fp.save(tmp_path / f"{run_id}.json")
            store.start_run(run_id, provider="airu",
                            base_url="https://user:password@example.test/v1?api_key=PRIVATE-URL-KEY",
                            model="qwen", requested_model="qwen", label=fp.label,
                            trusted=n == 0, suite_sha256=fp.suite_sha256)
            store.complete_run(run_id, fp, path)
        # Другой провайдер той же канонической модели получает свой alias, но не дублирует models.
        store.start_run("run-other", provider="kl", base_url="https://kl.test/v1",
                        model="qwen", requested_model="qwen", label="qwen@kl", trusted=False)
        store.fail_run("run-other", RuntimeError("тестовый сбой"))

    with sqlite3.connect(db_path) as db:
        db.row_factory = sqlite3.Row
        assert db.execute("SELECT count(*) FROM providers").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM models").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM model_aliases").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 4
        rows = db.execute("SELECT * FROM runs WHERE id LIKE 'run-%' ORDER BY id").fetchall()
        assert [row["status"] for row in rows] == ["complete", "complete", "complete", "failed"]
        first = rows[0]
        assert first["trusted_source"] == 1 and first["coverage"] == 1.0
        assert first["context_sha256"] == "context-hash" and first["errors_count"] == 0
        assert json.loads(first["summary_json"]) == {"verdict": "info"}
        path = tmp_path / f"{first['id']}.json"
        assert first["file_path"] == str(path.resolve())
        assert first["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert db.execute("SELECT base_url FROM providers WHERE name='airu'").fetchone()[0] == \
            "https://example.test/v1"
        assert db.execute("SELECT count(*) FROM pair_baselines").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM evaluations").fetchone()[0] == 0

    raw = db_path.read_bytes()
    assert b"PRIVATE-URL-KEY" not in raw and b"password" not in raw


def test_failed_run_is_kept_without_json(tmp_path):
    with ObservationStore(database_path(tmp_path)) as store:
        store.start_run("failed", provider="airu", base_url=FAKE_BASE, model="qwen",
                        requested_model="airu.qwen", label="qwen@test", trusted=False)
        store.fail_run("failed", APIError(None, "transport error: test"))
    with sqlite3.connect(database_path(tmp_path)) as db:
        row = db.execute("SELECT status, file_path, error, finished_at FROM runs WHERE id='failed'").fetchone()
    assert row[0] == "failed" and row[1] is None and row[3] is not None
    assert "APIError" in row[2] and "transport error" in row[2]


def test_newer_schema_is_rejected(tmp_path):
    path = database_path(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version=999")
    try:
        with ObservationStore(path):
            pass
    except StorageError as e:
        assert "новее поддерживаемой" in str(e)
    else:
        raise AssertionError("ожидался StorageError")


def _cli_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "adapter.yaml").write_text(yaml.safe_dump({"backend": [
        {"name": "local", "base": "http://fake.local", "key": "LOCAL_KEY"},
    ]}), encoding="utf-8")
    monkeypatch.setenv("LOCAL_KEY", "PRIVATE-API-KEY")
    suite = tmp_path / "suite.yaml"
    suite.write_text(yaml.safe_dump(SMALL_SUITE, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(cli, "ChatClient",
                        lambda *args, **kw: ChatClient(*args, **kw, http=fake_http(), own_http=True))
    return root, suite


def test_cli_collect_creates_json_and_linked_sqlite_run(tmp_path, monkeypatch, capsys):
    root, suite = _cli_root(tmp_path, monkeypatch)
    rc = cli.main(["collect", "--root", str(root), "--model", "local.alpha", "--label", "alpha@test",
                   "--suite", str(suite), "--probe-fraction", "1", "--trusted",
                   "--extra-body", '{"password":"PRIVATE-EXTRA-BODY"}'])
    assert rc == 0, capsys.readouterr().err
    db_path = database_path(root / "fingerprints")
    assert db_path.is_file()
    with sqlite3.connect(db_path) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            """SELECT r.*, p.name AS provider, m.canonical_name
               FROM runs r JOIN providers p ON p.id=r.provider_id JOIN models m ON m.id=r.model_id"""
        ).fetchone()
        alias = db.execute("SELECT alias FROM model_aliases").fetchone()[0]
    assert row["provider"] == "local" and row["canonical_name"] == "alpha" and alias == "alpha"
    assert row["requested_model"] == "local.alpha" and row["status"] == "complete"
    assert row["trusted_source"] == 1 and row["suite_sha256"] and row["context_sha256"]
    assert row["id"] in row["file_path"] and row["file_path"].endswith(".json")
    assert Fingerprint.load(row["file_path"]).id == row["id"]
    assert str(db_path) in capsys.readouterr().out
    raw = db_path.read_bytes()
    assert b"PRIVATE-API-KEY" not in raw and b"PRIVATE-EXTRA-BODY" not in raw


def test_cli_collect_failure_is_recorded(tmp_path, monkeypatch):
    root, suite = _cli_root(tmp_path, monkeypatch)

    async def fail(*args, **kwargs):
        raise APIError(None, "transport error: test")

    monkeypatch.setattr(cli, "collect", fail)
    rc = cli.main(["collect", "--root", str(root), "--model", "local.alpha", "--label", "alpha@test",
                   "--suite", str(suite)])
    assert rc == 1
    with sqlite3.connect(database_path(root / "fingerprints")) as db:
        row = db.execute("SELECT status, file_path, error FROM runs").fetchone()
    assert row[0] == "failed" and row[1] is None and "transport error" in row[2]
    assert not list((root / "fingerprints").glob("*.json"))


# --- снимки внутри базы (ADR-0014) ----------------------------------------

def recorded(tmp_path, names=("one", "two")):
    """Библиотека с прогонами; возвращает путь к базе и файлы."""
    files = {}
    with ObservationStore(database_path(tmp_path)) as store:
        for n in names:
            fp = snapshot(n)
            files[n] = fp.save(tmp_path / f"{n}.json")
            store.start_run(n, provider="airu", base_url=FAKE_BASE, model="qwen", requested_model="qwen",
                            label=fp.label, trusted=False)
            store.complete_run(n, fp, files[n])
    return database_path(tmp_path), files


# Что добавил каждый шаг: базы прежних версий получаются обратным ходом.
UNDO = {
    4: "DROP TABLE schema_migrations;",
    3: "DROP TABLE model_evaluations; DROP TABLE reference_runs; DROP TABLE model_references;"
       "ALTER TABLE runs DROP COLUMN alias; ALTER TABLE runs DROP COLUMN trust_note;"
       "ALTER TABLE model_aliases DROP COLUMN variant; ALTER TABLE model_aliases DROP COLUMN manual;",
    2: "DROP TABLE snapshots;",
}


def downgrade(path, version=1):
    with closing(sqlite3.connect(path)) as db:
        current = db.execute("PRAGMA user_version").fetchone()[0]
        for step in range(current, version, -1):
            db.executescript(UNDO[step])
        db.execute(f"PRAGMA user_version={version}")


def test_database_alone_is_a_library(tmp_path):
    path, files = recorded(tmp_path)
    content = {n: f.read_bytes() for n, f in files.items()}
    assert dict(read_snapshots(path)) == content
    alone = tmp_path / "sent" / "any-name.db"
    alone.parent.mkdir()
    shutil.copy(path, alone)
    before = alone.read_bytes()
    lib = Library.load_dir(alone)
    assert sorted(lib.items) == ["one", "two"] and lib.items["one"].tokenizer_deltas == {"x": 1}
    assert alone.read_bytes() == before and os.listdir(alone.parent) == ["any-name.db"]


def test_database_in_use_is_read_with_its_wal(tmp_path):
    path, _ = recorded(tmp_path, ("one",))
    with ObservationStore(path) as store:
        fp = snapshot("live")
        store.start_run("live", provider="airu", base_url=FAKE_BASE, model="qwen", requested_model="qwen",
                        label="l", trusted=False)
        store.complete_run("live", fp, fp.save(tmp_path / "live.json"))
        assert [i for i, _ in read_snapshots(path)] == ["one", "live"]


def test_directory_library_still_reads_only_files(tmp_path):
    _, files = recorded(tmp_path)
    files["one"].unlink()  # удалённый файл не должен «воскресать» из базы
    assert list(Library.load_dir(tmp_path).items) == ["two"]


def test_old_database_is_upgraded_and_packed(tmp_path):
    path, files = recorded(tmp_path, ("one", "two", "three"))
    downgrade(path)
    with pytest.raises(StorageError, match="library pack"):
        read_snapshots(path)
    files["two"].write_text("{}")
    files["three"].unlink()
    with ObservationStore(path) as store:
        assert len(store.runs()) == 3
        assert store.pack() == {"added": 1, "present": 0, "missing": 1, "changed": 1}
        assert store.pack()["present"] == 1
    assert [i for i, _ in read_snapshots(path)] == ["one"]


def test_pack_finds_files_moved_with_the_database(tmp_path):
    path, _ = recorded(tmp_path / "old")
    downgrade(path)
    (tmp_path / "old").rename(tmp_path / "new")
    with ObservationStore(database_path(tmp_path / "new")) as store:
        assert store.pack()["added"] == 2


@pytest.mark.parametrize("blob", [b"not zlib", zlib.compress(b"{}"), zlib.compress(b"x" * 1000)[:12]])
def test_damaged_copy_is_skipped(tmp_path, blob):
    path, _ = recorded(tmp_path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE snapshots SET data=? WHERE run_id='one'", (blob,))
    assert [i for i, _ in read_snapshots(path)] == ["two"]


def test_unpacked_size_is_limited(tmp_path, monkeypatch):
    path, _ = recorded(tmp_path, ("one",))
    monkeypatch.setattr("backend_fingerprint.storage.MAX_SNAPSHOT_BYTES", 100)
    assert read_snapshots(path) == []


def test_drift_works_without_files(tmp_path):
    path, files = recorded(tmp_path)
    for f in files.values():
        f.unlink()
    with ObservationStore(path) as store:
        runs = store.runs()
        assert history.build(runs, drift=True)[0]["runs"][1]["drift"]["text"] == "файл снимка не найден"
        assert history.build(runs, drift=True, stored=store.snapshot)[0]["runs"][1]["drift"]["verdict"]


def test_cli_works_with_database_only(tmp_path, capsys):
    path, files = recorded(tmp_path / "lib")
    content = files["one"].read_bytes()
    shutil.copy(path, tmp_path / "x.sqlite3")
    lib = ["--library", str(tmp_path / "x.sqlite3")]
    assert cli.main(["compare", "one", "two", *lib]) == cli.EXIT["inconclusive"]
    assert cli.main(["library", "list", *lib]) == 0 and cli.main(["history", *lib]) == 0
    assert cli.main(["library", "unpack", str(tmp_path / "out"), *lib]) == 0
    assert (tmp_path / "out" / "one.json").read_bytes() == content
    assert cli.main(["library", "pack", *lib]) == 0
    capsys.readouterr()
    assert cli.main(["collect", "--base-url", FAKE_BASE, "--model", "m", "--label", "x", *lib]) == 1
    assert "должен быть каталогом" in capsys.readouterr().err
    downgrade(tmp_path / "x.sqlite3")
    assert cli.main(["library", "list", *lib]) == 1 and "library pack" in capsys.readouterr().err


def test_unpack_refuses_unsafe_names(tmp_path, capsys):
    path, _ = recorded(tmp_path / "lib")
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("UPDATE runs SET id='../evil' WHERE id='one'")
        db.execute("UPDATE snapshots SET run_id='../evil' WHERE run_id='one'")
    assert cli.main(["library", "unpack", str(tmp_path / "out"), "--library", str(path)]) == 1
    assert not (tmp_path / "evil.json").exists()
