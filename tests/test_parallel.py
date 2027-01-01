"""Одновременный сбор несколькими процессами: ни один результат не теряется и не подменяется (ADR-0017)."""
from __future__ import annotations

import multiprocessing
import sqlite3
from contextlib import closing

import pytest

from backend_fingerprint import reference
from backend_fingerprint import storage
from backend_fingerprint.fingerprint import Fingerprint, file_stamp
from backend_fingerprint.storage import ObservationStore, StaleReference, database_path, read_fingerprints, record_run
from test_reference import put, snap

START = dict(provider="p", base_url="https://x.test/v1", model="m", requested_model="m", label="l", trusted=False)


def _worker(path, n, barrier, out):
    fp = snap(1, n)
    barrier.wait()
    warnings = []
    with record_run(path, fp.id, warn=warnings.append, **START) as rec:
        rec.complete(fp, fp.save(path.parent / f"{fp.id}.json"))
    out.put((rec.recorded, warnings))


@pytest.mark.parametrize("attempt", range(3))
def test_processes_create_one_database(tmp_path, attempt):
    """Переход новой базы в WAL не ждёт соседей сам: раньше второй процесс получал «locked» и терял прогон."""
    path = database_path(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    barrier, out = ctx.Barrier(4), ctx.Queue()
    jobs = [ctx.Process(target=_worker, args=(path, n, barrier, out)) for n in range(4)]
    for j in jobs:
        j.start()
    results = [out.get(timeout=90) for _ in jobs]
    for j in jobs:
        j.join()
    assert results == [(True, [])] * 4
    stored = read_fingerprints(path)
    assert sorted(fp.id for fp in stored) == sorted(snap(1, n).id for n in range(4))
    with ObservationStore(path) as store:
        assert store.models()[0]["reference"]["runs_count"] == 4


def test_wal_switch_waits_for_neighbour(tmp_path, monkeypatch):
    path = tmp_path / "x.sqlite3"
    with closing(sqlite3.connect(path, isolation_level=None)) as busy, closing(sqlite3.connect(path)) as db:
        busy.execute("CREATE TABLE t (x)")
        busy.execute("BEGIN IMMEDIATE")
        monkeypatch.setattr(storage.time, "sleep", lambda s: busy.in_transaction and busy.execute("COMMIT"))
        storage._use_wal(db)
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_journal_keeps_own_snapshot_when_file_is_replaced(tmp_path):
    mine, other = snap(1, 1), snap(2, 2)
    with ObservationStore(database_path(tmp_path)) as store:
        store.start_run(mine.id, **START)
        path = mine.save(tmp_path / "same.json")
        other.save(path)  # соседний процесс с тем же --out
        store.complete_run(mine.id, mine, path)
    stored, = read_fingerprints(database_path(tmp_path))
    assert stored.id == mine.id and stored.numbers == mine.numbers


def test_result_written_meanwhile_is_not_replaced(tmp_path):
    path = tmp_path / "x.json"
    a, b, c = snap(1, 1), snap(1, 2), snap(1, 3)
    before = file_stamp(path)
    assert a.save(path, before=before) == path
    aside = b.save(path, before=before)  # начал сбор, когда файла ещё не было
    assert aside != path and b.id in aside.name
    assert Fingerprint.load(path).id == a.id and Fingerprint.load(aside).id == b.id
    assert c.save(path, before=file_stamp(path)) == path and Fingerprint.load(path).id == c.id  # обычный повторный запуск
    assert b.save(path, before=before) == aside and not list(tmp_path.glob(".*"))


def test_outdated_reference_is_not_saved(tmp_path, monkeypatch):
    with ObservationStore(database_path(tmp_path)) as store, ObservationStore(database_path(tmp_path)) as neighbour:
        put(store, tmp_path, snap(1, 1), "a")
        build = reference.build

        def slow(runs, th=None):
            if len(runs) == 1:  # пока идёт расчёт по одному прогону, сосед добавляет второй и считает сам
                put(neighbour, tmp_path, snap(1, 2), "b")
                assert reference.refresh(neighbour, "m")
            return build(runs, th)

        monkeypatch.setattr(reference, "build", slow)
        assert not reference.refresh(store, "m")
        assert store.models()[0]["reference"]["runs_count"] == 2
        with pytest.raises(StaleReference):
            store.save_reference("m", [], "none", "x", [], 0, {}, [])


def test_run_is_recorded_after_busy_start(tmp_path, monkeypatch):
    path, fp, warnings = database_path(tmp_path), snap(1, 1), []
    with ObservationStore(path):
        pass
    monkeypatch.setattr(storage, "BUSY_TIMEOUT_MS", 50)
    with closing(sqlite3.connect(path, isolation_level=None)) as busy:
        busy.execute("BEGIN IMMEDIATE")
        with record_run(path, fp.id, warn=warnings.append, **START) as rec:
            busy.execute("COMMIT")
            rec.complete(fp, fp.save(tmp_path / "a.json"))
    assert rec.recorded and rec.canonical == "m" and "запишу прогон после сбора" in warnings[0] and len(warnings) == 1
    assert [f.id for f in read_fingerprints(path)] == [fp.id]


def test_status_finds_snapshot_of_another_run(tmp_path, capsys):
    from backend_fingerprint import cli
    a, b = snap(1, 1), snap(1, 2)
    with ObservationStore(database_path(tmp_path)) as store:
        put(store, tmp_path, a, "a")
        store.start_run(b.id, **START)
        store.complete_run(b.id, b, tmp_path / "b.json")
        with store.conn as db:
            db.execute("UPDATE measurements SET (data, sha256)=(SELECT data, sha256 FROM measurements WHERE run_id=?) WHERE run_id=?",
                       (a.id, b.id))
    assert cli.main(["db", "status", "--library", str(tmp_path)]) == 1
    assert f"прогон {b.id}: сохранён чужой снимок {a.id}" in capsys.readouterr().out
