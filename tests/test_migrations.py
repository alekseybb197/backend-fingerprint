"""Версии схемы журнала: обновление, история, копии и отказы (ADR-0016)."""
from __future__ import annotations

import hashlib
import multiprocessing
import sqlite3
from contextlib import closing

import pytest

from backend_fingerprint import __version__, cli, migrations
from backend_fingerprint.migrations import MIGRATIONS, SCHEMA_VERSION, Migration, StorageError
from backend_fingerprint.storage import ObservationStore, database_path, read_snapshots, record_run
from test_storage import downgrade, recorded


def query(path, sql):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


def schema(path):
    with closing(sqlite3.connect(path)) as db:
        return {t: sorted(c) for t, c in migrations._tables(db).items()}


def snapshots(path):
    return dict(read_snapshots(path))


def use(monkeypatch, *extra):
    """Добавляет будущие шаги, как это сделает следующая версия программы."""
    monkeypatch.setattr(migrations, "MIGRATIONS", (*MIGRATIONS, *extra))
    monkeypatch.setattr(migrations, "SCHEMA_VERSION", extra[-1].version)


def test_released_steps_are_frozen():
    """Выпущенный шаг менять нельзя: уже обновлённые базы его не повторят. Новое изменение — новый шаг."""
    assert [m.version for m in MIGRATIONS] == list(range(1, len(MIGRATIONS) + 1))
    assert [hashlib.sha256(m.sql.encode()).hexdigest()[:12] for m in MIGRATIONS[:4]] == [
        "510c928c8b28", "355232b01e7b", "d38a36256308", "28e828c9a1d3"]


def test_new_database_has_full_history_and_no_backup(tmp_path):
    warnings = []
    with ObservationStore(database_path(tmp_path), warn=warnings.append):
        pass
    rows = query(database_path(tmp_path), "SELECT version, app_version, backup, applied_at IS NOT NULL FROM schema_migrations")
    assert rows == [(v, __version__, None, 1) for v in range(1, SCHEMA_VERSION + 1)]
    assert not warnings and not migrations.backups(database_path(tmp_path))


@pytest.mark.parametrize("version", [1, 2, 3])
def test_every_old_version_is_upgraded(tmp_path, version):
    path, files = recorded(tmp_path)
    fresh = schema(path)
    runs = query(path, "SELECT id, label, file_sha256, summary_json, created_at FROM runs ORDER BY id")
    downgrade(path, version)
    old = path.read_bytes()
    warnings = []
    with ObservationStore(path, warn=warnings.append) as store:
        assert [r["id"] for r in store.runs()] == ["one", "two"]
    assert schema(path) == fresh
    assert query(path, "SELECT id, label, file_sha256, summary_json, created_at FROM runs ORDER BY id") == runs
    if version > 1:
        assert snapshots(path) == {n: f.read_bytes() for n, f in files.items()}
    copy, = migrations.backups(path)
    assert query(copy, "PRAGMA user_version") == [(version,)] and len(copy.read_bytes()) == len(old)
    assert f"имеет схему {version}" in warnings[0] and str(copy) in warnings[1] and "сверены" in warnings[2]
    history = query(path, "SELECT version, applied_at IS NULL, backup FROM schema_migrations ORDER BY version")
    assert history == [(v, int(v <= version), None if v <= version else copy.name) for v in range(1, SCHEMA_VERSION + 1)]
    with ObservationStore(path, warn=pytest.fail):  # второй раз обновлять нечего
        pass


def boom(db):
    db.execute("DELETE FROM snapshots")
    raise ValueError("сбой посередине")


@pytest.mark.parametrize("step, message", [
    (Migration(5, "обрыв", "CREATE TABLE extra (x);", boom), "сбой посередине"),
    (Migration(5, "потеря", "DELETE FROM snapshots WHERE run_id='one';"), "изменило исходные данные: snapshots"),
    (Migration(5, "порча", "UPDATE runs SET label='другая';"), "изменило исходные данные: runs"),
    (Migration(5, "столбец", "ALTER TABLE runs DROP COLUMN label;"), "no such column: label"),
    (Migration(5, "ссылки", "PRAGMA defer_foreign_keys=ON; UPDATE model_aliases SET model_id=999;"), "оборванная ссылка"),
    (Migration(5, "ошибка SQL", "CREATE TABLE runs (x);"), "already exists"),
])
def test_bad_step_leaves_database_as_it_was(tmp_path, monkeypatch, step, message):
    path, _ = recorded(tmp_path)
    content, before = snapshots(path), schema(path)
    use(monkeypatch, step)
    with pytest.raises(StorageError, match="база осталась прежней") as e:
        with ObservationStore(path, warn=lambda text: None):
            pass
    assert message in str(e.value) and "копия сохранена" in str(e.value)
    assert schema(path) == before and snapshots(path) == content
    assert query(path, "PRAGMA user_version") == [(4,)] and query(path, "SELECT max(version) FROM schema_migrations") == [(4,)]


def test_failed_step_does_not_stop_collecting(tmp_path, monkeypatch):
    path, _ = recorded(tmp_path)
    use(monkeypatch, Migration(5, "обрыв", "", boom))
    warnings = []
    with record_run(path, "new", warn=warnings.append, provider="p", base_url="https://x.test", model="m",
                    requested_model="m", label="l", trusted=False) as rec:
        pass
    assert not rec.recorded and "прогон не будет записан" in warnings[-1]


def test_no_backup_no_upgrade(tmp_path, monkeypatch):
    path, _ = recorded(tmp_path)
    downgrade(path, 3)
    before = path.read_bytes()

    def full(*a):
        raise OSError("на диске нет места")

    monkeypatch.setattr(migrations.os, "replace", full)
    with pytest.raises(StorageError, match="на диске нет места"):
        with ObservationStore(path, warn=lambda text: None):
            pass
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.bak")) and not list(tmp_path.glob("*.partial"))


def test_leftover_of_interrupted_backup_is_removed(tmp_path):
    path, _ = recorded(tmp_path)
    downgrade(path, 3)
    stale = tmp_path / f"{path.name}.v3-20270101T000000000000Z.bak.partial"
    stale.write_bytes(b"x")
    with ObservationStore(path, warn=lambda text: None):
        pass
    assert not stale.exists() and len(migrations.backups(path)) == 1


def test_damaged_database_is_not_upgraded(tmp_path):
    path, _ = recorded(tmp_path)
    downgrade(path, 3)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE reference_runs")
    with pytest.raises(StorageError, match="нет таблицы reference_runs"):
        with ObservationStore(path, warn=lambda text: None):
            pass
    assert query(path, "PRAGMA user_version") == [(3,)]


def test_foreign_database_is_not_touched(tmp_path):
    for n, sql in enumerate(("CREATE TABLE notes (x)", "CREATE TABLE runs (run_uuid TEXT, name TEXT)")):
        path = tmp_path / f"{n}.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(sql)
        before = path.read_bytes()
        with pytest.raises(StorageError, match="не журнал backend-fingerprint"):
            with ObservationStore(path):
                pass
        assert path.read_bytes() == before


def test_version_must_agree_with_history(tmp_path):
    path, _ = recorded(tmp_path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM schema_migrations WHERE version=2")
    with pytest.raises(StorageError, match="не сходится с историей"):
        with ObservationStore(path):
            pass


def test_newer_database_names_the_program(tmp_path, monkeypatch):
    path, _ = recorded(tmp_path)
    with monkeypatch.context() as m:
        use(m, Migration(5, "будущее", "CREATE TABLE future (x);"))
        m.setattr(migrations, "__version__", "v9.0.0")
        with ObservationStore(path, warn=lambda text: None):
            pass
    before = path.read_bytes()
    with pytest.raises(StorageError, match="базу обновила программа v9.0.0"):
        with ObservationStore(path):
            pass
    assert path.read_bytes() == before


def _open(path, barrier, out):
    barrier.wait()
    try:
        with ObservationStore(path, warn=lambda text: None) as store:
            out.put(len(store.runs()))
    except Exception as e:
        out.put(repr(e))


def test_parallel_processes_upgrade_once(tmp_path):
    path, _ = recorded(tmp_path)
    downgrade(path, 2)
    ctx = multiprocessing.get_context("spawn")
    barrier, out = ctx.Barrier(4), ctx.Queue()
    jobs = [ctx.Process(target=_open, args=(path, barrier, out)) for _ in range(4)]
    for j in jobs:
        j.start()
    assert [out.get(timeout=60) for _ in jobs] == [2] * 4
    for j in jobs:
        j.join()
    assert len(migrations.backups(path)) == 1


def test_backup_includes_records_from_wal(tmp_path):
    """Последние записи ещё лежат в -wal, а соседний процесс держит базу открытой."""
    path, _ = recorded(tmp_path)
    downgrade(path, 3)
    with closing(sqlite3.connect(path)) as neighbour:
        neighbour.execute("PRAGMA journal_mode=WAL")
        with neighbour:
            neighbour.execute("UPDATE runs SET trust_note='свежее' WHERE id='one'")
        with ObservationStore(path, warn=lambda text: None):
            pass
    copy, = migrations.backups(path)
    assert query(copy, "SELECT trust_note FROM runs WHERE id='one'") == [("свежее",)]


# --- команды -----------------------------------------------------------------

def test_cli_reading_does_not_upgrade(tmp_path, capsys):
    path, _ = recorded(tmp_path)
    downgrade(path, 3)
    before, lib = path.read_bytes(), ["--library", str(tmp_path)]
    for cmd in (["models", "list"], ["history"], ["db", "status"], ["db", "migrate", "--dry-run"]):
        assert cli.main([*cmd, *lib]) == 0
    out = capsys.readouterr()
    assert out.err.count("файл не изменён") == 2 and "проверка на копии прошла, схема 3 → 4, прогонов 2" in out.out
    assert "история обновлений базы: ожидает" in out.out
    assert path.read_bytes() == before and not migrations.backups(path)


def test_cli_migrate_and_restore(tmp_path, capsys):
    path, _ = recorded(tmp_path)
    downgrade(path, 2)
    lib = ["--library", str(tmp_path)]
    assert cli.main(["db", "migrate", *lib]) == 0
    assert "схема 2 → 4, прогонов 2" in capsys.readouterr().out
    assert cli.main(["db", "migrate", *lib]) == 0
    assert "обновление не требуется" in capsys.readouterr().out
    with ObservationStore(path) as store:
        store.start_run("later", provider="p", base_url="https://x.test", model="m", requested_model="m", label="l", trusted=False)
    copy, = migrations.backups(path)
    assert cli.main(["db", "restore", str(copy), *lib]) == 0
    out = capsys.readouterr()
    assert "схемой 2, прогонов 2" in out.out and "later" in out.err
    assert query(path, "PRAGMA user_version") == [(2,)]
    saved = migrations.backups(path)[-1]
    assert "before-restore" in saved.name and len(query(saved, "SELECT 1 FROM runs")) == 3
    # И обратно: потерянный прогон возвращается из сохранённой базы.
    assert cli.main(["db", "restore", str(saved), *lib]) == 0
    assert len(query(path, "SELECT 1 FROM runs")) == 3
    with ObservationStore(path, warn=pytest.fail):
        pass


def test_cli_status_reports_problems(tmp_path, capsys):
    path, _ = recorded(tmp_path)
    lib = ["--library", str(tmp_path)]
    assert cli.main(["db", "status", *lib]) == 0
    assert "целостность: в порядке" in capsys.readouterr().out
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA user_version=99")
    assert cli.main(["db", "status", *lib]) == 1
    assert "новее поддерживаемой" in capsys.readouterr().out


def test_restore_rejects_wrong_files(tmp_path):
    path, _ = recorded(tmp_path)
    before = snapshots(path)
    junk, other = tmp_path / "junk.bak", tmp_path / "other.bak"
    junk.write_bytes(b"not a database" * 100)
    with closing(sqlite3.connect(other)) as db, db:
        db.execute("CREATE TABLE notes (x)")
    for bad in (junk, other, path, tmp_path / "missing.bak"):
        with pytest.raises(StorageError):
            migrations.restore(path, bad)
    assert snapshots(path) == before
