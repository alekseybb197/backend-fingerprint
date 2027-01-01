"""Версии схемы SQLite-журнала и безопасный переход между ними (ADR-0016).

Выпущенный шаг не меняется: базы, где он выполнен, второй раз его не увидят. Любое изменение схемы — новый шаг в конце
MIGRATIONS. Новая база проходит те же шаги с нуля, поэтому её схема не расходится с обновлённой.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend_fingerprint import __version__, measurements, summary
from backend_fingerprint.fingerprint import Fingerprint, canonical_model, utcnow

LOG_SINCE = 4          # с этой версии база хранит историю обновлений
BUSY_TIMEOUT_MS = 30_000  # обычное ожидание соседнего процесса
LOCK_TIMEOUT_MS = 60_000  # параллельный процесс может в это время делать копию большой базы


class StorageError(RuntimeError):
    """Ошибка журнала наблюдений. Сбор она не прерывает, но о потерянной записи нужно предупредить."""


def open_read_only(path: str | Path) -> sqlite3.Connection:
    file = Path(path).resolve()
    # Без файла -wal с базой никто не работает; immutable не создаёт рядом служебных файлов.
    mode = "mode=ro" if Path(f"{file}-wal").exists() else "immutable=1"
    return sqlite3.connect(f"{file.as_uri()}?{mode}", uri=True)


# --- шаги -------------------------------------------------------------------

V1 = """
CREATE TABLE IF NOT EXISTS providers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    base_url TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    canonical_name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS model_aliases (
    provider_id INTEGER NOT NULL REFERENCES providers(id),
    alias TEXT NOT NULL,
    model_id INTEGER NOT NULL REFERENCES models(id),
    PRIMARY KEY (provider_id, alias)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    provider_id INTEGER NOT NULL REFERENCES providers(id),
    model_id INTEGER NOT NULL REFERENCES models(id),
    requested_model TEXT NOT NULL,
    label TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL CHECK (status IN ('running', 'complete', 'failed')),
    file_path TEXT,
    file_sha256 TEXT,
    suite_sha256 TEXT NOT NULL,
    context_sha256 TEXT NOT NULL DEFAULT '',
    trusted_source INTEGER NOT NULL CHECK (trusted_source IN (0, 1)),
    coverage REAL,
    errors_count INTEGER,
    summary_json TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS pair_baselines (
    id TEXT PRIMARY KEY,
    provider_id INTEGER NOT NULL REFERENCES providers(id),
    model_id INTEGER NOT NULL REFERENCES models(id),
    suite_sha256 TEXT NOT NULL DEFAULT '',
    context_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('provisional', 'stable', 'superseded')),
    aggregate_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS baseline_runs (
    baseline_id TEXT NOT NULL REFERENCES pair_baselines(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id),
    PRIMARY KEY (baseline_id, run_id)
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    reference_type TEXT NOT NULL CHECK (reference_type IN ('trusted', 'consensus', 'pair_baseline')),
    reference_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    identity_json TEXT NOT NULL DEFAULT '{}',
    serving_json TEXT NOT NULL DEFAULT '{}',
    reliability_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS runs_pair_time ON runs(provider_id, model_id, context_sha256, created_at);
CREATE INDEX IF NOT EXISTS runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS aliases_model ON model_aliases(model_id);
CREATE INDEX IF NOT EXISTS baselines_pair ON pair_baselines(provider_id, model_id, context_sha256, created_at);
CREATE INDEX IF NOT EXISTS evaluations_run ON evaluations(run_id);
"""

V2 = """
CREATE TABLE IF NOT EXISTS snapshots (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    data BLOB NOT NULL
);
"""

V3 = """
ALTER TABLE model_aliases ADD COLUMN variant TEXT NOT NULL DEFAULT '';
ALTER TABLE model_aliases ADD COLUMN manual INTEGER NOT NULL DEFAULT 0;
ALTER TABLE runs ADD COLUMN alias TEXT NOT NULL DEFAULT '';
ALTER TABLE runs ADD COLUMN trust_note TEXT;
CREATE TABLE model_references (
    id INTEGER PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('trusted', 'consensus', 'provisional', 'none')),
    inputs_sha256 TEXT NOT NULL,
    runs_count INTEGER NOT NULL,
    providers_count INTEGER NOT NULL,
    parameters_json TEXT NOT NULL
);
CREATE TABLE reference_runs (
    reference_id INTEGER NOT NULL REFERENCES model_references(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    PRIMARY KEY (reference_id, run_id)
);
CREATE TABLE model_evaluations (
    reference_id INTEGER NOT NULL REFERENCES model_references(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    alias TEXT NOT NULL,
    verdict TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (reference_id, provider, alias)
);
CREATE INDEX references_model ON model_references(model_id, id);
"""

V4 = """
CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT,
    app_version TEXT,
    duration_ms INTEGER,
    backup TEXT
);
"""


V5 = """
CREATE TABLE measurements (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    format INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    data BLOB NOT NULL
);
ALTER TABLE runs ADD COLUMN variant TEXT NOT NULL DEFAULT '';
CREATE VIEW pairs AS
    SELECT replace(replace(replace(replace(replace(p.name, 'https://', ''), 'http://', ''), '/v1', ''), '/', '-'), ':', '-')
           || '-' || replace(replace(r.alias, '/', '-'), ':', '-') AS pair, p.name AS provider, r.alias AS alias, m.canonical_name AS model, r.variant AS variant,
           count(*) AS runs, sum(r.status = 'complete') AS complete, sum(r.trusted_source) AS trusted,
           min(r.created_at) AS first_run, max(r.created_at) AS last_run
    FROM runs r JOIN providers p ON p.id = r.provider_id JOIN models m ON m.id = r.model_id
    GROUP BY r.provider_id, r.alias, r.model_id, r.variant;
"""


def model_id_of(db: sqlite3.Connection, name: str) -> int:
    db.execute("INSERT OR IGNORE INTO models(canonical_name) VALUES (?)", (name,))
    return db.execute("SELECT id FROM models WHERE canonical_name=?", (name,)).fetchone()[0]


def drop_unused_models(db: sqlite3.Connection) -> None:
    reserved = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pair_baselines'").fetchone()
    db.execute("DELETE FROM models WHERE id NOT IN (SELECT model_id FROM model_aliases) AND id NOT IN (SELECT model_id FROM runs)"
               + (" AND id NOT IN (SELECT model_id FROM pair_baselines)" if reserved else ""))


def _canonicalize(db: sqlite3.Connection, ctx: Context) -> None:
    """Прежде каноническим именем служило имя у провайдера. Другое имя означает ручную связь, она сохраняется."""
    aliases = db.execute("SELECT a.provider_id, a.alias, a.model_id, m.canonical_name FROM model_aliases a "
                         "JOIN models m ON m.id=a.model_id").fetchall()
    for run_id, provider_id, model_id, requested in db.execute(
            "SELECT id, provider_id, model_id, requested_model FROM runs").fetchall():
        names = [alias for p, alias, m, _ in aliases if (p, m) == (provider_id, model_id)]
        exact = [n for n in names if requested == n or requested.endswith(f".{n}")]
        db.execute("UPDATE runs SET alias=? WHERE id=?", ((exact or names or [requested])[0], run_id))
    for provider_id, alias, model_id, canonical in aliases:
        name, variant = canonical_model(alias)
        manual = canonical != alias
        new_id = model_id if manual else model_id_of(db, name)
        db.execute("UPDATE model_aliases SET model_id=?, variant=?, manual=? WHERE provider_id=? AND alias=?",
                   (new_id, variant, 2 * manual, provider_id, alias))
        db.execute("UPDATE runs SET model_id=? WHERE provider_id=? AND alias=?", (new_id, provider_id, alias))
    drop_unused_models(db)


def _start_log(db: sqlite3.Connection, ctx: Context) -> None:
    """Прежние шаги выполнены до появления истории: когда именно, неизвестно, и выдумывать дату нельзя."""
    db.executemany("INSERT INTO schema_migrations(version, name) VALUES (?, ?)",
                   [(m.version, m.name) for m in MIGRATIONS if m.version < LOG_SINCE])


def snapshot_file(file_path: str | None, run_id: str, directory: Path | None) -> Path | None:
    """Файл полного снимка: по записанному пути или рядом с базой, если их перенесли вместе."""
    beside = [directory / Path(file_path).name] if directory and file_path else []
    return next((p for p in (*([Path(file_path)] if file_path else []), *beside) if p.is_file()), None)


def _keep_measurements(db: sqlite3.Connection, ctx: Context) -> None:
    """Вместо полного снимка в базе остаются замеры для сравнения, полный снимок живёт в файле.

    Если файла нет или он изменён, снимок сначала выгружается в каталог from-database: терять единственную копию нельзя.
    """
    rows = db.execute("SELECT s.run_id, s.data, r.file_path, r.file_sha256, a.variant FROM snapshots s JOIN runs r ON r.id=s.run_id "
                      "LEFT JOIN model_aliases a ON a.provider_id=r.provider_id AND a.alias=r.alias").fetchall()
    saved = 0
    for run_id, blob, file_path, sha256, variant in rows:
        try:
            raw, suffix = zlib.decompress(blob), "json"
        except zlib.error:
            raw, suffix = blob, "zlib"
        file = snapshot_file(file_path, run_id, ctx.directory)
        if ctx.directory and (file is None or file.read_bytes() != raw):
            safe = run_id if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", run_id) else hashlib.sha256(run_id.encode()).hexdigest()
            target = ctx.directory / "from-database" / f"{safe}.{suffix}"
            if not (target.is_file() and target.read_bytes() == raw):
                if target.exists():
                    target = target.with_name(f"{safe}-{hashlib.sha256(raw).hexdigest()[:8]}.{suffix}")
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(raw)
            saved += 1
            if suffix == "json" and hashlib.sha256(raw).hexdigest() == sha256:
                db.execute("UPDATE runs SET file_path=? WHERE id=?", (str(target), run_id))
        try:
            if hashlib.sha256(raw).hexdigest() != sha256:
                raise ValueError("не сходится с хешем")
            fp = Fingerprint.parse(raw, run_id)
            if fp.id != run_id:
                raise ValueError(f"лежит чужой снимок {fp.id}")
        except ValueError as e:
            ctx.notes.append(f"прогон {run_id} больше не участвует в сравнении: {' '.join(str(e).split())[:200]}")
            continue
        store_measurements(db, run_id, fp)
        db.execute("UPDATE runs SET variant=? WHERE id=?", (canonical_model(fp.canonical_model)[1] or variant or "", run_id))
    db.execute("UPDATE runs SET variant=coalesce((SELECT a.variant FROM model_aliases a WHERE a.provider_id=runs.provider_id "
               "AND a.alias=runs.alias), '') WHERE id NOT IN (SELECT run_id FROM measurements)")
    db.execute("DROP TABLE snapshots")
    # Таблицы, заведённые впрок и ни разу не заполнявшиеся.
    if not any(db.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in ("evaluations", "baseline_runs", "pair_baselines")):
        for table in ("evaluations", "baseline_runs", "pair_baselines"):
            db.execute(f"DROP TABLE {table}")
    if saved:
        ctx.notes.append(f"полных снимков без своего файла: {saved}, они выгружены в {ctx.directory / 'from-database'}")


def store_measurements(db: sqlite3.Connection, run_id: str, fp: Fingerprint) -> None:
    """Записывает замеры прогона и его сводку: позже по замерам её не собрать."""
    data = measurements.encode(fp)
    db.execute("INSERT INTO measurements(run_id, format, sha256, data) VALUES (?, ?, ?, ?)",
               (run_id, measurements.FORMAT, hashlib.sha256(data).hexdigest(), zlib.compress(data, 9)))
    db.execute("UPDATE runs SET summary_json=? WHERE id=?",
               (json.dumps(summary.of(fp), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False), run_id))


@dataclass
class Context:
    """Окружение шага: каталог базы (None для копии в памяти) и сообщения человеку."""
    directory: Path | None = None
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str
    data: Callable[[sqlite3.Connection, Context], None] | None = None  # перенос данных после изменения таблиц
    rewrites: tuple[str, ...] = ()  # исходные данные, которые шаг меняет намеренно: «таблица» или «таблица.столбец»


MIGRATIONS = (
    Migration(1, "журнал прогонов", V1),
    Migration(2, "сжатые копии снимков", V2),
    Migration(3, "канонические имена и эталоны моделей", V3, _canonicalize),
    Migration(4, "история обновлений базы", V4, _start_log),
    Migration(5, "в базе только замеры для сравнения", V5, _keep_measurements,
              ("snapshots", "runs.summary_json", "runs.file_path")),
)
SCHEMA_VERSION = MIGRATIONS[-1].version


def _apply(db: sqlite3.Connection, m: Migration, ctx: Context | None = None) -> None:
    for statement in m.sql.split(";"):  # executescript завершил бы открытую транзакцию
        if statement.strip():
            db.execute(statement)
    if m.data:
        m.data(db, ctx or Context())


# --- состояние --------------------------------------------------------------

@dataclass
class State:
    version: int
    empty: bool
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def pending(self) -> list[Migration]:
        return [m for m in MIGRATIONS if m.version > self.version]


def _tables(db: sqlite3.Connection) -> dict[str, set[str]]:
    names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    return {n: {r[1] for r in db.execute(f'PRAGMA table_info("{n}")')} for n in names}


def _history(db: sqlite3.Connection) -> list[dict[str, Any]]:
    fields = ("version", "name", "applied_at", "app_version", "duration_ms", "backup")
    return [dict(zip(fields, r)) for r in db.execute(f"SELECT {', '.join(fields)} FROM schema_migrations ORDER BY version")]


def inspect_version(db: sqlite3.Connection, path: str | Path) -> State:
    """Версия базы. Ошибка, если база чужая, новее программы или её версия не сходится с историей. Ничего не пишет."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    history = _history(db) if "schema_migrations" in tables and version >= LOG_SINCE else []
    if version > SCHEMA_VERSION:
        by = history[-1]["app_version"] if history else None
        raise StorageError(f"{path}: версия схемы {version} новее поддерживаемой {SCHEMA_VERSION}"
                           + (f", базу обновила программа {by}" if by else "")
                           + ". Обновите программу или верните прежнюю копию базы: db restore")
    # Таблица runs бывает и у других программ, поэтому сверяются её столбцы. Без неё допустимо только оборванное создание.
    ours = ({"requested_model", "file_sha256", "trusted_source"} <= {r[1] for r in db.execute("PRAGMA table_info(runs)")}
            if "runs" in tables else version == 0 and tables <= set(_expected(1)))
    if tables and not ours:
        raise StorageError(f"{path}: это не журнал backend-fingerprint, база не изменена")
    if version >= LOG_SINCE and [h["version"] for h in history] != list(range(1, version + 1)):
        raise StorageError(f"{path}: версия схемы {version} не сходится с историей обновлений "
                           f"({', '.join(str(h['version']) for h in history) or 'пуста'}); база не изменена, "
                           "верните последнюю копию: db restore")
    return State(version, not tables, history)


def stored_version(path: str | Path) -> int:
    """Версия схемы файла; сам файл не меняется."""
    try:
        db = open_read_only(path)
        try:
            return inspect_version(db, path).version
        finally:
            db.close()
    except sqlite3.Error as e:
        raise StorageError(f"{path}: {e}") from None


def _expected(version: int) -> dict[str, set[str]]:
    db = sqlite3.connect(":memory:")
    try:
        for m in MIGRATIONS[:version]:
            _apply(db, m)
        return _tables(db)
    finally:
        db.close()


def problems(db: sqlite3.Connection, version: int) -> list[str]:
    """Повреждения файла, оборванные ссылки и таблицы или столбцы, которых не хватает для заявленной версии."""
    out = [f"файл повреждён: {r[0]}" for r in db.execute("PRAGMA integrity_check(5)") if r[0] != "ok"]
    if out:
        return out
    out += [f"оборванная ссылка: {r[0]} → {r[2]}" for r in db.execute("PRAGMA foreign_key_check").fetchmany(5)]
    actual = _tables(db)
    for table, columns in _expected(version).items():
        if table not in actual:
            out.append(f"нет таблицы {table}")
        elif lost := columns - actual[table]:
            out.append(f"в таблице {table} нет столбцов: {', '.join(sorted(lost))}")
    return out


# Исходные наблюдения. Ни один шаг не должен их менять; model_id сюда не входит, он выводится из имени.
PROTECTED = {
    "providers": ("id", "name", "base_url"),
    "runs": ("id", "provider_id", "requested_model", "label", "endpoint", "created_at", "finished_at", "status", "file_path",
             "file_sha256", "suite_sha256", "context_sha256", "trusted_source", "trust_note", "coverage", "errors_count",
             "summary_json", "error"),
    "snapshots": ("run_id", "data"),
    "measurements": ("run_id", "format", "sha256", "data"),
}


def _watched(db: sqlite3.Connection, steps: list[Migration]) -> dict[str, list[str]]:
    """Столбцы исходных данных, которые есть до обновления и которые шаги не меняют намеренно."""
    actual, free = _tables(db), {x for m in steps for x in m.rewrites}
    return {t: [c for c in wanted if c in actual[t] and f"{t}.{c}" not in free]
            for t, wanted in PROTECTED.items() if t in actual and t not in free}


def digest(db: sqlite3.Connection, columns: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Хеши исходных данных по таблицам."""
    out = {}
    for table, names in columns.items():
        h = hashlib.sha256()
        for row in db.execute(f"SELECT {', '.join(names)} FROM {table} ORDER BY 1"):
            for value in row:
                raw = value if isinstance(value, bytes) else repr(value).encode()
                h.update(len(raw).to_bytes(8, "big") + raw)
        out[table] = h.hexdigest()
    return columns, out


# --- копия и обновление -----------------------------------------------------

def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def backup(path: Path, suffix: str) -> Path:
    """Проверенная копия базы рядом с ней. Недописанная копия под окончательным именем не появляется."""
    target = path.with_name(f"{path.name}.{suffix}-{_stamp()}.bak")
    partial = target.with_name(target.name + ".partial")
    try:
        source, copy = sqlite3.connect(path), None
        try:
            copy = sqlite3.connect(partial)
            source.backup(copy)
            copy.execute("PRAGMA journal_mode=DELETE")  # копия должна читаться одним файлом
            bad = [r[0] for r in copy.execute("PRAGMA integrity_check(1)") if r[0] != "ok"]
        finally:
            source.close()
            if copy is not None:
                copy.close()
        if bad:
            raise StorageError(f"{path}: база повреждена, обновление не начато: {bad[0]}")
        shutil.copymode(path, partial)
        with open(partial, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(partial, target)
    except (OSError, sqlite3.Error) as e:
        raise StorageError(f"{path}: не удалось сделать копию, база не изменена: {e}") from None
    finally:
        partial.unlink(missing_ok=True)
    return target


def backups(path: Path) -> list[Path]:
    """Копии базы, новые в конце."""
    return sorted(path.parent.glob(f"{path.name}.*.bak"), key=lambda p: p.name.rsplit("-", 1)[-1])


def migrate(db: sqlite3.Connection, path: Path | None, warn: Callable[[str], None] = lambda text: None) -> State:
    """Доводит базу до SCHEMA_VERSION: копия, все шаги и сверка данных в одной транзакции.

    path — файл базы; None означает копию в памяти, ей резервная копия не нужна. При любой ошибке база остаётся прежней.
    """
    where = path or "копия базы"
    saved = None
    db.execute(f"PRAGMA busy_timeout={LOCK_TIMEOUT_MS}")
    try:
        # Блокировка берётся до копии: иначе запись соседнего процесса могла бы попасть в базу, но не в копию.
        db.execute("BEGIN IMMEDIATE")
        try:
            state = inspect_version(db, where)
            if not state.pending:  # обновил параллельный процесс
                db.rollback()
                return state
            if path and not state.empty:
                warn(f"база {path} имеет схему {state.version}, программе {__version__} нужна {SCHEMA_VERSION}: "
                     f"обновляю ({'; '.join(m.name for m in state.pending)}). Прежние версии программы её не откроют")
                for stale in path.parent.glob(f"{path.name}.v*.bak.partial*"):  # след аварийно прерванного обновления
                    stale.unlink(missing_ok=True)
                saved = backup(path, f"v{state.version}")
                warn(f"копия базы до обновления: {saved}")
            if not state.empty and state.version and (bad := problems(db, state.version)):
                raise StorageError("; ".join(bad))
            columns, before = digest(db, _watched(db, state.pending))
            done = []
            ctx = Context(path.parent.resolve() if path else None)
            for m in state.pending:
                started = time.monotonic()
                try:
                    _apply(db, m, ctx)
                except Exception as e:
                    raise StorageError(f"шаг {m.version} «{m.name}»: {type(e).__name__}: {e}") from e
                spent = round((time.monotonic() - started) * 1000)
                done.append((m.version, m.name, utcnow(), __version__, spent, saved.name if saved else None))
            # История пишется в конце: таблица для неё создаётся одним из шагов.
            db.executemany("INSERT OR REPLACE INTO schema_migrations(version, name, applied_at, app_version, duration_ms, backup) "
                           "VALUES (?, ?, ?, ?, ?, ?)", done)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            if bad := problems(db, SCHEMA_VERSION):
                raise StorageError("после обновления: " + "; ".join(bad))
            changed = [t for t, h in digest(db, columns)[1].items() if h != before[t]]
            if changed:
                raise StorageError(f"обновление изменило исходные данные: {', '.join(changed)}")
            db.commit()
        except BaseException:
            db.rollback()
            raise
    except (StorageError, sqlite3.Error) as e:
        kept = f"; копия сохранена: {saved}" if saved else ""
        raise StorageError(f"{where}: обновление отменено, база осталась прежней: {e}{kept}") from None
    finally:
        db.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    for note in ctx.notes:
        warn(note)
    if saved:
        try:
            db.execute("VACUUM")  # место удалённых таблиц; если база занята, его займут новые записи
        except sqlite3.OperationalError:
            pass
        warn(f"база обновлена до схемы {SCHEMA_VERSION}, исходные данные сверены")
    return inspect_version(db, where)


def restore(path: Path, source: Path) -> dict[str, Any]:
    """Возвращает базу из копии. Нынешняя база перед этим тоже копируется."""
    if path.resolve() == source.resolve():
        raise StorageError("копия и база — один и тот же файл")
    try:
        copy = open_read_only(source)
        try:
            version = copy.execute("PRAGMA user_version").fetchone()[0]
            tables = _tables(copy)
            if "runs" not in tables:
                raise StorageError(f"{source}: это не журнал backend-fingerprint")
            if bad := [r[0] for r in copy.execute("PRAGMA integrity_check(1)") if r[0] != "ok"]:
                raise StorageError(f"{source}: копия повреждена: {bad[0]}")
            ids = {r[0] for r in copy.execute("SELECT id FROM runs")}
            saved, lost = None, []
            if path.exists():
                saved = backup(path, "before-restore")
                with_runs = open_read_only(saved)
                try:
                    if "runs" in _tables(with_runs):
                        lost = sorted({r[0] for r in with_runs.execute("SELECT id FROM runs")} - ids)
                finally:
                    with_runs.close()
            # Через SQLite, а не заменой файла: рядом могли остаться -wal и -shm прежней базы.
            target = sqlite3.connect(path, timeout=LOCK_TIMEOUT_MS / 1000)
            try:
                copy.backup(target)
            finally:
                target.close()
        finally:
            copy.close()
    except (OSError, sqlite3.Error) as e:
        raise StorageError(f"не удалось вернуть {source}: {e}") from None
    return {"version": version, "runs": len(ids), "saved": saved, "lost": lost}
