"""SQLite-журнал прогонов: справочники, исходные наблюдения и будущие агрегаты.

JSON остаётся полным и самодостаточным отпечатком. В базе хранятся только координаты
наблюдения, ссылка и хеш файла, сводка и служебные поля для последующей аналитики.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backend_fingerprint.client import sanitize_url
from backend_fingerprint.fingerprint import Fingerprint, utcnow

SCHEMA_VERSION = 1
DB_FILENAME = "observations.sqlite3"

SCHEMA = """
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

CREATE INDEX IF NOT EXISTS runs_pair_time
    ON runs(provider_id, model_id, context_sha256, created_at);
CREATE INDEX IF NOT EXISTS runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS aliases_model ON model_aliases(model_id);
CREATE INDEX IF NOT EXISTS baselines_pair
    ON pair_baselines(provider_id, model_id, context_sha256, created_at);
CREATE INDEX IF NOT EXISTS evaluations_run ON evaluations(run_id);
"""


class StorageError(RuntimeError):
    """Ошибка журнала наблюдений. Сбор она не прерывает, но о потерянной записи нужно предупредить."""


def database_path(library_dir: str | Path) -> Path:
    return Path(library_dir) / DB_FILENAME


def _coverage(fp: Fingerprint) -> float | None:
    actual = {"tok": len(fp.tokenizer_deltas), "lp": len(fp.logprobs),
              "smp": len(fp.samples), "beh": len(fp.behavior), "tpl": len(fp.template), "num": len(fp.numbers)}
    planned = {k: v for k, v in fp.planned_probes.items() if v > 0}
    total = sum(planned.values())
    if not total:
        return None
    complete = sum(min(actual.get(k, 0), count) for k, count in planned.items())
    return round(complete / total, 4)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ObservationStore:
    """Небольшой синхронный store; вызовы короткие, сеть вне транзакций SQLite."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.conn: sqlite3.Connection | None = None

    def __enter__(self) -> "ObservationStore":
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path, timeout=5.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute("PRAGMA journal_mode=WAL")
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise StorageError(f"{self.path}: версия схемы {version} новее поддерживаемой {SCHEMA_VERSION}")
            if version == 0:
                self.conn.executescript(SCHEMA)
                self.conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        except StorageError:
            self._close()
            raise
        except (OSError, sqlite3.Error) as e:
            self._close()
            raise StorageError(f"{self.path}: {e}") from None
        return self

    def __exit__(self, *exc: object) -> None:
        self._close()

    def _close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def _db(self) -> sqlite3.Connection:
        if self.conn is None:
            raise StorageError("SQLite-журнал не открыт")
        return self.conn

    def start_run(
        self,
        run_id: str,
        *,
        provider: str,
        base_url: str,
        model: str,
        requested_model: str,
        label: str,
        trusted: bool,
        suite_sha256: str = "",
    ) -> None:
        """Добавляет новое наблюдение до сетевых запросов; никогда не перезаписывает старые runs."""
        endpoint = sanitize_url(base_url)
        db = self._db()
        try:
            with db:
                db.execute("INSERT INTO providers(name, base_url) VALUES (?, ?) "
                           "ON CONFLICT(name) DO UPDATE SET base_url=excluded.base_url", (provider, endpoint))
                provider_id = db.execute("SELECT id FROM providers WHERE name=?", (provider,)).fetchone()[0]
                linked = db.execute("SELECT model_id FROM model_aliases WHERE provider_id=? AND alias=?",
                                    (provider_id, model)).fetchone()
                if linked is not None:
                    # Ручное сопоставление alias с канонической моделью имеет приоритет над её именем.
                    model_id = linked[0]
                else:
                    db.execute("INSERT OR IGNORE INTO models(canonical_name) VALUES (?)", (model,))
                    model_id = db.execute("SELECT id FROM models WHERE canonical_name=?", (model,)).fetchone()[0]
                    db.execute("INSERT INTO model_aliases(provider_id, alias, model_id) VALUES (?, ?, ?)",
                               (provider_id, model, model_id))
                db.execute(
                    """INSERT INTO runs(
                           id, provider_id, model_id, requested_model, label, endpoint, created_at,
                           status, suite_sha256, trusted_source
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)""",
                    (run_id, provider_id, model_id, requested_model, label, endpoint, utcnow(),
                     suite_sha256, int(trusted)),
                )
        except StorageError:
            raise
        except sqlite3.Error as e:
            raise StorageError(f"не удалось начать прогон {run_id}: {e}") from None

    def complete_run(self, run_id: str, fp: Fingerprint, file_path: str | Path) -> None:
        """Привязывает уже сохранённый JSON; digest позволяет позже обнаружить подмену/перемещение."""
        path = Path(file_path).expanduser().resolve()
        try:
            digest = _file_sha256(path)
            summary_json = json.dumps(fp.summary, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False)
            db = self._db()
            with db:
                cur = db.execute(
                    """UPDATE runs SET status='complete', finished_at=?, file_path=?, file_sha256=?,
                           suite_sha256=?, context_sha256=?, coverage=?, errors_count=?, summary_json=?, error=NULL
                       WHERE id=? AND status='running'""",
                    (utcnow(), str(path), digest, fp.suite_sha256, fp.context_sha256, _coverage(fp),
                     len(fp.errors), summary_json, run_id),
                )
                if cur.rowcount != 1:
                    raise StorageError(f"активный прогон {run_id} не найден")
        except StorageError:
            raise
        except (OSError, sqlite3.Error, TypeError, ValueError) as e:
            raise StorageError(f"не удалось завершить прогон {run_id}: {e}") from None

    def fail_run(self, run_id: str, error: BaseException) -> None:
        text = " ".join(f"{type(error).__name__}: {error}".split())[:1000]
        db = self._db()
        try:
            with db:
                cur = db.execute("UPDATE runs SET status='failed', finished_at=?, error=? "
                                 "WHERE id=? AND status='running'", (utcnow(), text, run_id))
                if cur.rowcount != 1:
                    raise StorageError(f"активный прогон {run_id} не найден")
        except StorageError:
            raise
        except sqlite3.Error as e:
            raise StorageError(f"не удалось отметить сбой прогона {run_id}: {e}") from None

    def runs(self, *, model: str | None = None, provider: str | None = None) -> list[dict[str, Any]]:
        """Прогоны от старых к новым. model — часть имени модели или метки, provider — часть имени провайдера."""
        try:
            rows = self._db().execute(
                """SELECT r.id, p.name AS provider, m.canonical_name AS model, r.label, r.status, r.created_at,
                          r.finished_at, r.file_path, r.file_sha256, r.context_sha256, r.trusted_source AS trusted,
                          r.coverage, r.errors_count, r.summary_json, r.error
                   FROM runs r JOIN providers p ON p.id=r.provider_id JOIN models m ON m.id=r.model_id
                   ORDER BY r.created_at, r.rowid""").fetchall()
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать журнал: {e}") from None
        out = []
        for row in map(dict, rows):
            # Фильтр в Python: LIKE в SQLite не различает регистр только для латиницы.
            if model and not any(model.casefold() in row[k].casefold() for k in ("model", "label")):
                continue
            if provider and provider.casefold() not in row["provider"].casefold():
                continue
            row["summary"] = json.loads(row.pop("summary_json") or "{}")
            row["trusted"] = bool(row["trusted"])
            out.append(row)
        return out


class RunRecord:
    """Запись одного прогона. Без store ничего не делает: журнал недоступен, сбор продолжается."""

    def __init__(self, store: ObservationStore | None, run_id: str, warn: Callable[[str], None]):
        self._store, self._run_id, self._warn = store, run_id, warn
        self.recorded = False

    def complete(self, fp: Fingerprint, file_path: str | Path) -> None:
        if self._store is None:
            return
        try:
            self._store.complete_run(self._run_id, fp, file_path)
            self.recorded = True
        except StorageError as e:
            self._warn(f"SQLite-журнал: отпечаток сохранён, но прогон не записан: {e}")


@contextmanager
def record_run(path: str | Path, run_id: str, *, warn: Callable[[str], None], **start: Any) -> Iterator[RunRecord]:
    """Ведёт запись прогона. Ошибка журнала превращается в предупреждение, ошибка сбора — в статус failed."""
    store = ObservationStore(path)
    try:
        store.__enter__()
        store.start_run(run_id, **start)
    except StorageError as e:
        store.__exit__()
        warn(f"SQLite-журнал недоступен, прогон не будет записан: {e}")
        yield RunRecord(None, run_id, warn)
        return
    record = RunRecord(store, run_id, warn)
    try:
        yield record
    except BaseException as e:
        if not record.recorded:
            try:
                store.fail_run(run_id, e)
            except StorageError as lost:
                warn(f"SQLite-журнал: сбой прогона не записан: {lost}")
        raise
    finally:
        store.__exit__()
