"""SQLite-журнал прогонов: справочники, исходные наблюдения и будущие агрегаты.

В базе хранятся координаты наблюдения, ссылка и хеш файла, сводка и сжатая копия самого файла.
Поэтому одной базы достаточно, чтобы сравнивать снимки; JSON остаётся удобной для чтения формой.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backend_fingerprint.client import sanitize_url
from backend_fingerprint.fingerprint import Fingerprint, canonical_model, utcnow

SCHEMA_VERSION = 3
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024  # защита от сжатой «бомбы» в чужой базе
log = logging.getLogger(__name__)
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
    variant TEXT NOT NULL DEFAULT '',
    manual INTEGER NOT NULL DEFAULT 0,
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
    error TEXT,
    alias TEXT NOT NULL DEFAULT '',
    trust_note TEXT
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

CREATE TABLE IF NOT EXISTS snapshots (
    run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    data BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS model_references (
    id INTEGER PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('trusted', 'consensus', 'provisional', 'none')),
    inputs_sha256 TEXT NOT NULL,
    runs_count INTEGER NOT NULL,
    providers_count INTEGER NOT NULL,
    parameters_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reference_runs (
    reference_id INTEGER NOT NULL REFERENCES model_references(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    PRIMARY KEY (reference_id, run_id)
);

CREATE TABLE IF NOT EXISTS model_evaluations (
    reference_id INTEGER NOT NULL REFERENCES model_references(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    alias TEXT NOT NULL,
    verdict TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (reference_id, provider, alias)
);

CREATE INDEX IF NOT EXISTS references_model ON model_references(model_id, id);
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
    """Журнал библиотеки; путь к самому журналу возвращается как есть."""
    p = Path(library_dir)
    return p if p.is_file() else p / DB_FILENAME


def _unpack(blob: bytes, sha256: str) -> bytes:
    """Содержимое файла снимка; несовпадение хеша — ошибка."""
    stream = zlib.decompressobj()
    try:
        data = stream.decompress(blob, MAX_SNAPSHOT_BYTES)
    except zlib.error as e:
        raise StorageError(f"копия снимка повреждена: {e}") from None
    if not stream.eof:
        raise StorageError("копия снимка оборвана или слишком велика")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise StorageError("копия снимка не сходится с хешем")
    return data


def _open_read_only(path: str | Path) -> sqlite3.Connection:
    file = Path(path).resolve()
    # Без файла -wal с базой никто не работает; immutable не создаёт рядом служебных файлов.
    mode = "mode=ro" if Path(f"{file}-wal").exists() else "immutable=1"
    return sqlite3.connect(f"{file.as_uri()}?{mode}", uri=True)


def read_snapshots(path: str | Path) -> list[tuple[str, bytes]]:
    """Все снимки из журнала. База открывается только для чтения: присланный файл менять нельзя."""
    out = []
    try:
        db = _open_read_only(path)
        try:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='snapshots'").fetchone():
                raise StorageError(f"{path}: в журнале нет снимков, только сводки; выполните library pack")
            for run_id, blob, sha256 in db.execute(
                    "SELECT s.run_id, s.data, r.file_sha256 FROM snapshots s JOIN runs r ON r.id=s.run_id "
                    "ORDER BY r.created_at, r.rowid"):
                try:
                    out.append((run_id, _unpack(blob, sha256)))
                except StorageError as e:
                    log.warning("пропускаю %s из %s: %s", run_id, path, e)
        finally:
            db.close()
    except sqlite3.Error as e:
        raise StorageError(f"{path}: {e}") from None
    return out


def _coverage(fp: Fingerprint) -> float | None:
    actual = {"tok": len(fp.tokenizer_deltas), "lp": len(fp.logprobs),
              "smp": len(fp.samples), "beh": len(fp.behavior), "tpl": len(fp.template), "num": len(fp.numbers)}
    planned = {k: v for k, v in fp.planned_probes.items() if v > 0}
    total = sum(planned.values())
    if not total:
        return None
    complete = sum(min(actual.get(k, 0), count) for k, count in planned.items())
    return round(complete / total, 4)


class ObservationStore:
    """Небольшой синхронный store; вызовы короткие, сеть вне транзакций SQLite."""

    def __init__(self, path: str | Path, *, copy: bool = False):
        """copy — работать с копией в памяти: присланную базу менять нельзя, даже ради новой схемы."""
        self.path = Path(path)
        self.copy = copy
        self.conn: sqlite3.Connection | None = None

    def __enter__(self) -> "ObservationStore":
        try:
            if self.copy:
                self.conn = sqlite3.connect(":memory:")
                source = _open_read_only(self.path)
                try:
                    source.backup(self.conn)
                finally:
                    source.close()
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.conn = sqlite3.connect(self.path, timeout=5.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute("PRAGMA journal_mode=WAL")
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise StorageError(f"{self.path}: версия схемы {version} новее поддерживаемой {SCHEMA_VERSION}")
            if version < SCHEMA_VERSION:
                self._upgrade()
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

    def _upgrade(self) -> None:
        """Версия 2 добавила snapshots, версия 3 — канонические имена и эталоны. Всё в одной транзакции."""
        db = self._db()
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version >= SCHEMA_VERSION:  # обновил параллельный процесс
                return
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    db.execute(statement)
            added = (("model_aliases", "variant", "TEXT NOT NULL DEFAULT ''"),
                     ("model_aliases", "manual", "INTEGER NOT NULL DEFAULT 0"),
                     ("runs", "alias", "TEXT NOT NULL DEFAULT ''"), ("runs", "trust_note", "TEXT"))
            for table, column, kind in added:
                if column not in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            self._canonicalize(db)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _canonicalize(self, db: sqlite3.Connection) -> None:
        """Прежде каноническим именем служило имя у провайдера. Другое имя означает ручную связь, она сохраняется."""
        aliases = db.execute("SELECT a.provider_id, a.alias, a.model_id, m.canonical_name FROM model_aliases a "
                             "JOIN models m ON m.id=a.model_id").fetchall()
        for run in db.execute("SELECT id, provider_id, model_id, requested_model FROM runs WHERE alias=''").fetchall():
            names = [a["alias"] for a in aliases if (a["provider_id"], a["model_id"]) == (run["provider_id"], run["model_id"])]
            exact = [n for n in names if run["requested_model"] == n or run["requested_model"].endswith(f".{n}")]
            db.execute("UPDATE runs SET alias=? WHERE id=?", ((exact or names or [run["requested_model"]])[0], run["id"]))
        for a in aliases:
            name, variant = canonical_model(a["alias"])
            manual = a["canonical_name"] != a["alias"]
            model_id = a["model_id"] if manual else self._model_id(db, name)
            db.execute("UPDATE model_aliases SET model_id=?, variant=?, manual=? WHERE provider_id=? AND alias=?",
                       (model_id, variant, 2 * manual, a["provider_id"], a["alias"]))
            db.execute("UPDATE runs SET model_id=? WHERE provider_id=? AND alias=?",
                       (model_id, a["provider_id"], a["alias"]))
        self._drop_unused_models(db)

    @staticmethod
    def _model_id(db: sqlite3.Connection, name: str) -> int:
        db.execute("INSERT OR IGNORE INTO models(canonical_name) VALUES (?)", (name,))
        return db.execute("SELECT id FROM models WHERE canonical_name=?", (name,)).fetchone()[0]

    @staticmethod
    def _drop_unused_models(db: sqlite3.Connection) -> None:
        db.execute("DELETE FROM models WHERE id NOT IN (SELECT model_id FROM model_aliases) "
                   "AND id NOT IN (SELECT model_id FROM runs) AND id NOT IN (SELECT model_id FROM pair_baselines)")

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
        created_at: str | None = None,
        canonical: str | None = None,
    ) -> None:
        """Добавляет новое наблюдение до сетевых запросов; никогда не перезаписывает старые runs.

        canonical относится к этому прогону и запоминается для следующих. Прежние прогоны остаются на месте:
        локальный сервер под одним именем («default») в разное время раздаёт разные модели.
        """
        endpoint = sanitize_url(base_url)
        db = self._db()
        try:
            with db:
                db.execute("INSERT INTO providers(name, base_url) VALUES (?, ?) "
                           "ON CONFLICT(name) DO UPDATE SET base_url=excluded.base_url", (provider, endpoint))
                provider_id = db.execute("SELECT id FROM providers WHERE name=?", (provider,)).fetchone()[0]
                linked = db.execute("SELECT model_id FROM model_aliases WHERE provider_id=? AND alias=?",
                                    (provider_id, model)).fetchone()
                if canonical:
                    model_id = self._model_id(db, canonical_model(canonical)[0])
                    db.execute("INSERT INTO model_aliases(provider_id, alias, model_id, variant, manual) VALUES (?, ?, ?, ?, 2) "
                               "ON CONFLICT(provider_id, alias) DO UPDATE SET variant=excluded.variant, "
                               "manual=CASE WHEN model_id=excluded.model_id THEN manual ELSE 2 END, model_id=excluded.model_id",
                               (provider_id, model, model_id, canonical_model(canonical)[1] or canonical_model(model)[1]))
                elif linked is not None:
                    model_id = linked[0]
                else:
                    name, variant = canonical_model(model)
                    # Связь, заданную вручную для всех провайдеров, получает и новый провайдер.
                    model_id = next((row[1] for row in db.execute("SELECT alias, model_id FROM model_aliases WHERE manual=1")
                                     if canonical_model(row[0])[0] == name), None) or self._model_id(db, name)
                    db.execute("INSERT INTO model_aliases(provider_id, alias, model_id, variant) VALUES (?, ?, ?, ?)",
                               (provider_id, model, model_id, variant))
                db.execute(
                    """INSERT INTO runs(
                           id, provider_id, model_id, requested_model, label, endpoint, created_at,
                           status, suite_sha256, trusted_source, alias
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)""",
                    (run_id, provider_id, model_id, requested_model, label, endpoint, created_at or utcnow(),
                     suite_sha256, int(trusted), model),
                )
        except StorageError:
            raise
        except sqlite3.Error as e:
            raise StorageError(f"не удалось начать прогон {run_id}: {e}") from None

    def complete_run(self, run_id: str, fp: Fingerprint, file_path: str | Path) -> None:
        """Привязывает уже сохранённый JSON; digest позволяет позже обнаружить подмену/перемещение."""
        path = Path(file_path).expanduser().resolve()
        try:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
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
                db.execute("INSERT INTO snapshots(run_id, data) VALUES (?, ?)", (run_id, zlib.compress(data, 9)))
        except StorageError:
            raise
        except (OSError, sqlite3.Error, TypeError, ValueError) as e:
            raise StorageError(f"не удалось завершить прогон {run_id}: {e}") from None

    def pack(self) -> dict[str, int]:
        """Добавляет в базу файлы прогонов, записанных до появления таблицы snapshots."""
        count = {"added": 0, "present": 0, "missing": 0, "changed": 0}
        try:
            db = self._db()
            count["present"] = db.execute("SELECT count(*) FROM snapshots").fetchone()[0]
            rows = db.execute("SELECT id, file_path, file_sha256 FROM runs WHERE status='complete' "
                              "AND id NOT IN (SELECT run_id FROM snapshots)").fetchall()
            for row in rows:
                # База и файлы могли переехать вместе, поэтому файл ищется и рядом с базой.
                path = next((p for p in (Path(row["file_path"]), self.path.parent / Path(row["file_path"]).name)
                             if p.is_file()), None)
                if path is None:
                    count["missing"] += 1
                    continue
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != row["file_sha256"]:
                    count["changed"] += 1
                    continue
                with db:
                    db.execute("INSERT INTO snapshots(run_id, data) VALUES (?, ?)", (row["id"], zlib.compress(data, 9)))
                count["added"] += 1
        except (OSError, sqlite3.Error) as e:
            raise StorageError(f"{self.path}: {e}") from None
        return count

    def snapshot(self, run_id: str) -> bytes | None:
        try:
            row = self._db().execute("SELECT s.data, r.file_sha256 FROM snapshots s JOIN runs r ON r.id=s.run_id "
                                     "WHERE s.run_id=?", (run_id,)).fetchone()
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать снимок {run_id}: {e}") from None
        return _unpack(row[0], row[1]) if row else None

    # --- канонические модели, доверие и эталоны (ADR-0015) -----------------

    def canonical_of(self, run_id: str) -> str | None:
        row = self._db().execute("SELECT m.canonical_name FROM runs r JOIN models m ON m.id=r.model_id WHERE r.id=?",
                                 (run_id,)).fetchone()
        return row[0] if row else None

    def given_name(self, run_id: str) -> str:
        """Имя со сборкой, если из имени у провайдера их не вывести; иначе пусто. Записывается в снимок."""
        row = self._db().execute(
            "SELECT r.alias, m.canonical_name, a.variant FROM runs r JOIN models m ON m.id=r.model_id "
            "JOIN model_aliases a ON a.provider_id=r.provider_id AND a.alias=r.alias WHERE r.id=?", (run_id,)).fetchone()
        if row is None or canonical_model(row[0]) == (row[1], row[2]):
            return ""
        return f"{row[1]}-{row[2]}" if row[2] else row[1]

    def resolve_model(self, name: str) -> str | None:
        """Каноническое имя по самому имени, имени у провайдера или записи с префиксами и суффиксами."""
        rows = self._db().execute("SELECT m.canonical_name, a.alias FROM models m "
                                  "LEFT JOIN model_aliases a ON a.model_id=m.id ORDER BY m.id").fetchall()
        for wanted in (name.casefold(), canonical_model(name)[0]):
            for canonical, alias in rows:
                if wanted in (canonical.casefold(), (alias or "").casefold()):
                    return canonical
        return None

    def link_model(self, alias: str, canonical: str, provider: str | None = None) -> set[str]:
        """Связывает имя у провайдера с канонической моделью. Возвращает модели, чьи эталоны надо пересчитать."""
        db = self._db()
        try:
            with db:
                rows = [r for r in db.execute(
                    "SELECT a.provider_id, a.alias, a.model_id, m.canonical_name FROM model_aliases a JOIN models m ON m.id=a.model_id "
                    "JOIN providers p ON p.id=a.provider_id WHERE ? IS NULL OR p.name=?", (provider, provider))
                    if r["alias"].casefold() == alias.casefold()
                    or (provider is None and canonical_model(r["alias"])[0] == canonical_model(alias)[0])]
                if not rows:
                    raise StorageError(f"имени {alias!r} в журнале нет" + (f" у провайдера {provider}" if provider else ""))
                model_id = self._model_id(db, canonical)
                for r in rows:
                    db.execute("UPDATE model_aliases SET model_id=?, manual=? WHERE provider_id=? AND alias=?",
                               (model_id, 2 if provider else 1, r["provider_id"], r["alias"]))
                    # Прогоны того же имени, отнесённые при сборе к другой модели, не переносятся.
                    db.execute("UPDATE runs SET model_id=? WHERE provider_id=? AND alias=? AND model_id=?",
                               (model_id, r["provider_id"], r["alias"], r["model_id"]))
                self._drop_unused_models(db)
        except sqlite3.Error as e:
            raise StorageError(f"не удалось связать {alias!r}: {e}") from None
        return {canonical} | {r["canonical_name"] for r in rows}

    def set_trust(self, run_ids: list[str], trusted: bool, note: str | None = None) -> set[str]:
        """Меняет доверие к прогонам. Файл снимка не трогается: его хеш должен сходиться."""
        db = self._db()
        models = set()
        try:
            with db:
                for run_id in run_ids:
                    cur = db.execute("UPDATE runs SET trusted_source=?, trust_note=? WHERE id=? AND status='complete'",
                                     (int(trusted), note, run_id))
                    if cur.rowcount != 1:
                        raise StorageError(f"готового прогона {run_id} в журнале нет")
                    models.add(self.canonical_of(run_id))
        except sqlite3.Error as e:
            raise StorageError(f"не удалось изменить доверие: {e}") from None
        return models

    def import_file(self, path: str | Path, provider: str | None = None, canonical: str | None = None) -> str | None:
        """Добавляет снимок, снятый без журнала. Возвращает каноническое имя или None, если прогон уже записан."""
        fp = Fingerprint.load(path)
        db = self._db()
        if db.execute("SELECT 1 FROM runs WHERE id=?", (fp.id,)).fetchone():
            return None
        url = sanitize_url(fp.endpoint.base_url)
        known = db.execute("SELECT name FROM providers WHERE base_url=? ORDER BY id", (url,)).fetchone()
        self.start_run(fp.id, provider=provider or (known[0] if known else url), base_url=url, model=fp.endpoint.model,
                       requested_model=fp.endpoint.model, label=fp.label, trusted=fp.trusted,
                       suite_sha256=fp.suite_sha256, created_at=fp.created_at,
                       canonical=canonical or fp.canonical_model or None)
        self.complete_run(fp.id, fp, path)
        return self.canonical_of(fp.id)

    def model_runs(self, canonical: str | None = None) -> list[dict[str, Any]]:
        """Готовые прогоны со снимками: одной модели или всех."""
        out = []
        try:
            for row in self._db().execute(
                    "SELECT r.id, p.name AS provider, r.alias, a.variant, m.canonical_name AS canonical, "
                    "r.trusted_source AS trusted, s.data, r.file_sha256 FROM runs r JOIN snapshots s ON s.run_id=r.id "
                    "JOIN providers p ON p.id=r.provider_id JOIN models m ON m.id=r.model_id "
                    "LEFT JOIN model_aliases a ON a.provider_id=r.provider_id AND a.alias=r.alias "
                    "WHERE r.status='complete' AND (? IS NULL OR m.canonical_name=?) ORDER BY r.created_at, r.rowid",
                    (canonical, canonical)):
                item = dict(row)
                try:
                    item["fp"] = Fingerprint.parse(_unpack(item.pop("data"), item.pop("file_sha256")), row["id"])
                except (StorageError, ValueError) as e:
                    log.warning("пропускаю %s: %s", row["id"], e)
                    continue
                # Сборка из имени, заданного при сборе, точнее: имя у провайдера может её не называть.
                item["variant"] = canonical_model(item["fp"].canonical_model)[1] or item["variant"]
                out.append(item)
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать снимки: {e}") from None
        return out

    def save_reference(self, canonical: str, kind: str, inputs_sha256: str, run_ids: list[str], providers: int,
                       parameters: dict[str, Any], evaluations: list[dict[str, Any]]) -> bool:
        """Добавляет новую версию эталона. Прежние остаются: по ним видно, как он уточнялся."""
        db = self._db()
        dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)  # noqa: E731
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                model_id = db.execute("SELECT id FROM models WHERE canonical_name=?", (canonical,)).fetchone()[0]
                last = db.execute("SELECT inputs_sha256 FROM model_references WHERE model_id=? ORDER BY id DESC LIMIT 1",
                                  (model_id,)).fetchone()
                if last and last[0] == inputs_sha256:
                    return False
                ref_id = db.execute(
                    "INSERT INTO model_references(model_id, created_at, kind, inputs_sha256, runs_count, providers_count, "
                    "parameters_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (model_id, utcnow(), kind, inputs_sha256, len(run_ids), providers, dump(parameters))).lastrowid
                db.executemany("INSERT INTO reference_runs(reference_id, run_id) VALUES (?, ?)",
                               [(ref_id, r) for r in run_ids])
                db.executemany("INSERT INTO model_evaluations(reference_id, provider, alias, verdict, result_json) "
                               "VALUES (?, ?, ?, ?, ?)",
                               [(ref_id, e["provider"], e["alias"], e["verdict"], dump(e)) for e in evaluations])
        except sqlite3.Error as e:
            raise StorageError(f"не удалось сохранить эталон {canonical}: {e}") from None
        return True

    def models(self) -> list[dict[str, Any]]:
        """Канонические модели с последней версией эталона."""
        try:
            db = self._db()
            out = []
            for m in db.execute("SELECT id, canonical_name FROM models ORDER BY canonical_name").fetchall():
                aliases = [dict(r) for r in db.execute(
                    "SELECT p.name AS provider, a.alias, a.variant, a.manual, "
                    "count(r.id) AS runs, coalesce(sum(r.trusted_source), 0) AS trusted FROM model_aliases a "
                    "JOIN providers p ON p.id=a.provider_id LEFT JOIN runs r ON r.provider_id=a.provider_id "
                    "AND r.alias=a.alias AND r.status='complete' AND r.model_id=:model "
                    "GROUP BY p.name, a.alias HAVING a.model_id=:model OR count(r.id) ORDER BY p.name, a.alias",
                    {"model": m["id"]})]
                refs = db.execute("SELECT * FROM model_references WHERE model_id=? ORDER BY id", (m["id"],)).fetchall()
                ref = None
                if refs:
                    ref = {k: refs[-1][k] for k in ("created_at", "kind", "runs_count", "providers_count")}
                    ref |= {"versions": len(refs), "parameters": json.loads(refs[-1]["parameters_json"])}
                out.append({"model": m["canonical_name"], "aliases": aliases, "reference": ref})
            return out
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать модели: {e}") from None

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
                """SELECT r.id, p.name AS provider, r.alias AS model, m.canonical_name AS canonical, r.label, r.status, r.created_at,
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
        self.canonical: str | None = None
        self.given_name = store.given_name(run_id) if store else ""

    def complete(self, fp: Fingerprint, file_path: str | Path) -> None:
        if self._store is None:
            return
        try:
            self._store.complete_run(self._run_id, fp, file_path)
            self.recorded = True
            self.canonical = self._store.canonical_of(self._run_id)
        except StorageError as e:
            self._warn(f"SQLite-журнал: отпечаток сохранён, но прогон не записан: {e}")
            return
        from backend_fingerprint import reference  # reference сам зависит от сравнения снимков
        try:
            reference.refresh(self._store, self.canonical)
            for text in reference.trust_warnings(self._store, self.canonical, [self._run_id]):
                self._warn(text)
        except Exception as e:  # прогон уже записан, ошибка расчёта не должна его отменить
            self._warn(f"эталон модели не пересчитан: {type(e).__name__}: {e}")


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
