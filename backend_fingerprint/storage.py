"""SQLite-база прогонов: справочники, наблюдения, замеры для сравнения и эталоны. Устройство описано в docs/db.md.

Полный снимок хранится в файле JSON, в базе — только то, что нужно для сравнения моделей.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backend_fingerprint import measurements
from backend_fingerprint.client import sanitize_url
from backend_fingerprint.fingerprint import Fingerprint, build_alias, canonical_model, short_id, utcnow
from backend_fingerprint.migrations import (BUSY_TIMEOUT_MS, StorageError, drop_unused_models, inspect_version, migrate, model_id_of,
                                            open_read_only, snapshot_file, store_measurements)

MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024  # защита от сжатой «бомбы» в чужой базе
log = logging.getLogger(__name__)
DB_FILENAME = "observations.sqlite3"


def database_path(library_dir: str | Path) -> Path:
    """Журнал библиотеки; путь к самому журналу возвращается как есть."""
    p = Path(library_dir)
    return p if p.is_file() else p / DB_FILENAME


def _unpack(blob: bytes, sha256: str) -> bytes:
    """Распакованные данные; несовпадение хеша — ошибка."""
    stream = zlib.decompressobj()
    try:
        data = stream.decompress(blob, MAX_SNAPSHOT_BYTES)
    except zlib.error as e:
        raise StorageError(f"данные повреждены: {e}") from None
    if not stream.eof:
        raise StorageError("данные оборваны или слишком велики")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise StorageError("данные не сходятся с хешем")
    return data


_MEASURED = ("SELECT r.id, r.label, r.alias, r.variant, r.endpoint, r.suite_sha256, r.context_sha256, r.errors_count, r.summary_json, "
             "r.trusted_source AS trusted, p.name AS provider, m.canonical_name AS canonical, d.data, d.sha256 "
             "FROM runs r JOIN measurements d ON d.run_id=r.id JOIN providers p ON p.id=r.provider_id "
             "JOIN models m ON m.id=r.model_id WHERE r.status='complete'")


def _decode(row: sqlite3.Row) -> Fingerprint:
    try:
        return measurements.decode(_unpack(row["data"], row["sha256"]), row)
    except (ValueError, KeyError, TypeError) as e:
        raise StorageError(" ".join(str(e).split())[:300]) from None


def read_fingerprints(path: str | Path) -> list[Fingerprint]:
    """Все замеры из файла базы. Файл не меняется: прежняя схема обновляется в копии."""
    with ObservationStore(path, copy=True) as store:
        runs = store.model_runs()
        if not runs and store.runs():
            raise StorageError(f"{path}: в базе нет замеров, только сводки; выполните library pack")
    return [r["fp"] for r in runs]


def damaged_measurements(db: sqlite3.Connection, version: int) -> list[str]:
    """Прогоны с чужими или нечитаемыми данными: чужие появлялись при общем --out до ADR-0017."""
    table = "measurements" if version >= 5 else "snapshots"
    out = []
    for run_id, blob, sha256 in db.execute(f"SELECT d.run_id, d.data, {'d.sha256' if version >= 5 else 'r.file_sha256'} "
                                           f"FROM {table} d JOIN runs r ON r.id=d.run_id"):
        try:
            found = json.loads(_unpack(blob, sha256)).get("id")
        except (StorageError, ValueError) as e:
            out.append(f"прогон {run_id}: данные не читаются ({e})")
            continue
        if found != run_id:
            out.append(f"прогон {run_id}: сохранён чужой снимок {found}")
    return out


def full_files(db: sqlite3.Connection, directory: Path) -> dict[str, int]:
    """Где полные снимки: на месте, не найдены, изменены после записи."""
    count = {"present": 0, "missing": 0, "changed": 0}
    for run_id, file_path, sha256 in db.execute("SELECT id, file_path, file_sha256 FROM runs WHERE status='complete'"):
        file = snapshot_file(file_path, run_id, directory)
        same = file is not None and hashlib.sha256(file.read_bytes()).hexdigest() == sha256
        count["present" if same else "missing" if file is None else "changed"] += 1
    return count


def _coverage(fp: Fingerprint) -> float | None:
    actual = {"tok": len(fp.tokenizer_deltas), "lp": len(fp.logprobs),
              "smp": len(fp.samples), "beh": len(fp.behavior), "tpl": len(fp.template), "num": len(fp.numbers)}
    planned = {k: v for k, v in fp.planned_probes.items() if v > 0}
    total = sum(planned.values())
    if not total:
        return None
    complete = sum(min(actual.get(k, 0), count) for k, count in planned.items())
    return round(complete / total, 4)


def _use_wal(db: sqlite3.Connection) -> None:
    """Включает WAL: читатели и писатель не мешают друг другу.

    Режим меняется один раз за жизнь базы, но в этот момент SQLite не ждёт соседний процесс, а сразу отвечает «locked»,
    поэтому ожидание здесь своё. Без WAL база тоже исправна, и прогон из-за него терять нельзя.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            if db.execute("PRAGMA journal_mode").fetchone()[0] not in ("wal", "memory"):
                db.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as e:
            if not _is_locked(e):
                raise
            if time.monotonic() > deadline:
                log.warning("режим WAL не включён: база занята другим процессом")
                return
            time.sleep(0.02)


def _is_locked(e: BaseException) -> bool:
    return "locked" in str(e) or "busy" in str(e)


class ObservationStore:
    """Небольшой синхронный store; вызовы короткие, сеть вне транзакций SQLite."""

    def __init__(self, path: str | Path, *, copy: bool = False, warn: Callable[[str], None] = log.warning):
        """copy — работать с копией в памяти: присланную базу менять нельзя, даже ради новой схемы."""
        self.path = Path(path)
        self.copy = copy
        self.warn = warn
        self.conn: sqlite3.Connection | None = None

    def __enter__(self) -> "ObservationStore":
        try:
            if self.copy:
                self.conn = sqlite3.connect(":memory:")
                source = open_read_only(self.path)
                try:
                    source.backup(self.conn)
                finally:
                    source.close()
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.conn = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_MS / 1000)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
            # До проверки версии в базу не пишется ничего: она может быть чужой или новее программы.
            if inspect_version(self.conn, self.path).pending:
                migrate(self.conn, None if self.copy else self.path, self.warn)
            _use_wal(self.conn)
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
                variant = canonical_model(canonical or "")[1] or canonical_model(model)[1]
                linked = db.execute("SELECT model_id, variant FROM model_aliases WHERE provider_id=? AND alias=?",
                                    (provider_id, model)).fetchone()
                if canonical:
                    model_id = model_id_of(db, canonical_model(canonical)[0])
                    db.execute("INSERT INTO model_aliases(provider_id, alias, model_id, variant, manual) VALUES (?, ?, ?, ?, 2) "
                               "ON CONFLICT(provider_id, alias) DO UPDATE SET variant=excluded.variant, "
                               "manual=CASE WHEN model_id=excluded.model_id THEN manual ELSE 2 END, model_id=excluded.model_id",
                               (provider_id, model, model_id, variant))
                elif linked is not None:
                    model_id, variant = linked
                else:
                    name = canonical_model(model)[0]
                    # Связь, заданную вручную для всех провайдеров, получает и новый провайдер.
                    model_id = next((row[1] for row in db.execute("SELECT alias, model_id FROM model_aliases WHERE manual=1")
                                     if canonical_model(row[0])[0] == name), None) or model_id_of(db, name)
                    db.execute("INSERT INTO model_aliases(provider_id, alias, model_id, variant) VALUES (?, ?, ?, ?)",
                               (provider_id, model, model_id, variant))
                db.execute(
                    """INSERT INTO runs(
                           id, provider_id, model_id, requested_model, label, endpoint, created_at,
                           status, suite_sha256, trusted_source, alias, variant
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?, ?)""",
                    (run_id, provider_id, model_id, requested_model, label, endpoint, created_at or utcnow(),
                     suite_sha256, int(trusted), model, variant),
                )
        except StorageError:
            raise
        except sqlite3.Error as e:
            raise StorageError(f"не удалось начать прогон {run_id}: {e}") from None

    def complete_run(self, run_id: str, fp: Fingerprint, file_path: str | Path, data: bytes | None = None) -> None:
        """Привязывает уже сохранённый JSON; digest позволяет позже обнаружить подмену/перемещение.

        Содержимое берётся из fp, а не из файла: его мог успеть заменить другой процесс, и под этим id оказался бы чужой
        снимок. data — исходные байты, когда снимок пришёл из файла.
        """
        path = Path(file_path).expanduser().resolve()
        try:
            data = fp.to_bytes() if data is None else data
            digest = hashlib.sha256(data).hexdigest()
            db = self._db()
            with db:
                cur = db.execute(
                    """UPDATE runs SET status='complete', finished_at=?, file_path=?, file_sha256=?,
                           suite_sha256=?, context_sha256=?, coverage=?, errors_count=?, error=NULL
                       WHERE id=? AND status='running'""",
                    (utcnow(), str(path), digest, fp.suite_sha256, fp.context_sha256, _coverage(fp),
                     len(fp.errors), run_id),
                )
                if cur.rowcount != 1:
                    raise StorageError(f"активный прогон {run_id} не найден")
                store_measurements(db, run_id, fp)
        except StorageError:
            raise
        except (OSError, sqlite3.Error, TypeError, ValueError) as e:
            raise StorageError(f"не удалось завершить прогон {run_id}: {e}") from None

    def pack(self) -> dict[str, int]:
        """Берёт замеры из файлов прогонов, у которых их в базе нет: так бывает у записей схемы 1."""
        count = {"added": 0, "present": 0, "missing": 0, "changed": 0}
        try:
            db = self._db()
            count["present"] = db.execute("SELECT count(*) FROM measurements").fetchone()[0]
            rows = db.execute("SELECT id, file_path, file_sha256 FROM runs WHERE status='complete' "
                              "AND id NOT IN (SELECT run_id FROM measurements)").fetchall()
            for row in rows:
                path = snapshot_file(row["file_path"], row["id"], self.path.parent)
                if path is None:
                    count["missing"] += 1
                    continue
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != row["file_sha256"]:
                    count["changed"] += 1
                    continue
                with db:
                    store_measurements(db, row["id"], Fingerprint.parse(data, str(path)))
                count["added"] += 1
        except (OSError, ValueError, sqlite3.Error) as e:
            raise StorageError(f"{self.path}: {e}") from None
        return count

    def fingerprint(self, run_id: str) -> Fingerprint | None:
        """Замеры одного прогона; None — в базе их нет."""
        try:
            row = self._db().execute(f"{_MEASURED} AND r.id=?", (run_id,)).fetchone()
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать замеры {run_id}: {e}") from None
        return _decode(row) if row else None

    # --- канонические модели, доверие и эталоны (ADR-0015) -----------------

    def canonical_of(self, run_id: str) -> str | None:
        row = self._db().execute("SELECT m.canonical_name FROM runs r JOIN models m ON m.id=r.model_id WHERE r.id=?",
                                 (run_id,)).fetchone()
        return row[0] if row else None

    def resolve_run(self, ref: str) -> str:
        """Полный id прогона по нему самому, по короткому хвосту или по слову last."""
        rows = self._db().execute("SELECT id, status FROM runs ORDER BY created_at, rowid").fetchall()
        ready = [r[0] for r in rows if r[1] == "complete"]
        if ref in ready:
            return ref
        if ref == "last" and ready:
            return ready[-1]
        tail = ref.casefold()
        found = [i for i in ready if short_id(i).casefold() == tail]
        if len(found) == 1:
            return found[0]
        if found:
            raise StorageError(f"под {ref} подходит несколько прогонов, укажите id целиком: {', '.join(found)}")
        raise StorageError(f"готового прогона {ref} в журнале нет; короткие id показывает команда history")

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
                model_id = model_id_of(db, canonical)
                for r in rows:
                    db.execute("UPDATE model_aliases SET model_id=?, manual=? WHERE provider_id=? AND alias=?",
                               (model_id, 2 if provider else 1, r["provider_id"], r["alias"]))
                    # Прогоны того же имени, отнесённые при сборе к другой модели, не переносятся.
                    db.execute("UPDATE runs SET model_id=? WHERE provider_id=? AND alias=? AND model_id=?",
                               (model_id, r["provider_id"], r["alias"], r["model_id"]))
                drop_unused_models(db)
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
        """Добавляет снимок из файла. Возвращает каноническое имя или None, если прогон уже записан.

        Каноническое имя берётся из canonical, из самого снимка или из прежней записи той же пары. Угадывать его нельзя.
        """
        source = Path(path)
        data = source.read_bytes()
        fp = Fingerprint.parse(data, str(path))
        db = self._db()
        if db.execute("SELECT 1 FROM runs WHERE id=?", (fp.id,)).fetchone():
            return None
        url = sanitize_url(fp.endpoint.base_url)
        known = db.execute("SELECT name FROM providers WHERE base_url=? ORDER BY id", (url,)).fetchone()
        provider = provider or (known[0] if known else url)
        canonical = canonical or fp.canonical_model or None
        if canonical is None and not db.execute("SELECT 1 FROM model_aliases a JOIN providers p ON p.id=a.provider_id "
                                                "WHERE p.name=? AND a.alias=?", (provider, fp.endpoint.model)).fetchone():
            raise StorageError(f"модель {fp.endpoint.model}: задайте --canonical, например {canonical_model(fp.endpoint.model)[0]}")
        # Полный снимок живёт только в файле, поэтому он должен лежать в библиотеке, а не там, откуда его принесли.
        if source.resolve().parent != self.path.resolve().parent and re.fullmatch(r"[\w][\w.\-]*", fp.id):
            source = self.path.resolve().parent / f"{fp.id}.json"
            if not source.exists():
                source.write_bytes(data)
        self.start_run(fp.id, provider=provider, base_url=url, model=fp.endpoint.model,
                       requested_model=fp.endpoint.model, label=fp.label, trusted=fp.trusted,
                       suite_sha256=fp.suite_sha256, created_at=fp.created_at, canonical=canonical)
        self.complete_run(fp.id, fp, source, data)
        return self.canonical_of(fp.id)

    def model_runs(self, canonical: str | None = None) -> list[dict[str, Any]]:
        """Готовые прогоны с замерами: одной модели или всех."""
        out = []
        try:
            for row in self._db().execute(f"{_MEASURED} AND (? IS NULL OR m.canonical_name=?) ORDER BY r.created_at, r.rowid",
                                          (canonical, canonical)):
                try:
                    fp = _decode(row)
                except StorageError as e:
                    log.warning("пропускаю %s: %s", row["id"], e)
                    continue
                out.append({k: row[k] for k in ("id", "provider", "alias", "variant", "canonical", "trusted")} | {"fp": fp})
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать замеры: {e}") from None
        return out

    def reference_inputs(self, canonical: str) -> list[tuple[str, str, str, str, bool]]:
        """Состав прогонов модели: от него зависит эталон."""
        return [(r[0], r[1], r[2], r[3], bool(r[4])) for r in self._db().execute(
            "SELECT r.id, p.name, r.alias, r.variant, r.trusted_source FROM runs r JOIN measurements d ON d.run_id=r.id "
            "JOIN providers p ON p.id=r.provider_id JOIN models m ON m.id=r.model_id "
            "WHERE r.status='complete' AND m.canonical_name=? ORDER BY r.id", (canonical,))]

    def save_reference(self, canonical: str, inputs: list[tuple[str, str, str, str, bool]], kind: str, inputs_sha256: str, run_ids: list[str], providers: int,
                       parameters: dict[str, Any], evaluations: list[dict[str, Any]]) -> bool:
        """Добавляет новую версию эталона. Прежние остаются: по ним видно, как он уточнялся.

        inputs — состав, по которому он рассчитан. Если соседний процесс уже изменил состав, ничего не пишется и
        поднимается StaleReference: иначе устаревший эталон лёг бы поверх нового.
        """
        db = self._db()
        dump = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)  # noqa: E731
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                if self.reference_inputs(canonical) != inputs:
                    raise StaleReference(canonical)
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
                """SELECT r.id, p.name AS provider, r.alias AS model, r.variant, m.canonical_name AS canonical, r.label, r.status, r.created_at,
                          r.finished_at, r.file_path, r.file_sha256, r.context_sha256, r.trusted_source AS trusted,
                          r.coverage, r.errors_count, r.summary_json, r.error
                   FROM runs r JOIN providers p ON p.id=r.provider_id JOIN models m ON m.id=r.model_id
                   ORDER BY r.created_at, r.rowid""").fetchall()
        except sqlite3.Error as e:
            raise StorageError(f"не удалось прочитать журнал: {e}") from None
        out = []
        for row in map(dict, rows):
            row["model"] = build_alias(row["model"], row["variant"])
            # Фильтр в Python: LIKE в SQLite не различает регистр только для латиницы.
            if model and not any(model.casefold() in row[k].casefold() for k in ("model", "label")):
                continue
            if provider and provider.casefold() not in row["provider"].casefold():
                continue
            row["summary"] = json.loads(row.pop("summary_json") or "{}")
            row["trusted"] = bool(row["trusted"])
            out.append(row)
        return out


class StaleReference(Exception):
    """За время расчёта эталона состав прогонов изменился."""


class RunRecord:
    """Запись одного прогона. Без store ничего не делает: журнал недоступен, сбор продолжается.

    retry — открыть журнал и начать запись ещё раз, если перед сбором он был занят.
    """

    def __init__(self, store: ObservationStore | None, run_id: str, warn: Callable[[str], None],
                 retry: Callable[[], ObservationStore] | None = None):
        self._store, self._run_id, self._warn, self._retry = store, run_id, warn, retry
        self.recorded = False
        self.canonical: str | None = None

    def complete(self, fp: Fingerprint, file_path: str | Path) -> None:
        if self._store is None and self._retry is not None:
            try:
                self._store = self._retry()
            except StorageError as e:
                self._warn(f"SQLite-журнал недоступен, прогон не будет записан: {e}. Добавить его позже: library import {file_path}")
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
    started = utcnow()
    store = ObservationStore(path, warn=warn)

    def begin() -> ObservationStore:
        store.__enter__()
        try:
            store.start_run(run_id, created_at=started, **start)
        except BaseException:
            store.__exit__()
            raise
        return store

    try:
        begin()
    except StorageError as e:
        store.__exit__()
        busy = _is_locked(e)
        warn(f"SQLite-журнал занят, запишу прогон после сбора: {e}" if busy
             else f"SQLite-журнал недоступен, прогон не будет записан: {e}")
        try:
            yield RunRecord(None, run_id, warn, begin if busy else None)
        finally:
            store.__exit__()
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
