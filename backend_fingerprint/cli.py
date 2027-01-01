"""CLI: collect / compare / identify / scan / library / suites / backends."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import secrets
import sqlite3
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend_fingerprint import __version__, conditions, consensus, history, migrations, reference, stats, summary, template
from backend_fingerprint.backends import (
    api_base, default_library_dir, diagnose, load_backends, route_backend,
)
from backend_fingerprint.client import APIError, ChatClient, sanitize_url
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import Thresholds, compare, identify, render_report
from backend_fingerprint.family import describe_family, family_name, rank_families
from backend_fingerprint.fingerprint import Fingerprint, Library, canonical_model, check_canonical, default_label, file_stamp, new_fingerprint_id, short_id
from backend_fingerprint.probes import builtin_suites, load_suite
from backend_fingerprint.progress import Display
from backend_fingerprint.storage import ObservationStore, StorageError, database_path, damaged_measurements, full_files, read_fingerprints, record_run
from backend_fingerprint.thinking import ThinkingError, user_controls_thinking

EXIT = {"pass": 0, "warn": 3, "fail": 2, "inconclusive": 4}


def _library_dir(a: argparse.Namespace) -> str:
    """Каталог библиотеки: --library → $BACKEND_FINGERPRINT_LIBRARY → <корень настроек>/fingerprints."""
    explicit = getattr(a, "library", None)
    if explicit:
        return explicit
    env = os.environ.get("BACKEND_FINGERPRINT_LIBRARY")
    if env:
        return env
    return str(default_library_dir(getattr(a, "root", None)))


class CLIError(Exception):
    """Ошибка пользовательского ввода: печатается без трейсбека, код выхода 1."""


def _thresholds(path: str | None) -> Thresholds:
    if not path:
        return Thresholds()
    import yaml
    return Thresholds.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def _load_fp(ref: str, library_dir: str) -> Fingerprint:
    """Отпечаток по пути к файлу, id или label из библиотеки."""
    p = Path(ref)
    if p.is_file():
        return Fingerprint.load(p)
    fp = Library.load_dir(library_dir).find(ref)
    if fp is None:
        raise CLIError(f"отпечаток {ref!r} не найден ни как файл, ни как id/label в {library_dir}")
    return fp


# --- команды ----------------------------------------------------------------

def _resolve_endpoint(a: argparse.Namespace) -> tuple[str, str, str | None, list[str], str]:
    """Адрес endpoint'а: явный --base-url или маршрут по конфигу бэкендов.

    Возвращает (base_url с /v1, модель без префикса бэкенда, api_key, предупреждения, провайдер).
    """
    if a.base_url:
        if getattr(a, "backend", None):
            raise CLIError("--backend задаётся только для конфига бэкендов (не вместе с --base-url)")
        api_key = os.environ.get(a.api_key_env) if a.api_key_env else None
        if a.api_key_env and not api_key:
            raise CLIError(f"переменная окружения {a.api_key_env} не задана")
        base_url = a.base_url.rstrip("/")
        return base_url, a.model, api_key, [], sanitize_url(base_url)
    if a.api_key_env:
        raise CLIError("--api-key-env используется только вместе с --base-url; для конфига бэкендов ключ берётся из adapter.yaml/adapter.env")
    cfg, warnings, root = load_backends(a.root)
    try:
        route = route_backend(cfg, getattr(a, "backend", None), a.model)
    except ValueError as e:
        hint = f"корень настроек: {root}" if root is not None else "корень настроек не найден (--root, cwd или ~/.ba)"
        raise CLIError(f"{e}; {hint}") from None
    return route.base_url, route.model, route.api_key, warnings, route.backend.name


def _extra_body(a: argparse.Namespace) -> dict | None:
    try:
        extra = json.loads(a.extra_body) if a.extra_body else None
    except ValueError as e:
        raise CLIError(f"--extra-body: невалидный JSON: {e}") from None
    if extra is not None and not isinstance(extra, dict):
        raise CLIError("--extra-body должен быть JSON-объектом")
    return extra


def _endpoint_args(a: argparse.Namespace):
    try:
        suite = load_suite(a.suite).subset(a.probe_fraction, random.Random(secrets.randbits(64)))
    except (ValueError, FileNotFoundError) as e:
        raise CLIError(str(e)) from None
    extra = _extra_body(a)
    if getattr(a, "no_agent", False):
        suite.agent = None
    if getattr(a, "no_numbers", False):
        suite.numbers = None
    if only := getattr(a, "only", None):
        sections = [n for n in type(suite).model_fields if isinstance(getattr(suite, n), BaseModel)]
        chosen = {x.strip() for x in only.split(",") if x.strip()}
        if unknown := sorted(chosen - set(sections)):
            raise CLIError(f"--only: нет секций {', '.join(unknown)}; есть {', '.join(sections)}")
        for name in set(sections) - chosen:
            setattr(suite, name, None)
    base_url, model, api_key, warnings, provider = _resolve_endpoint(a)
    for w in warnings:
        print(f"предупреждение: {w}", file=sys.stderr)
    return suite, base_url, model, api_key, extra, provider


def _canonical_arg(raw: str) -> str:
    try:
        return check_canonical(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


async def _collect(a: argparse.Namespace) -> int:
    if a.thinking != "both":
        await _collect_one(a, a.thinking)
        return 0
    if a.out and not (Path(a.out).is_dir() or a.out.endswith(("/", os.sep))):
        raise CLIError("--thinking both снимает два прогона: в --out нужен каталог, а не файл")
    if user_controls_thinking(_extra_body(a) or {}):
        raise CLIError("--thinking both несовместим с режимом рассуждений в --extra-body")
    print("прогон 1 из 2: без рассуждений, если их можно отключить")
    first = await _collect_one(a, "auto")
    if conditions.state(first) == conditions.THINKS:
        print("\nпрогон 2 не нужен: рассуждения здесь не отключаются, модель уже снята с ними")
    elif first.collection.get("thinking_via") == "не требуется":
        print("\nпрогон 2 не нужен: модель и без параметров отвечает сразу")
    else:
        print("\nпрогон 2 из 2: с рассуждениями")
        await _collect_one(a, "minimal")
    return 0


async def _collect_one(a: argparse.Namespace, thinking: str) -> Fingerprint:
    suite, base_url, model, api_key, extra, provider = _endpoint_args(a)
    a.label = a.label or default_label(provider, model)
    db_path = database_path(_library_dir(a))
    run_id = new_fingerprint_id(a.label)
    out = Path(a.out) if a.out else Path(_library_dir(a)) / f"{run_id}.json"
    if out.is_dir() or (a.out and a.out.endswith(("/", os.sep))):
        out = out / f"{run_id}.json"
    before = file_stamp(out)
    with record_run(db_path, run_id, warn=lambda text: print(f"предупреждение: {text}", file=sys.stderr),
                    provider=provider, base_url=base_url, model=model, requested_model=a.model, label=a.label,
                    trusted=a.trusted, suite_sha256=suite.sha256(), canonical=a.canonical) as record:
        async with ChatClient(base_url, model, api_key, timeout_s=a.timeout, extra_body=extra,
                              rpm=a.rpm, rate_limit_wait_s=a.rate_limit_wait) as client:
            async with Display(enabled=not a.quiet) as display:
                with display.track() as track:
                    fp = await collect(client, suite, label=a.label, trusted=a.trusted,
                                       concurrency=a.concurrency, thinking=thinking,
                                       recheck=not a.no_recheck, run_id=run_id, track=track)
        fp.canonical_model = a.canonical
        wanted, out = out, fp.save(out, before=before)
        if out != wanted:
            _warn(f"{wanted} за время сбора записал другой процесс, снимок сохранён рядом: {out}")
        record.complete(fp, out)
    print(f"отпечаток: {out}")
    if record.recorded:
        print(f"журнал SQLite: {db_path}")
        print(f"прогон: {short_id(fp.id)}")
        print(f"каноническая модель: {record.canonical}")
    print(f"  logprobs={fp.capabilities.get('logprobs')} tok={len(fp.tokenizer_deltas)} "
          f"lp={len(fp.logprobs)} smp={sum(map(len, fp.samples.values()))} beh={len(fp.behavior)} "
          f"latency_runs={len(fp.latency.ttft_ms)} errors={len(fp.errors)}")
    print(f"  семейство токенизатора: {describe_family(fp) or 'не определено'}")
    print(f"  шаблон чата: {template.describe(fp) or 'не определён'}")
    for line in summary.render(fp.summary):
        print(f"  {line}")
    for n in fp.notices:
        print(f"  · {n}", file=sys.stderr)
    for e in fp.errors[:5]:
        print(f"  ! {e}", file=sys.stderr)
    if record.recorded and not a.no_report:
        for r in reference.run_reports(db_path, [fp.id], warn=_warn).values():
            print("\nсходство с накопленными данными:\n" + reference.render_run(r))
    return fp


def _compare_cmd(cand_ref: str, ref_ref: str, a: argparse.Namespace) -> int:
    cand, ref = _load_fp(cand_ref, a.library), _load_fp(ref_ref, a.library)
    rep = compare(cand, ref, _thresholds(a.thresholds))
    print(rep.model_dump_json(indent=2) if a.json else render_report(rep))
    return EXIT[rep.verdict]


def _match(a: argparse.Namespace) -> int:
    fp = _load_fp(a.candidate, a.library)
    lib = Library.load_dir(a.library)
    ranking = identify(fp, lib)
    if a.trusted_only:
        ranking = [r for r in ranking if r["trusted"]]
    if a.json:
        print(json.dumps(ranking[: a.top], ensure_ascii=False, indent=2))
        return 0
    print(f"Кандидат: {fp.label} ({fp.id})")
    if not ranking:
        print("библиотека пуста или нет общих проб")
    for i, r in enumerate(ranking[: a.top], 1):
        comp = " ".join(f"{k}={v}" for k, v in r["components"].items())
        print(f"{i:>2}. d={r['distance']:.4f}  {r['label']}  [{comp}] — {r['similarity']['band']}{'' if r['trusted'] else '  (untrusted)'}")
    return 0


def _scan(a: argparse.Namespace) -> int:
    from backend_fingerprint.catalog import load_scan_config, render_scan, scan, scan_summary
    try:
        cfg = load_scan_config(a.models)
    except (OSError, ValueError) as e:
        raise CLIError(f"{a.models}: {e}") from None
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    try:
        async def run():
            async with Display(enabled=not a.quiet) as display:
                items, _library = await scan(
                    cfg, a.library, only=only, parallel=a.parallel, skip_existing=a.skip_existing,
                    top=a.top, run_compare=not a.no_compare, thresholds=_thresholds(a.thresholds),
                    progress=display.say, track=display.track,
                )
            return items
        items = asyncio.run(run())
    except ValueError as e:
        raise CLIError(str(e)) from None
    summary = scan_summary(items)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2) if a.json else render_scan(items))
    if any(i.error for i in items):
        return 1
    if a.strict and any(i.report and i.report.verdict == "fail" for i in items):
        return 2
    return 0


def _library_pack(a: argparse.Namespace) -> int:
    path = database_path(a.library)
    if not path.is_file():
        raise CLIError(f"журнала нет: {path}")
    with ObservationStore(path, warn=_warn) as store:
        n = store.pack()
    print(f"{path}: добавлено снимков {n['added']}, уже было {n['present']}")
    if n["missing"] or n["changed"]:
        print(f"не добавлены: файл не найден — {n['missing']}, изменён после записи — {n['changed']}", file=sys.stderr)
        return 1
    return 0


def _library_unpack(a: argparse.Namespace) -> int:
    path, out = database_path(a.library), Path(a.directory)
    if not path.is_file():
        raise CLIError(f"журнала нет: {path}")
    out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    for fp in read_fingerprints(path):
        # id берётся из чужой базы: имя файла не должно вывести за пределы каталога.
        if fp.id.startswith(".") or re.search(r"[/\\:\x00-\x1f]", fp.id):
            raise CLIError(f"недопустимый id снимка: {fp.id!r}")
        target = out / f"{fp.id}.json"
        if target.exists():
            skipped += 1
            continue
        fp.save(target)
        written += 1
    print("в файлах только данные для сравнения: полные снимки в базе не хранятся")
    print(f"{out}: записано {written}, уже были на месте {skipped}")
    return 0


def _library_list(a: argparse.Namespace) -> int:
    lib = Library.load_dir(a.library)
    fps = sorted(lib.items.values(), key=lambda f: (f.label, f.created_at))
    if a.json:
        print(json.dumps([{"id": f.id, "label": f.label, "trusted": f.trusted, "created_at": f.created_at,
                           "endpoint": f.endpoint.base_url, "model": f.endpoint.model,
                           "logprobs": f.capabilities.get("logprobs", False), "errors": len(f.errors),
                           "schema_version": f.schema_version} for f in fps], ensure_ascii=False, indent=2))
        return 0
    if not fps:
        print(f"библиотека {a.library} пуста")
        return 0
    w = max(len(f.label) for f in fps)
    print(f"{'LABEL':<{w}}  T  LP  ERR  CREATED               MODEL @ ENDPOINT")
    for f in fps:
        print(f"{f.label:<{w}}  {'✓' if f.trusted else ' '}  {'✓ ' if f.capabilities.get('logprobs') else '  '}"
              f"  {len(f.errors):>3}  {f.created_at}  {f.endpoint.model} @ {f.endpoint.base_url}")
    print(f"\nвсего: {len(fps)}, меток: {len({f.label for f in fps})}")
    return 0


def _library_matrix(a: argparse.Namespace) -> int:
    from backend_fingerprint.catalog import distance_matrix, matrix_csv, render_matrix
    lib = Library.load_dir(a.library)
    fps = sorted(lib.items.values(), key=lambda f: (f.label, f.created_at)) if a.all_snapshots else lib.latest_per_label()
    if a.labels:
        want = [x.strip() for x in a.labels.split(",") if x.strip()]
        fps = [f for f in fps if f.label in want]
    if len(fps) < 2:
        raise CLIError("для матрицы нужно хотя бы два отпечатка")
    m = distance_matrix(fps)
    if a.csv:
        print(matrix_csv(fps, m), end="")
    elif a.json:
        print(json.dumps({"labels": [f.label for f in fps], "ids": [f.id for f in fps], "matrix": m},
                         ensure_ascii=False, indent=2))
    else:
        print(render_matrix(fps, m))
    return 0


async def _stability(a: argparse.Namespace) -> int:
    from backend_fingerprint.stability import summarize

    if not 2 <= a.runs <= 50 or not 0 <= a.threshold <= 1:
        raise CLIError("--runs: от 2 до 50; --threshold: от 0 до 1")
    suite, base_url, model, api_key, extra, _provider = _endpoint_args(a)
    suite.latency = suite.agent = suite.numbers = None
    if not any((suite.tokenizer, suite.logprobs, suite.sampling)):
        raise CLIError("stability требует пробы tokenizer, logprobs или sampling")
    async with ChatClient(base_url, model, api_key, timeout_s=a.timeout, extra_body=extra,
                          rpm=a.rpm, rate_limit_wait_s=a.rate_limit_wait) as client:
        fps = []
        async with Display(enabled=not a.quiet) as display:
            for i in range(a.runs):
                with display.track(f"[{i + 1}/{a.runs}]") as track:
                    fps.append(await collect(client, suite, label=f"stability-{i + 1}", concurrency=a.concurrency,
                                             thinking=a.thinking, recheck=False, track=track))
    result = summarize(fps, a.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return {"stable": 0, "unstable": 3, "inconclusive": 4}[result["verdict"]]


def _calibrate(a: argparse.Namespace) -> int:
    from backend_fingerprint.stability import summarize

    if not 0 <= a.margin <= 1:
        raise CLIError("--margin: от 0 до 1")
    fps = sorted((fp for fp in Library.load_dir(a.library).items.values() if fp.label == a.label and fp.trusted),
                 key=lambda fp: (fp.created_at, fp.id))
    if len(fps) < 3:
        raise CLIError("нужны хотя бы три доверенных снимка одной метки")
    result = summarize(fps, 1.0, margin=a.margin)
    result.pop("verdict")
    result.pop("threshold")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["suggested_threshold"] is not None else 4


def _fingerprint_show(a: argparse.Namespace) -> int:
    fp = _load_fp(a.ref, a.library)
    overview = summary.of(fp)  # пересчитывается: сводка в файле могла быть сделана старой версией
    result = {"summary": overview} | fp.model_dump(include={"id", "label", "schema_version", "trusted", "created_at", "endpoint",
                                    "capabilities", "planned_probes", "collection", "errors", "notices"})
    result["probe_counts"] = {"tok": len(fp.tokenizer_deltas), "lp": len(fp.logprobs),
                              "smp": len(fp.samples), "num": len(fp.numbers), "beh": len(fp.behavior), "lat": len(fp.latency.ttft_ms),
                              **{kind: len(values) for kind, values in fp.diagnostics.items()}}
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("\n".join(summary.render(overview)), end="\n\n")
        for key, value in result.items():
            if key != "summary":
                print(f"{key}: {value}")
    return 0


def _family(a: argparse.Namespace) -> int:
    fp = _load_fp(a.ref, a.library)
    rows = rank_families(fp)
    step = stats.logit_step([x for reps in fp.logprobs.values() for x in reps])
    result = {"id": fp.id, "label": fp.label, "family": family_name(fp),
              "best_family": rows[0]["family"] if rows else None, "match": describe_family(fp), "logit_step": step,
              "precision_hint": stats.precision_hint(step), "ranking": rows[:a.top]}
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"{fp.label} ({fp.id})")
    print(f"семейство токенизатора: {result['match'] or 'не определено'}")
    for r in result["ranking"]:
        print(f"  {r['matched']:>2}/{r['total']}  {r['accuracy']:>4.0%}  {r['family']}")
    if not rows:
        print("  пробы сняты не набором default — сравнить с таблицей нельзя")
    print(f"шаг logits: 1/{1 / step:.0f}, похоже на {result['precision_hint']}" if step else "шаг logits: не определён")
    return 0


def _template(a: argparse.Namespace) -> int:
    fp = _load_fp(a.ref, a.library)
    rows = template.rank_templates(fp)
    result = {"id": fp.id, "label": fp.label, "template": template.describe(fp),
              "name_mismatch": template.name_mismatch(fp), "features": template.features(fp), "ranking": rows[:a.top]}
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(f"{fp.label} ({fp.id})")
    print(f"шаблон чата: {result['template'] or 'в таблице не найден'}")
    if result["name_mismatch"]:
        print(f"⚠️  {result['name_mismatch']}")
    print("признаки: " + (", ".join(f"{k}={v}" for k, v in result["features"].items()) or "пробы не из набора default"))
    for r in result["ranking"]:
        mode = f" ({template.MODES[r['mode']]})" if r["mode"] else ""
        print(f"  {r['matched']:>2}/{r['total']}  {r['accuracy']:>4.0%}  {r['template']}{mode}")
    return 0


def _history(a: argparse.Namespace) -> int:
    with _open_store(a) as store:
        pairs = history.build(store.runs(model=a.model, provider=a.provider), drift=a.drift, limit=a.limit,
                              stored=store.fingerprint)
    if a.json:
        print(json.dumps(pairs, ensure_ascii=False, indent=2))
    elif not pairs:
        print("подходящих прогонов в журнале нет")
    elif a.model or a.provider or a.drift:
        print("\n\n".join(history.render_pair(p) for p in pairs))
    else:
        print(history.render_overview(pairs))
    return 0


def _open_store(a: argparse.Namespace, *, write: bool = False) -> ObservationStore:
    """Журнал библиотеки. Если --library указывает на файл базы, при чтении он не меняется."""
    path = database_path(a.library)
    if not path.is_file():
        raise CLIError(f"журнала нет: {path}; он появится после первого collect или scan")
    if write:
        return ObservationStore(path, warn=_warn)
    version = migrations.stored_version(path)
    if outdated := version < migrations.SCHEMA_VERSION:
        _warn(f"схема базы {version}, нужна {migrations.SCHEMA_VERSION}: читаю обновлённую копию в памяти, файл не изменён. "
              "Обновить базу: db migrate")
    return ObservationStore(path, copy=outdated or Path(a.library).is_file())


def _warn(text: str) -> None:
    print(f"предупреждение: {text}", file=sys.stderr)


def _db(a: argparse.Namespace) -> int:
    path = database_path(a.library)
    if a.dcmd == "restore":
        r = migrations.restore(path, Path(a.copy))
        print(f"{path}: возвращена копия со схемой {r['version']}, прогонов {r['runs']}")
        if r["saved"]:
            print(f"прежняя база сохранена: {r['saved']}")
        if r["lost"]:
            _warn(f"в копии нет прогонов, которые были в базе ({len(r['lost'])}): {', '.join(r['lost'][:5])}"
                  + (" …" if len(r["lost"]) > 5 else ""))
        if r["version"] < migrations.SCHEMA_VERSION:
            print("эта версия программы снова обновит базу при первой записи")
        return 0
    if not path.is_file():
        raise CLIError(f"журнала нет: {path}; он появится после первого collect или scan")
    if a.dcmd == "status":
        return _db_status(path, a.json)
    version = migrations.stored_version(path)
    if version == migrations.SCHEMA_VERSION:
        print(f"{path}: схема {version}, обновление не требуется")
        return 0
    with ObservationStore(path, copy=a.dry_run, warn=_warn) as store:
        runs = len(store.runs())
        print(f"{path}: " + (f"проверка на копии прошла, схема {version} → {migrations.SCHEMA_VERSION}, прогонов {runs}; "
                            "файл не изменён" if a.dry_run else
                            f"схема {version} → {migrations.SCHEMA_VERSION}, прогонов {runs}"))
        if not a.dry_run and any(m["reference"] is None and any(x["runs"] for x in m["aliases"]) for m in store.models()):
            print("эталоны части моделей ещё не рассчитаны: models rebuild")
    return 0


def _db_status(path: Path, as_json: bool) -> int:
    info: dict[str, Any] = {"path": str(path), "required": migrations.SCHEMA_VERSION, "version": None, "pending": [],
                            "history": [], "problems": [],
                            "backups": [{"file": p.name, "bytes": p.stat().st_size} for p in migrations.backups(path)]}
    try:
        db = migrations.open_read_only(path)
        try:
            state = migrations.inspect_version(db, path)
            info |= {"version": state.version, "history": state.history,
                     "pending": [{"version": m.version, "name": m.name} for m in state.pending],
                     "problems": [] if state.empty else migrations.problems(db, state.version)}
            if state.version >= 2 and not info["problems"]:
                info["problems"] = damaged_measurements(db, state.version)
            if not state.empty:
                info["files"] = full_files(db, path.parent)
        finally:
            db.close()
    except (StorageError, sqlite3.Error) as e:
        info["problems"] = [str(e)]
    if as_json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 1 if info["problems"] else 0
    print(f"база: {path}")
    if info["version"] is not None:
        print(f"схема: {info['version']}, программе нужна {info['required']}"
              + ("" if info["pending"] else " — обновление не требуется"))
    for h in info["history"]:
        when = f"{h['applied_at']}, программа {h['app_version']}" if h["applied_at"] else "до появления истории"
        print(f"  {h['version']}. {h['name']}: {when}" + (f", копия {h['backup']}" if h["backup"] else ""))
    for m in info["pending"]:
        print(f"  {m['version']}. {m['name']}: ожидает")
    if info["pending"]:
        print("обновится при первой записи или командой db migrate; проверить заранее: db migrate --dry-run")
    for text in info["problems"]:
        print(f"❗ {text}")
    if info["version"] is not None and not info["problems"]:
        print("целостность: в порядке")
    if f := info.get("files"):
        print(f"файлы полных снимков: на месте {f['present']}, не найдено {f['missing']}, изменено {f['changed']}")
    for b in info["backups"]:
        print(f"копия: {b['file']}, {b['bytes'] / 1024:.0f} КБ")
    return 1 if info["problems"] else 0


def _report(a: argparse.Namespace) -> int:
    if bool(a.model) == bool(a.run):
        raise CLIError("укажите модель или --run ID")
    if a.run:
        with _open_store(a) as store:
            run_id, runs = store.resolve_run(a.run), reference.load(store)
        if not any(r.fp.id == run_id for r in runs):
            raise CLIError(f"у прогона {run_id} в базе нет замеров")
        result = reference.run_report(runs, run_id, _thresholds(a.thresholds))
        print(json.dumps(result, ensure_ascii=False, indent=2) if a.json else reference.render_run(result, a.top))
        return 0
    with _open_store(a) as store:
        name = store.resolve_model(a.model)
        if name is None:
            raise CLIError(f"модели {a.model!r} в журнале нет; список — команда models list")
        runs = reference.load(store)
    if not any(r.canonical == name for r in runs):
        raise CLIError(f"готовых снимков модели {name} в журнале нет")
    result = reference.report(runs, name, _thresholds(a.thresholds))
    print(json.dumps(result, ensure_ascii=False, indent=2) if a.json else reference.render(result, a.top))
    return 0


def _models(a: argparse.Namespace) -> int:
    with _open_store(a, write=a.mcmd != "list") as store:
        if a.mcmd == "list":
            rows = store.models()
            print(json.dumps(rows, ensure_ascii=False, indent=2) if a.json else reference.render_models(rows))
            return 0
        if a.mcmd == "link":
            changed = store.link_model(a.alias, canonical_model(a.canonical)[0], a.provider)
        else:
            changed = {m["model"] for m in store.models()}
        return _refreshed(store, changed)


def _refreshed(store: ObservationStore, models: set[str], run_ids: list[str] | None = None) -> int:
    done = sorted(m for m in models if reference.refresh(store, m))
    print(f"эталоны пересчитаны: {', '.join(done)}" if done else "эталоны не изменились")
    for model in sorted(models):
        for text in reference.trust_warnings(store, model, run_ids):
            print(f"предупреждение: {text}", file=sys.stderr)
    return 0


def _library_trust(a: argparse.Namespace) -> int:
    with _open_store(a, write=True) as store:
        runs = [store.resolve_run(r) for r in a.runs]
        return _refreshed(store, store.set_trust(runs, not a.off, a.note), runs)


def _library_import(a: argparse.Namespace) -> int:
    files = [f for p in map(Path, a.files) for f in (sorted(p.glob("*.json")) if p.is_dir() else [p])]
    models, failed, known = [], 0, 0
    with ObservationStore(database_path(a.library), warn=_warn) as store:
        for f in files:
            try:
                name = store.import_file(f, a.provider, a.canonical)
            except (OSError, ValueError, StorageError) as e:
                print(f"не добавлен {f}: {' '.join(str(e).split())[:200]}", file=sys.stderr)
                failed += 1
                continue
            models += [name] if name else []
            known += name is None
        print(f"добавлено снимков {len(models)}, уже были в журнале {known}")
        _refreshed(store, set(models))
    return 1 if failed else 0


def _consensus(a: argparse.Namespace) -> int:
    if bool(a.refs) == bool(a.model):
        raise CLIError("укажите либо снимки, либо --model")
    if a.refs:
        fps = list({fp.id: fp for fp in (_load_fp(ref, a.library) for ref in a.refs)}.values())
    else:
        want = [m.casefold() for m in a.model]
        fps = [fp for fp in Library.load_dir(a.library).items.values()
               if any(m in fp.endpoint.model.casefold() or m in fp.label.casefold() for m in want)]
        if not a.all:
            fps = consensus.latest(fps)
    if len(fps) < 2:
        raise CLIError(f"подходящих снимков: {len(fps)}; для согласия нужно не меньше {consensus.MIN_GROUP}")
    result = consensus.analyze(fps, _thresholds(a.thresholds))
    print(json.dumps(result, ensure_ascii=False, indent=2) if a.json else consensus.render(result))
    return 0 if result["status"] == "found" else EXIT["inconclusive"]


def _suites(_: argparse.Namespace) -> int:
    for name in builtin_suites():
        print(name)
    return 0


def _key_label(b) -> str:
    """Описание поля key без раскрытия секрета: имя переменной либо «литерал»."""
    if not b.key_ref:
        return "—"
    if b.key_ref != b.key:  # раскрыто из переменной окружения
        return f"{b.key_ref} (из env)"
    if os.environ.get(b.key_ref) is not None:
        return f"{b.key_ref} (из env)"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", b.key_ref):
        return f"{b.key_ref} (переменная не задана — будет токеном)"
    return "*** (литерал)"


def _backends_list(a: argparse.Namespace) -> int:
    cfg, warnings, root = load_backends(a.root)
    for w in warnings:
        print(f"предупреждение: {w}", file=sys.stderr)
    if a.json:
        print(json.dumps({
            "root": str(root) if root else None,
            "config": str(cfg.path) if cfg.path else None,
            "warnings": warnings,
            "backends": [{"name": b.name, "base": b.base, "base_url": api_base(b.base),
                          "key_ref": b.key_ref, "has_key": bool(b.key)} for b in cfg.backends],
        }, ensure_ascii=False, indent=2))
        return 0
    print(f"корень настроек: {root if root else '—'}")
    print(f"конфиг: {cfg.path if cfg.path else '—'}")
    if not cfg.backends:
        print("бэкенды: —")
        return 0
    w = max(len(b.name) for b in cfg.backends)
    wb = max(len(b.base) for b in cfg.backends)
    print(f"{'NAME':<{w}}  {'BASE':<{wb}}  KEY")
    for b in cfg.backends:
        print(f"{b.name:<{w}}  {b.base:<{wb}}  {_key_label(b)}")
    return 0


def _backends_check(a: argparse.Namespace) -> int:
    res = diagnose(a.root)
    if a.json:
        print(json.dumps({
            "root": str(res.root),
            "config": str(res.backends.path) if res.backends.path else None,
            "errors": res.errors, "warnings": res.warnings,
            "backends": [{"name": b.name, "base": b.base, "key_ref": b.key_ref,
                          "has_key": bool(b.key)} for b in res.backends.backends],
        }, ensure_ascii=False, indent=2))
    else:
        print(f"корень настроек: {res.root}")
        print(f"конфиг: {res.backends.path if res.backends.path else '—'}")
        for b in res.backends.backends:
            print(f"  ✓ {b.name}: {b.base}  key={_key_label(b)}")
        for w in res.warnings:
            print(f"  предупреждение: {w}", file=sys.stderr)
        for e in res.errors:
            print(f"  ошибка: {e}", file=sys.stderr)
        if not res.errors and not res.warnings:
            print("ок")
    return 1 if res.errors else 0


# --- парсер -----------------------------------------------------------------

def _positive(raw: str) -> float:
    value = float(raw)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("нужно число больше нуля")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="backend-fingerprint", description="Отпечатки LLM и обнаружение подмены модели")
    p.add_argument("-V", "--version", action="version", version=f"backend-fingerprint {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def lib_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--library", default=None,
                        help="каталог библиотеки отпечатков или файл observations.sqlite3 (по умолчанию $BACKEND_FINGERPRINT_LIBRARY или <корень настроек>/fingerprints)")
        root_arg(sp)

    def root_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--root", default=None,
                        help="корень настроек с adapter.yaml/adapter.env и библиотекой fingerprints/ (по умолчанию cwd или ~/.ba; env BACKEND_FINGERPRINT_ROOT)")

    def endpoint_args(sp: argparse.ArgumentParser, fraction: float, both: bool = False) -> None:
        sp.add_argument("--base-url", help="адрес OpenAI-совместимого API (если не задан — из конфига бэкендов)")
        sp.add_argument("--model", required=True, help="модель; допускается префикс бэкенда <name>.model")
        sp.add_argument("--backend", help="имя бэкенда из adapter.yaml (по умолчанию — по префиксу модели или первый)")
        sp.add_argument("--api-key-env", help="имя переменной окружения с ключом (только с --base-url)")
        root_arg(sp)
        sp.add_argument("--suite", default="default", help="путь к YAML или имя встроенного набора")
        sp.add_argument("--concurrency", type=int, default=4)
        sp.add_argument("--probe-fraction", type=float, default=fraction)
        sp.add_argument("--timeout", type=float, default=120.0)
        sp.add_argument("--rpm", type=_positive, help="не больше N запросов в минуту (без ключа темп подбирается по 429)")
        sp.add_argument("--rate-limit-wait", type=_positive, default=300.0,
                        help="сколько секунд один запрос может ждать снятия 429 (по умолчанию 300)")
        sp.add_argument("-q", "--quiet", action="store_true", help="без строки состояния в stderr")
        sp.add_argument("--extra-body", help="JSON-объект дополнительных параметров запроса")
        sp.add_argument("--thinking", choices=["auto", "off", "minimal", "as-is", *(["both"] if both else [])], default="auto",
                        help="auto (по умолчанию) — отключить рассуждения, а если нельзя — сократить; "
                             "off — только отключить, иначе ошибка; minimal — сократить (reasoning_effort=low) "
                             "и дать запас max_tokens; as-is — ничего не менять; both (только collect) — снять два прогона, с рассуждениями "
                             "и без, для доверенной модели. Режим, заданный в --extra-body, сильнее")

    c = sub.add_parser("collect", help="снять отпечаток с одного эндпоинта")
    endpoint_args(c, 1.0, both=True)
    c.add_argument("--label", help="метка снимка; по умолчанию «провайдер-модель»")
    c.add_argument("--no-report", action="store_true", help="не сравнивать снимок с накопленными данными")
    c.add_argument("--canonical", type=_canonical_arg, metavar="NAME", required=True,
                   help="каноническое имя модели, по нему прогоны сравниваются; сборку можно указать суффиксом: qwen3.8-27b-q4_k_m")
    c.add_argument("--trusted", action="store_true", help="пометить как доверенный эталон")
    c.add_argument("--no-agent", action="store_true", help="не проверять работу с инструментами")
    c.add_argument("--no-numbers", action="store_true", help="не снимать числовую пробу")
    c.add_argument("--only", help="снять только эти секции набора через запятую, например numbers")
    c.add_argument("--no-recheck", action="store_true",
                   help="не переснимать с concurrency=1, если ответы испорчены (порча всё равно отмечается)")
    c.add_argument("--out", help="файл или каталог (по умолчанию <корень настроек>/fingerprints/<id>.json)")
    c.add_argument("--library", default=None,
                   help="каталог JSON и SQLite-журнала (по умолчанию $BACKEND_FINGERPRINT_LIBRARY или <корень>/fingerprints)")

    st = sub.add_parser("stability", help="измерить разброс серии снимков одного эндпоинта")
    endpoint_args(st, 0.5)
    st.add_argument("--runs", type=int, default=5)
    st.add_argument("--threshold", type=float, default=0.1)

    ca = sub.add_parser("calibrate", help="оценить межснимочный разброс доверенных снимков")
    ca.add_argument("label")
    ca.add_argument("--margin", type=float, default=0.02)
    lib_arg(ca)

    fp = sub.add_parser("fingerprint", help="инспекция отпечатка")
    fs = fp.add_subparsers(dest="fcmd", required=True).add_parser("show", help="показать сводку")
    fs.add_argument("ref", help="файл, id или label")
    fs.add_argument("--json", action="store_true")
    lib_arg(fs)

    fam = sub.add_parser("family", help="определить семейство по токенизатору (эталон не нужен)")
    fam.add_argument("ref", help="файл, id или label")
    fam.add_argument("--top", type=int, default=3)
    fam.add_argument("--json", action="store_true")
    lib_arg(fam)

    exit_help = "Коды выхода: 0 pass, 1 ошибка, 2 fail, 3 warn, 4 inconclusive."
    k = sub.add_parser("compare", help="сравнить кандидата с эталоном (файлы, id или label)", epilog=exit_help)
    k.add_argument("candidate")
    k.add_argument("reference")
    k.add_argument("--thresholds", help="YAML с порогами")
    k.add_argument("--json", action="store_true")
    lib_arg(k)

    tp = sub.add_parser("template", help="определить шаблон чата по числу токенов (эталон не нужен)")
    tp.add_argument("ref", help="файл, id или label")
    tp.add_argument("--top", type=int, default=3)
    tp.add_argument("--json", action="store_true")
    lib_arg(tp)

    cs = sub.add_parser("consensus", help="согласны ли между собой снимки одной модели (доверенный эталон не нужен)")
    cs.add_argument("refs", nargs="*", help="файлы, id или label; либо --model")
    cs.add_argument("--model", action="append", help="часть имени модели или метки в библиотеке; можно повторять")
    cs.add_argument("--all", action="store_true", help="учитывать все снимки, а не последний у каждого провайдера")
    cs.add_argument("--thresholds", help="YAML с порогами")
    cs.add_argument("--json", action="store_true")
    lib_arg(cs)

    h = sub.add_parser("history", help="история прогонов по парам «провайдер + модель» из SQLite-журнала")
    h.add_argument("model", nargs="?", help="часть имени модели или метки; без неё — обзор всех пар")
    h.add_argument("--provider", help="часть имени провайдера")
    h.add_argument("--limit", type=int, default=20, help="сколько последних прогонов пары показать")
    h.add_argument("--drift", action="store_true", help="сравнить каждый снимок с предыдущим снимком той же пары")
    h.add_argument("--json", action="store_true")
    lib_arg(h)

    rp = sub.add_parser("report", help="выводы по модели: провайдеры против эталона и похожие на неё модели")
    rp.add_argument("model", nargs="?", help="каноническое имя или имя у провайдера")
    rp.add_argument("--run", metavar="ID", help="отчёт об одном прогоне против всех остальных: id, его короткий хвост из history или last")
    rp.add_argument("--top", type=int, default=5, help="сколько ближайших чужих моделей показать")
    rp.add_argument("--thresholds", help="YAML с порогами")
    rp.add_argument("--json", action="store_true")
    lib_arg(rp)

    md = sub.add_parser("models", help="канонические модели и их эталоны")
    msub = md.add_subparsers(dest="mcmd", required=True)
    mli = msub.add_parser("list", help="модели, имена у провайдеров и состояние эталонов")
    mli.add_argument("--json", action="store_true")
    lib_arg(mli)
    mln = msub.add_parser("link", help="связать имя у провайдера с канонической моделью")
    mln.add_argument("alias", help="имя у провайдера, как в models list")
    mln.add_argument("canonical", type=_canonical_arg, help="каноническое имя модели")
    mln.add_argument("--provider", help="только у этого провайдера; без ключа — у всех, включая будущих")
    lib_arg(mln)
    lib_arg(msub.add_parser("rebuild", help="пересчитать эталоны всех моделей"))

    dbp = sub.add_parser("db", help="версия базы, обновление схемы и возврат из копии")
    dsub = dbp.add_subparsers(dest="dcmd", required=True)
    dst = dsub.add_parser("status", help="версия, история обновлений, целостность и копии")
    dst.add_argument("--json", action="store_true")
    lib_arg(dst)
    dmi = dsub.add_parser("migrate", help="обновить схему; перед этим делается копия")
    dmi.add_argument("--dry-run", action="store_true", help="выполнить на копии в памяти, файл не менять")
    lib_arg(dmi)
    dre = dsub.add_parser("restore", help="вернуть базу из копии; нынешняя тоже сохраняется")
    dre.add_argument("copy", help="файл копии (.bak)")
    lib_arg(dre)

    i = sub.add_parser("identify", help="найти ближайшие отпечатки в библиотеке (= library match)")
    i.add_argument("candidate")
    i.add_argument("--top", type=int, default=5)
    i.add_argument("--trusted-only", action="store_true")
    i.add_argument("--json", action="store_true")
    lib_arg(i)

    sc = sub.add_parser("scan", help="собрать отпечатки моделей из YAML и сопоставить с библиотекой")
    sc.add_argument("--models", required=True, help="YAML со списком endpoints и models")
    sc.add_argument("--only", help="через запятую: label'ы моделей из файла")
    sc.add_argument("--parallel", type=int, default=1,
                    help="сколько моделей собирать одновременно (по умолчанию 1: замеры латентности не мешают друг другу)")
    sc.add_argument("--skip-existing", action="store_true", help="пропускать модели, чей label уже есть в библиотеке")
    sc.add_argument("--top", type=int, default=3, help="сколько ближайших отпечатков показывать")
    sc.add_argument("--no-compare", action="store_true", help="не выполнять полное сравнение с эталоном")
    sc.add_argument("--thresholds", help="YAML с порогами")
    sc.add_argument("--report", help="сохранить JSON-отчёт прогона в файл")
    sc.add_argument("--strict", action="store_true", help="код выхода 2, если хоть одно сравнение дало FAIL")
    sc.add_argument("--json", action="store_true")
    sc.add_argument("-q", "--quiet", action="store_true", help="без прогресса в stderr")
    lib_arg(sc)

    lb = sub.add_parser("library", help="работа с библиотекой отпечатков")
    lsub = lb.add_subparsers(dest="lcmd", required=True)
    ll = lsub.add_parser("list", help="список отпечатков")
    ll.add_argument("--json", action="store_true")
    lib_arg(ll)
    lp = lsub.add_parser("pack", help="добавить в SQLite-журнал снимки, записанные старыми версиями")
    lib_arg(lp)
    lt = lsub.add_parser("trust", help="пометить прогоны журнала доверенными и пересчитать эталон")
    lt.add_argument("runs", nargs="+", help="id прогонов или их короткие хвосты из history")
    lt.add_argument("--off", action="store_true", help="снять пометку")
    lt.add_argument("--note", help="откуда доверие, например «веса с Hugging Face, IQ3»")
    lib_arg(lt)
    li = lsub.add_parser("import", help="добавить в журнал снимки JSON, снятые без него")
    li.add_argument("files", nargs="+", help="файлы или каталоги")
    li.add_argument("--canonical", type=_canonical_arg, metavar="NAME", help="каноническое имя модели для всех этих снимков; обязательно, если в снимке его нет")
    li.add_argument("--provider", help="имя провайдера; по умолчанию определяется по адресу")
    lib_arg(li)
    lu = lsub.add_parser("unpack", help="выгрузить снимки из SQLite-журнала в файлы JSON")
    lu.add_argument("directory", help="каталог для файлов; существующие не перезаписываются")
    lib_arg(lu)
    lm = lsub.add_parser("match", help="ближайшие отпечатки к заданному")
    lm.add_argument("candidate", help="файл, id или label")
    lm.add_argument("--top", type=int, default=5)
    lm.add_argument("--trusted-only", action="store_true")
    lm.add_argument("--json", action="store_true")
    lib_arg(lm)
    lx = lsub.add_parser("matrix", help="попарные расстояния между отпечатками")
    lx.add_argument("--labels", help="через запятую: ограничить набор меток")
    lx.add_argument("--all-snapshots", action="store_true", help="все снимки, а не только последний на метку")
    fmt = lx.add_mutually_exclusive_group()
    fmt.add_argument("--csv", action="store_true")
    fmt.add_argument("--json", action="store_true")
    lib_arg(lx)
    lc = lsub.add_parser("compare", help="полное сравнение двух отпечатков библиотеки", epilog=exit_help)
    lc.add_argument("candidate")
    lc.add_argument("reference")
    lc.add_argument("--thresholds")
    lc.add_argument("--json", action="store_true")
    lib_arg(lc)

    sub.add_parser("suites", help="встроенные наборы проб")

    bk = sub.add_parser("backends", help="конфиг бэкендов (adapter.yaml/adapter.env)")
    bsub = bk.add_subparsers(dest="bcmd", required=True)
    bl = bsub.add_parser("list", help="показать корень и бэкенды без секретов")
    bl.add_argument("--json", action="store_true")
    root_arg(bl)
    bc = bsub.add_parser("check", help="офлайн-проверка корня и конфига")
    bc.add_argument("--json", action="store_true")
    root_arg(bc)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if hasattr(a, "library"):
        a.library = _library_dir(a)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not a.verbose:  # httpx логирует каждый запрос — на сотнях проб это шум
        logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if a.cmd in ("collect", "scan") and Path(a.library).is_file():
            raise CLIError(f"--library для сбора должен быть каталогом, а это файл: {a.library}")
        if a.cmd == "collect":
            return asyncio.run(_collect(a))
        if a.cmd == "stability":
            return asyncio.run(_stability(a))
        if a.cmd == "calibrate":
            return _calibrate(a)
        if a.cmd == "fingerprint":
            return _fingerprint_show(a)
        if a.cmd == "family":
            return _family(a)
        if a.cmd == "consensus":
            return _consensus(a)
        if a.cmd == "db":
            return _db(a)
        if a.cmd == "report":
            return _report(a)
        if a.cmd == "models":
            return _models(a)
        if a.cmd == "history":
            return _history(a)
        if a.cmd == "template":
            return _template(a)
        if a.cmd == "compare":
            return _compare_cmd(a.candidate, a.reference, a)
        if a.cmd == "identify":
            return _match(a)
        if a.cmd == "scan":
            return _scan(a)
        if a.cmd == "library":
            if a.lcmd == "list":
                return _library_list(a)
            if a.lcmd == "pack":
                return _library_pack(a)
            if a.lcmd == "trust":
                return _library_trust(a)
            if a.lcmd == "import":
                return _library_import(a)
            if a.lcmd == "unpack":
                return _library_unpack(a)
            if a.lcmd == "match":
                return _match(a)
            if a.lcmd == "matrix":
                return _library_matrix(a)
            return _compare_cmd(a.candidate, a.reference, a)
        if a.cmd == "suites":
            return _suites(a)
        return _backends_list(a) if a.bcmd == "list" else _backends_check(a)
    except (CLIError, ThinkingError, APIError, StorageError) as e:
        print(f"ошибка: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
