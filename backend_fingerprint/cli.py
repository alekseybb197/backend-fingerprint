"""CLI: collect / compare / identify / scan / library / suites / serve."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import secrets
import sys
from pathlib import Path

from backend_fingerprint import __version__
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import Thresholds, compare, identify, render_report
from backend_fingerprint.fingerprint import Fingerprint, Library
from backend_fingerprint.probes import builtin_suites, load_suite

EXIT = {"pass": 0, "warn": 3, "fail": 2, "inconclusive": 4}
DEFAULT_LIBRARY = os.environ.get("BACKEND_FINGERPRINT_LIBRARY", "fingerprints")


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


def _progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --- команды ----------------------------------------------------------------

def _endpoint_args(a: argparse.Namespace):
    try:
        suite = load_suite(a.suite).subset(a.probe_fraction, random.Random(secrets.randbits(64)))
    except (ValueError, FileNotFoundError) as e:
        raise CLIError(str(e)) from None
    api_key = os.environ.get(a.api_key_env) if a.api_key_env else None
    if a.api_key_env and not api_key:
        raise CLIError(f"переменная окружения {a.api_key_env} не задана")
    try:
        extra = json.loads(a.extra_body) if a.extra_body else None
    except ValueError as e:
        raise CLIError(f"--extra-body: невалидный JSON: {e}") from None
    if extra is not None and not isinstance(extra, dict):
        raise CLIError("--extra-body должен быть JSON-объектом")
    return suite, api_key, extra


async def _collect(a: argparse.Namespace) -> int:
    suite, api_key, extra = _endpoint_args(a)
    async with ChatClient(a.base_url, a.model, api_key, timeout_s=a.timeout, extra_body=extra) as client:
        fp = await collect(client, suite, label=a.label, trusted=a.trusted, concurrency=a.concurrency)
    out = Path(a.out) if a.out else Path(f"{fp.id}.json")
    if out.is_dir() or (a.out and a.out.endswith(("/", os.sep))):
        out = out / f"{fp.id}.json"
    fp.save(out)
    print(f"отпечаток: {out}")
    print(f"  logprobs={fp.capabilities.get('logprobs')} tok={len(fp.tokenizer_deltas)} "
          f"lp={len(fp.logprobs)} smp={sum(map(len, fp.samples.values()))} beh={len(fp.behavior)} "
          f"latency_runs={len(fp.latency.ttft_ms)} errors={len(fp.errors)}")
    for n in fp.notices:
        print(f"  · {n}", file=sys.stderr)
    for e in fp.errors[:5]:
        print(f"  ! {e}", file=sys.stderr)
    return 0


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
        items, _ = asyncio.run(scan(
            cfg, a.library, only=only, parallel=a.parallel, skip_existing=a.skip_existing,
            top=a.top, run_compare=not a.no_compare, thresholds=_thresholds(a.thresholds),
            progress=None if a.quiet else _progress,
        ))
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
    suite, api_key, extra = _endpoint_args(a)
    suite.latency = None
    if not any((suite.tokenizer, suite.logprobs, suite.sampling)):
        raise CLIError("stability требует пробы tokenizer, logprobs или sampling")
    async with ChatClient(a.base_url, a.model, api_key, timeout_s=a.timeout, extra_body=extra) as client:
        fps = [await collect(client, suite, label=f"stability-{i + 1}", concurrency=a.concurrency)
               for i in range(a.runs)]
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
    result = fp.model_dump(include={"id", "label", "schema_version", "trusted", "created_at", "endpoint",
                                    "capabilities", "planned_probes", "collection", "errors", "notices"})
    result["probe_counts"] = {"tok": len(fp.tokenizer_deltas), "lp": len(fp.logprobs),
                              "smp": len(fp.samples), "beh": len(fp.behavior), "lat": len(fp.latency.ttft_ms),
                              **{kind: len(values) for kind, values in fp.diagnostics.items()}}
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for key, value in result.items():
            print(f"{key}: {value}")
    return 0


def _suites(_: argparse.Namespace) -> int:
    for name in builtin_suites():
        print(name)
    return 0


def _serve(a: argparse.Namespace) -> int:
    import uvicorn
    from backend_fingerprint.service import create_app, load_config
    app = create_app(load_config(a.config))
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)
    return 0


# --- парсер -----------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="backend-fingerprint", description="Отпечатки LLM и обнаружение подмены модели")
    p.add_argument("-V", "--version", action="version", version=f"backend-fingerprint {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def lib_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--library", default=DEFAULT_LIBRARY,
                        help="каталог библиотеки отпечатков (по умолчанию $BACKEND_FINGERPRINT_LIBRARY или ./fingerprints)")

    def endpoint_args(sp: argparse.ArgumentParser, fraction: float) -> None:
        sp.add_argument("--base-url", required=True, help="адрес OpenAI-совместимого API")
        sp.add_argument("--model", required=True)
        sp.add_argument("--api-key-env", help="имя переменной окружения с ключом")
        sp.add_argument("--suite", default="default", help="путь к YAML или имя встроенного набора")
        sp.add_argument("--concurrency", type=int, default=4)
        sp.add_argument("--probe-fraction", type=float, default=fraction)
        sp.add_argument("--timeout", type=float, default=120.0)
        sp.add_argument("--extra-body", help="JSON-объект дополнительных параметров запроса")

    c = sub.add_parser("collect", help="снять отпечаток с одного эндпоинта")
    endpoint_args(c, 1.0)
    c.add_argument("--label", required=True, help="метка модели")
    c.add_argument("--trusted", action="store_true", help="пометить как доверенный эталон")
    c.add_argument("--out", help="файл или каталог")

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

    exit_help = "Коды выхода: 0 pass, 1 ошибка, 2 fail, 3 warn, 4 inconclusive."
    k = sub.add_parser("compare", help="сравнить кандидата с эталоном (файлы, id или label)", epilog=exit_help)
    k.add_argument("candidate")
    k.add_argument("reference")
    k.add_argument("--thresholds", help="YAML с порогами")
    k.add_argument("--json", action="store_true")
    lib_arg(k)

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

    s = sub.add_parser("serve", help="запустить сервис")
    s.add_argument("--config", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8088)
    s.add_argument("--log-level", default="info")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not a.verbose:  # httpx логирует каждый запрос — на сотнях проб это шум
        logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if a.cmd == "collect":
            return asyncio.run(_collect(a))
        if a.cmd == "stability":
            return asyncio.run(_stability(a))
        if a.cmd == "calibrate":
            return _calibrate(a)
        if a.cmd == "fingerprint":
            return _fingerprint_show(a)
        if a.cmd == "compare":
            return _compare_cmd(a.candidate, a.reference, a)
        if a.cmd == "identify":
            return _match(a)
        if a.cmd == "scan":
            return _scan(a)
        if a.cmd == "library":
            if a.lcmd == "list":
                return _library_list(a)
            if a.lcmd == "match":
                return _match(a)
            if a.lcmd == "matrix":
                return _library_matrix(a)
            return _compare_cmd(a.candidate, a.reference, a)
        if a.cmd == "suites":
            return _suites(a)
        return _serve(a)
    except CLIError as e:
        print(f"ошибка: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
