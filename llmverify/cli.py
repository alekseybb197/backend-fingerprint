"""CLI: collect / compare / identify / serve."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from llmverify.client import ChatClient
from llmverify.collector import collect
from llmverify.compare import Thresholds, compare, identify, render_report
from llmverify.fingerprint import Fingerprint, Library
from llmverify.probes import DEFAULT_SUITE_PATH, load_suite

EXIT = {"pass": 0, "warn": 3, "fail": 2, "inconclusive": 4}


def _thresholds(path: str | None) -> Thresholds:
    if not path:
        return Thresholds()
    import yaml
    return Thresholds.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


async def _collect(a: argparse.Namespace) -> int:
    suite = load_suite(a.suite)
    import random
    import secrets
    try:
        suite = suite.subset(a.probe_fraction, random.Random(secrets.randbits(64)))
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    api_key = os.environ.get(a.api_key_env) if a.api_key_env else None
    if a.api_key_env and not api_key:
        print(f"переменная окружения {a.api_key_env} не задана", file=sys.stderr)
        return 1
    extra = json.loads(a.extra_body) if a.extra_body else None
    async with ChatClient(a.base_url, a.model, api_key, timeout_s=a.timeout, extra_body=extra) as client:
        fp = await collect(client, suite, label=a.label, trusted=a.trusted, concurrency=a.concurrency)
    out = Path(a.out) if a.out else Path(f"{fp.id}.json")
    if out.is_dir():
        out = out / f"{fp.id}.json"
    fp.save(out)
    print(f"отпечаток: {out}")
    print(f"  logprobs={fp.capabilities.get('logprobs')} tok={len(fp.tokenizer_deltas)} "
          f"lp={len(fp.logprobs)} smp={sum(map(len, fp.samples.values()))} beh={len(fp.behavior)} "
          f"latency_runs={len(fp.latency.tps)} errors={len(fp.errors)}")
    for e in fp.errors[:5]:
        print(f"  ! {e}", file=sys.stderr)
    return 0


def _compare(a: argparse.Namespace) -> int:
    rep = compare(Fingerprint.load(a.candidate), Fingerprint.load(a.reference), _thresholds(a.thresholds))
    print(rep.model_dump_json(indent=2) if a.json else render_report(rep))
    return EXIT[rep.verdict]


def _identify(a: argparse.Namespace) -> int:
    ranking = identify(Fingerprint.load(a.candidate), Library.load_dir(a.library))
    if a.json:
        print(json.dumps(ranking, ensure_ascii=False, indent=2))
    else:
        if not ranking:
            print("библиотека пуста или нет общих проб")
        for i, r in enumerate(ranking[: a.top], 1):
            comp = " ".join(f"{k}={v}" for k, v in r["components"].items())
            print(f"{i:>2}. d={r['distance']:.4f}  {r['label']}  [{comp}]{'' if r['trusted'] else '  (untrusted)'}")
    return 0


def _serve(a: argparse.Namespace) -> int:
    import uvicorn
    from llmverify.service import create_app, load_config
    app = create_app(load_config(a.config))
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llmverify", description="Отпечатки LLM и обнаружение подмены модели")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="снять отпечаток с эндпоинта")
    c.add_argument("--base-url", required=True, help="напр. https://api.provider.com/v1")
    c.add_argument("--model", required=True)
    c.add_argument("--api-key-env", help="имя переменной окружения с ключом (ключ в аргументах не принимается)")
    c.add_argument("--suite", default=str(DEFAULT_SUITE_PATH))
    c.add_argument("--label", required=True, help="метка модели, напр. qwen2.5-coder-32b@bf16")
    c.add_argument("--trusted", action="store_true", help="пометить как доверенный эталон")
    c.add_argument("--out", help="файл или каталог")
    c.add_argument("--concurrency", type=int, default=4)
    c.add_argument("--probe-fraction", type=float, default=1.0)
    c.add_argument("--timeout", type=float, default=120.0)
    c.add_argument("--extra-body", help='JSON, добавляемый в каждый запрос, напр. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')

    k = sub.add_parser("compare", help="сравнить кандидата с эталоном")
    k.add_argument("candidate")
    k.add_argument("reference")
    k.add_argument("--thresholds", help="YAML с порогами")
    k.add_argument("--json", action="store_true")

    i = sub.add_parser("identify", help="найти ближайшие эталоны в библиотеке")
    i.add_argument("candidate")
    i.add_argument("--library", default="fingerprints")
    i.add_argument("--top", type=int, default=5)
    i.add_argument("--json", action="store_true")

    s = sub.add_parser("serve", help="запустить сервис")
    s.add_argument("--config", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8088)
    s.add_argument("--log-level", default="info")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not a.verbose:  # httpx логирует каждый запрос — на сотнях проб это шум
        logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.cmd == "collect":
        return asyncio.run(_collect(a))
    if a.cmd == "compare":
        return _compare(a)
    if a.cmd == "identify":
        return _identify(a)
    return _serve(a)
