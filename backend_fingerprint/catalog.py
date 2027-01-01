"""Пакетный сбор отпечатков по списку моделей и сопоставление с библиотекой.

Сценарий: в YAML перечислены endpoint'ы и модели (доверенные эталоны и модели
провайдеров). `scan` снимает отпечатки, складывает их в библиотеку и для каждого
нового снимка ищет ближайшие отпечатки среди уже собранных; с ближайшим доверенным
эталоном выполняется полное сравнение с вердиктом.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import secrets
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ContextManager

import httpx
import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import RELATION_TEXT, Report, Thresholds, compare, fingerprint_distance, identify
from backend_fingerprint.fingerprint import Fingerprint, Library, check_canonical, default_label, new_fingerprint_id
from backend_fingerprint.probes import load_suite
from backend_fingerprint.progress import Tracker
from backend_fingerprint.reference import render_run, run_reports
from backend_fingerprint.storage import database_path, record_run
from backend_fingerprint.thinking import ThinkingMode

log = logging.getLogger(__name__)
LABEL_RE = re.compile(r"^[^\x00-\x1f]{1,120}$")


# --- конфигурация ---------------------------------------------------------

class EndpointSpec(BaseModel):
    base_url: str
    api_key_env: str | None = None  # имя переменной окружения; сам ключ в файле не хранится
    timeout_s: float = Field(120.0, gt=0)
    rpm: float | None = Field(None, gt=0)  # запросов в минуту на одну модель
    rate_limit_wait_s: float = Field(300.0, gt=0)


class ModelSpec(BaseModel):
    label: str = ""  # не задана — «endpoint-модель»
    endpoint: str
    model: str
    canonical: str  # каноническое имя: по нему прогоны сравниваются
    trusted: bool = False
    # За какую модель провайдер выдаёт эту: id или label доверенного эталона.
    # Не задан — сравнение с ближайшим доверенным эталоном.
    reference: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    thinking: ThinkingMode | None = None  # не задан — берётся из defaults
    suite: str | None = None
    probe_fraction: float | None = Field(None, gt=0.0, le=1.0)
    concurrency: int | None = Field(None, ge=1, le=64)

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        if v and (not LABEL_RE.match(v) or not v.strip()):
            raise ValueError("label: 1–120 печатных символов")
        return v

    @field_validator("canonical")
    @classmethod
    def _canonical(cls, v: str) -> str:
        return check_canonical(v)

    @model_validator(mode="before")
    @classmethod
    def _required(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("canonical"):
            raise ValueError(f"модель {data.get('label') or data.get('model')}: задайте canonical, каноническое имя модели")
        return data

    @model_validator(mode="after")
    def _default_label(self) -> ModelSpec:
        self.label = self.label or default_label(self.endpoint, self.model)
        return self


class ScanDefaults(BaseModel):
    suite: str = "default"
    thinking: ThinkingMode = "auto"
    probe_fraction: float = Field(1.0, gt=0.0, le=1.0)
    concurrency: int = Field(4, ge=1, le=64)


class ScanConfig(BaseModel):
    defaults: ScanDefaults = Field(default_factory=ScanDefaults)
    endpoints: dict[str, EndpointSpec]
    models: list[ModelSpec]
    # Каталог файла конфигурации: относительные пути к suite считаются от него.
    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @model_validator(mode="after")
    def _check(self) -> "ScanConfig":
        labels = [m.label for m in self.models]
        dup = sorted({x for x in labels if labels.count(x) > 1})
        if dup:
            raise ValueError(f"повторяющиеся label: {dup}")
        missing = sorted({m.endpoint for m in self.models} - set(self.endpoints))
        if missing:
            raise ValueError(f"неизвестные endpoint: {missing}")
        return self


def load_scan_config(path: str | Path) -> ScanConfig:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg = ScanConfig.model_validate(data)
    cfg.base_dir = p.resolve().parent
    return cfg


# --- сбор -----------------------------------------------------------------

@dataclass
class ScanItem:
    spec: ModelSpec
    fingerprint: Fingerprint | None = None
    path: Path | None = None
    error: str | None = None
    skipped: bool = False
    nearest: list[dict[str, Any]] = field(default_factory=list)
    report: Report | None = None
    reference_note: str | None = None
    recorded: bool = False
    top: int = 3
    similarity: dict[str, Any] | None = None  # отчёт о прогоне против всего журнала


HttpFactory = Callable[[], httpx.AsyncClient]
Progress = Callable[[str], None]
Track = Callable[[str], ContextManager[Tracker]]


async def _collect_one(cfg: ScanConfig, spec: ModelSpec, *, http_factory: HttpFactory | None,
                       run_id: str | None = None, track: Tracker | None = None) -> Fingerprint:
    ep = cfg.endpoints[spec.endpoint]
    api_key = None
    if ep.api_key_env:
        api_key = os.environ.get(ep.api_key_env)
        if not api_key:
            raise RuntimeError(f"переменная окружения {ep.api_key_env} не задана")
    rng = random.Random(secrets.randbits(64))
    suite = load_suite(spec.suite or cfg.defaults.suite, cfg.base_dir)
    suite = suite.subset(spec.probe_fraction or cfg.defaults.probe_fraction, rng)
    http = http_factory() if http_factory else None
    async with ChatClient(ep.base_url, spec.model, api_key, http=http, own_http=True,
                          timeout_s=ep.timeout_s, extra_body=spec.extra_body,
                          rpm=ep.rpm, rate_limit_wait_s=ep.rate_limit_wait_s) as client:
        return await collect(client, suite, label=spec.label, trusted=spec.trusted,
                             concurrency=spec.concurrency or cfg.defaults.concurrency, rng=rng,
                             thinking=spec.thinking or cfg.defaults.thinking, run_id=run_id, track=track)


async def scan(
    cfg: ScanConfig,
    library_dir: str | Path,
    *,
    only: list[str] | None = None,
    parallel: int = 1,
    skip_existing: bool = False,
    top: int = 3,
    run_compare: bool = True,
    thresholds: Thresholds | None = None,
    http_factory: HttpFactory | None = None,
    progress: Progress | None = None,
    track: Track | None = None,
) -> tuple[list[ScanItem], Library]:
    """Снимает отпечатки выбранных моделей, сохраняет в библиотеку и сопоставляет с ней."""
    lib_dir = Path(library_dir)
    lib_dir.mkdir(parents=True, exist_ok=True)
    db_path = database_path(lib_dir)
    library = Library.load_dir(lib_dir)
    say = progress or (lambda _msg: None)

    specs = cfg.models
    if only:
        unknown = sorted(set(only) - {m.label for m in specs})
        if unknown:
            raise ValueError(f"неизвестные label в --only: {unknown}")
        specs = [m for m in specs if m.label in set(only)]

    items = [ScanItem(spec=s, top=max(top, 1)) for s in specs]
    existing = {fp.label for fp in library.items.values()}
    if parallel > 1 and len(specs) > 1:
        log.warning("Параллельный scan: замеры латентности могут влиять друг на друга")
    sem = asyncio.Semaphore(max(1, parallel))

    async def run(number: int, item: ScanItem) -> None:
        if skip_existing and item.spec.label in existing:
            item.skipped = True
            say(f"• {item.spec.label}: уже есть в библиотеке, пропуск")
            return
        async with sem:
            say(f"→ {item.spec.label}: сбор ({item.spec.model} @ {item.spec.endpoint})")
            run_id = new_fingerprint_id(item.spec.label)
            try:
                with record_run(db_path, run_id, warn=log.warning, provider=item.spec.endpoint,
                                base_url=cfg.endpoints[item.spec.endpoint].base_url,
                                model=item.spec.model, requested_model=item.spec.model,
                                label=item.spec.label, trusted=item.spec.trusted,
                                canonical=item.spec.canonical) as record:
                    with track(f"[{number}/{len(items)}] {item.spec.label}") if track else nullcontext() as t:
                        fp = await _collect_one(cfg, item.spec, http_factory=http_factory, run_id=run_id, track=t)
                    fp.canonical_model = item.spec.canonical
                    item.path = fp.save(lib_dir / f"{fp.id}.json")
                    record.complete(fp, item.path)
                    item.recorded = record.recorded
            except Exception as e:  # одна модель не должна срывать весь прогон
                item.error = f"{type(e).__name__}: {e}"
                say(f"✗ {item.spec.label}: {item.error}")
                return
            item.fingerprint = fp
            say(f"✓ {item.spec.label}: {item.path.name} (ошибок сбора: {len(fp.errors)})")

    await asyncio.gather(*(run(n, i) for n, i in enumerate(items, 1)))

    # Сопоставление — после сбора всех моделей, чтобы новые снимки видели друг друга.
    collected = {i.fingerprint.id: i.fingerprint for i in items if i.fingerprint}
    library.items.update(collected)
    th = thresholds or Thresholds()
    for item in items:
        fp = item.fingerprint
        if fp is None:
            continue
        item.nearest = identify(fp, library)[:max(top, 1)]
        if run_compare:
            ref, note = select_reference(fp, item.spec, library)
            item.reference_note = note
            if ref is not None:
                item.report = compare(fp, ref, th, rng=np.random.default_rng(secrets.randbits(64)))
    if run_compare:
        ids = [i.fingerprint.id for i in items if i.fingerprint and i.recorded]
        if ids:
            say("сравниваю с накопленными данными")
        reports = run_reports(db_path, ids, th, warn=log.warning)
        for item in items:
            item.similarity = reports.get(item.fingerprint.id) if item.fingerprint else None
    return items, library


def best_trusted_match(fp: Fingerprint, library: Library, *, same_label: bool = False) -> Fingerprint | None:
    """Ближайший доверенный отпечаток (кроме самого снимка)."""
    for row in identify(fp, library):
        if row["trusted"] and (not same_label or row["label"] == fp.label):
            return library.items[row["reference_id"]]
    return None


def select_reference(fp: Fingerprint, spec: ModelSpec, library: Library) -> tuple[Fingerprint | None, str | None]:
    """С чем сравнивать новый снимок.

    - задан reference → этот доверенный эталон (заявленная модель);
    - снимок сам доверенный → только прошлый снимок той же метки (контроль дрейфа источника),
      иначе доверенный Qwen получил бы бессмысленный FAIL против доверенной Llama;
    - иначе → ближайший доверенный эталон (идентификация неизвестной модели).
    """
    if spec.reference:
        ref = library.resolve_trusted(spec.reference)
        if ref is None:
            return None, f"эталон {spec.reference!r} не найден среди доверенных"
        return ref, None
    if fp.trusted:
        prev = [f for f in library.items.values() if f.label == fp.label and f.trusted and f.id != fp.id]
        if not prev:
            return None, "первый доверенный снимок этой метки — сравнивать не с чем"
        return max(prev, key=lambda f: f.created_at), None
    ref = best_trusted_match(fp, library)
    return (ref, None) if ref else (None, "в библиотеке нет доверенного эталона с общими пробами")


# --- матрица расстояний ---------------------------------------------------

def distance_matrix(fps: list[Fingerprint]) -> list[list[float | None]]:
    n = len(fps)
    m: list[list[float | None]] = [[None] * n for _ in range(n)]
    for i in range(n):
        m[i][i] = 0.0
        for j in range(i + 1, n):
            res = fingerprint_distance(fps[i], fps[j])
            d = round(res[0], 4) if res else None
            m[i][j] = m[j][i] = d
    return m


def render_matrix(fps: list[Fingerprint], m: list[list[float | None]]) -> str:
    lines = ["Легенда:"]
    for i, fp in enumerate(fps, 1):
        lines.append(f"  [{i}] {fp.label}{'' if fp.trusted else '  (untrusted)'}  {fp.id}")
    header = "      " + "".join(f"{f'[{j}]':>7}" for j in range(1, len(fps) + 1))
    lines += ["", header]
    for i, row in enumerate(m, 1):
        cells = "".join(f"{'—' if v is None else f'{v:.3f}':>7}" for v in row)
        lines.append(f"{f'[{i}]':>5} {cells}")
    lines.append("")
    lines.append("0 — неотличимы, 1 — максимально далеки; «—» — нет общих проб.")
    return "\n".join(lines)


def matrix_csv(fps: list[Fingerprint], m: list[list[float | None]]) -> str:
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["label"] + [fp.label for fp in fps])
    for fp, row in zip(fps, m):
        w.writerow([fp.label] + ["" if v is None else v for v in row])
    return buf.getvalue()


# --- вывод ----------------------------------------------------------------

ICON = {"pass": "✅", "warn": "⚠️ ", "fail": "❌", "inconclusive": "❔"}


def scan_summary(items: list[ScanItem]) -> dict[str, Any]:
    out = []
    for it in items:
        fp = it.fingerprint
        row: dict[str, Any] = {"label": it.spec.label, "endpoint": it.spec.endpoint, "model": it.spec.model,
                               "trusted": it.spec.trusted, "skipped": it.skipped, "error": it.error}
        if fp:
            row.update({"fingerprint_id": fp.id, "path": str(it.path), "collection_errors": len(fp.errors),
                        "notices": fp.notices, "logprobs": fp.capabilities.get("logprobs", False),
                        "nearest": it.nearest})
        if it.similarity:
            row["similarity"] = it.similarity
        if it.reference_note:
            row["reference_note"] = it.reference_note
        if it.report:
            row["comparison"] = {
                "reference_id": it.report.reference_id, "reference_label": it.report.reference_label,
                "verdict": it.report.verdict,
                "relation": it.report.relation,
                "checks": {c.name: {"status": c.status, "detail": c.detail} for c in it.report.checks},
                "warnings": it.report.warnings,
            }
        out.append(row)
    return {"items": out}


def render_scan(items: list[ScanItem]) -> str:
    lines: list[str] = []
    for it in items:
        lines.append(f"■ {it.spec.label}  ({it.spec.model} @ {it.spec.endpoint})")
        if it.skipped:
            lines.append("    пропущено: уже есть в библиотеке")
            continue
        if it.error:
            lines.append(f"    ошибка: {it.error}")
            continue
        fp = it.fingerprint
        assert fp is not None
        lines.append(f"    снимок: {fp.id}  logprobs={fp.capabilities.get('logprobs')}  ошибок={len(fp.errors)}")
        for n in fp.notices:
            lines.append(f"    · {n}")
        if it.similarity:  # в нём есть и ближайшие
            lines += [f"    {line}" for line in render_run(it.similarity, it.top).splitlines()]
        elif it.nearest:
            lines.append("    ближайшие:")
            for k, r in enumerate(it.nearest, 1):
                comp = " ".join(f"{a}={b}" for a, b in r["components"].items())
                mark = "" if r["trusted"] else " (untrusted)"
                lines.append(f"      {k}. d={r['distance']:.4f}  {r['label']}{mark}  [{comp}] — {r['similarity']['band']}")
        else:
            lines.append("    ближайшие: библиотека пуста или нет общих проб")
        if it.report:
            lines.append(f"    сравнение с эталоном {it.report.reference_label}: "
                         f"{ICON[it.report.verdict]} {it.report.verdict.upper()}  "
                         + " ".join(f"{c.name}={c.status}" for c in it.report.checks))
            lines.append(f"      вывод: {RELATION_TEXT[it.report.relation]}")
            fails = [c for c in it.report.checks if c.status in ("fail", "warn")]
            for c in fails:
                lines.append(f"      {c.name}: {c.detail}")
        elif it.reference_note:
            lines.append(f"    сравнение: {it.reference_note}")
    return "\n".join(lines)
