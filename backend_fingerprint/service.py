"""HTTP-сервис: периодические аудиты, Prometheus-метрики, API отчётов,
опциональный прозрачный прокси с проверкой счётчика токенов на боевом трафике."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import random
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import numpy as np
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.background import BackgroundTask

from backend_fingerprint import __version__
from backend_fingerprint.backends import default_library_dir, load_backends, route_backend
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import collect
from backend_fingerprint.compare import Report, Thresholds, compare
from backend_fingerprint.fingerprint import Library
from backend_fingerprint.probes import DEFAULT_SUITE_PATH, Suite, load_suite
from backend_fingerprint.thinking import ThinkingMode

log = logging.getLogger("backend_fingerprint.service")
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
FILE_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,200}\.json$")
VERDICT_CODE = {"pass": 0, "warn": 1, "fail": 2, "inconclusive": 3}
STATUS_CODE = {"pass": 0, "warn": 1, "fail": 2, "skip": -1}
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
               "transfer-encoding", "upgrade", "host", "content-length", "content-encoding"}


def parse_duration(v: Any) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", str(v))
    if not m:
        raise ValueError(f"неверная длительность: {v!r}")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


# --- конфигурация ---------------------------------------------------------

class TargetConfig(BaseModel):
    name: str
    base_url: str | None = None  # либо backend: имя бэкенда из adapter.yaml
    backend: str | None = None
    model: str
    api_key_env: str | None = None
    reference: str  # id или label доверенного эталона в библиотеке
    suite: str = str(DEFAULT_SUITE_PATH)
    interval: float = 6 * 3600
    jitter: float = Field(0.3, ge=0.0, lt=1.0)
    probe_fraction: float = Field(0.5, gt=0.0, le=1.0)
    concurrency: int = Field(4, ge=1, le=64)
    timeout_s: float = 120.0
    rpm: float | None = Field(None, gt=0)  # запросов в минуту
    rate_limit_wait_s: float = Field(300.0, gt=0)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    thinking: ThinkingMode | None = None  # не задан — тот же режим, в котором снят эталон

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("name: только [A-Za-z0-9_.-], до 64 символов")
        return v

    @model_validator(mode="after")
    def _endpoint(self) -> "TargetConfig":
        if not self.base_url and not self.backend:
            raise ValueError(f"target {self.name}: нужен base_url или backend")
        if self.base_url and self.backend:
            raise ValueError(f"target {self.name}: base_url и backend взаимоисключающие")
        if self.backend and self.api_key_env:
            raise ValueError(f"target {self.name}: api_key_env задаётся только с base_url")
        return self

    @field_validator("interval", mode="before")
    @classmethod
    def _interval(cls, v: Any) -> float:
        d = parse_duration(v)
        if d < 60:
            raise ValueError("interval не меньше 60 с")
        return d


class ProxyConfig(BaseModel):
    enabled: bool = False
    upstream_base_url: str = ""
    # Если задан — прокси сам подставляет ключ провайдера, и клиенты обязаны
    # предъявить client_token (иначе прокси превращается в открытый релей к платному ключу).
    upstream_api_key_env: str | None = None
    client_token_env: str | None = None
    sample_rate: float = Field(0.05, ge=0.0, le=1.0)
    hf_tokenizer: str | None = None  # напр. "Qwen/Qwen2.5-Coder-32B-Instruct"; нужен пакет transformers
    hf_local_files_only: bool = False
    hf_load_timeout_s: float = Field(30.0, gt=0, allow_inf_nan=False)
    template_overhead: int = 0  # поправка: сколько токенов провайдер добавляет сверх локального chat template
    timeout_s: float = 600.0

    @model_validator(mode="after")
    def _check(self) -> "ProxyConfig":
        if self.enabled and not self.upstream_base_url:
            raise ValueError("proxy.upstream_base_url обязателен при enabled: true")
        if self.upstream_api_key_env and not self.client_token_env:
            raise ValueError("proxy.upstream_api_key_env требует proxy.client_token_env")
        return self


class ServiceConfig(BaseModel):
    library_dir: str | None = None  # по умолчанию <root>/fingerprints
    reports_dir: str = "reports"
    root: str | None = None  # корень настроек бэкендов для target'ов с backend
    max_reports_per_target: int | None = Field(None, ge=1)
    admin_token_env: str | None = None
    thresholds: Thresholds = Field(default_factory=Thresholds)
    targets: list[TargetConfig] = Field(default_factory=list)
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)

    @model_validator(mode="after")
    def _uniq(self) -> "ServiceConfig":
        names = [t.name for t in self.targets]
        if len(names) != len(set(names)):
            raise ValueError("имена targets должны быть уникальны")
        return self


def load_config(path: str | Path) -> ServiceConfig:
    return ServiceConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


# --- метрики ------------------------------------------------------------

class Metrics:
    def __init__(self, registry: CollectorRegistry):
        r = registry
        self.verdict = Gauge("backend_fingerprint_audit_verdict", "0=pass 1=warn 2=fail 3=inconclusive", ["target"], registry=r)
        self.check = Gauge("backend_fingerprint_check_status", "0=pass 1=warn 2=fail -1=skip", ["target", "check"], registry=r)
        self.tok_match = Gauge("backend_fingerprint_tokenizer_match", "доля совпавших проб токенизатора", ["target"], registry=r)
        self.overhead = Gauge("backend_fingerprint_template_overhead_delta", "Δ накладных токенов шаблона", ["target"], registry=r)
        self.top1 = Gauge("backend_fingerprint_logprob_top1_agreement", "совпадение top-1", ["target"], registry=r)
        self.js = Gauge("backend_fingerprint_logprob_js_median", "медианная Jensen–Shannon divergence", ["target"], registry=r)
        self.mmd_p = Gauge("backend_fingerprint_mmd_pvalue", "p-value MMD-теста", ["target"], registry=r)
        self.last_ts = Gauge("backend_fingerprint_audit_last_timestamp", "unix time последнего завершённого аудита (или старта сервиса)", ["target"], registry=r)
        self.last_attempt = Gauge("backend_fingerprint_audit_last_attempt_timestamp", "unix time последней попытки аудита", ["target"], registry=r)
        self.interval = Gauge("backend_fingerprint_audit_interval_seconds", "настроенный базовый интервал аудита", ["target"], registry=r)
        self.consecutive_failures = Gauge(
            "backend_fingerprint_audit_consecutive_failures", "число подряд идущих завершённых аудитов FAIL", ["target"], registry=r
        )
        self.duration = Histogram("backend_fingerprint_audit_duration_seconds", "длительность аудита", ["target"],
                                  buckets=(10, 30, 60, 120, 300, 600, 1200, 3600), registry=r)
        self.errors = Counter("backend_fingerprint_audit_errors_total", "аудиты, завершившиеся исключением", ["target"], registry=r)
        self.proxy_requests = Counter("backend_fingerprint_proxy_requests_total", "запросы через прокси", ["stream"], registry=r)
        self.proxy_delta = Histogram("backend_fingerprint_proxy_prompt_token_delta", "prompt_tokens провайдера − ожидаемые",
                                     buckets=(-100, -20, -5, -1, 0, 1, 5, 20, 100, 500), registry=r)
        self.proxy_mismatch = Counter("backend_fingerprint_proxy_token_mismatch_total", "запросы с несовпадением токенов", registry=r)

    def observe_report(self, target: str, rep: Report, consecutive_failures: int) -> None:
        self.verdict.labels(target).set(VERDICT_CODE[rep.verdict])
        self.consecutive_failures.labels(target).set(consecutive_failures)
        for ch in rep.checks:
            self.check.labels(target, ch.name).set(STATUS_CODE[ch.status])
        m = lambda name: (rep.check(name).metrics if rep.check(name) else {})  # noqa: E731
        # Если проверка в этом аудите пропущена, значение из прошлого аудита нельзя
        # оставлять в gauge — алерты и дашборды увидят его как текущее. Ставим NaN.
        for gauge, check, key in (
            (self.tok_match, "tokenizer", "match"),
            (self.overhead, "tokenizer", "template_overhead_delta"),
            (self.top1, "logprobs", "top1_agreement"),
            (self.js, "logprobs", "js_median"),
            (self.mmd_p, "mmd", "p_value"),
        ):
            v = m(check).get(key)
            gauge.labels(target).set(float(v) if v is not None else float("nan"))


# --- подсчёт токенов для прокси -------------------------------------------

TokenCounter = Callable[[list[dict[str, Any]]], int]


class SSEUsageExtractor:
    """Извлекает только usage из SSE, не накапливая содержимое ответа."""

    MAX_BUFFER = 2 * 1024 * 1024

    def __init__(self) -> None:
        self.buffer = b""
        self.usage: dict[str, Any] | None = None
        self.disabled = False

    def feed(self, chunk: bytes) -> None:
        if self.disabled:
            return
        self.buffer += chunk
        while match := re.search(rb"\r?\n\r?\n", self.buffer):
            event = self.buffer[:match.start()]
            self.buffer = self.buffer[match.end():]
            self._parse_event(event)
        if len(self.buffer) > self.MAX_BUFFER:
            # Слишком большой SSE event: проверку пропускаем, проксирование не ломаем.
            self.disabled = True
            self.buffer = b""

    def close(self) -> None:
        """Разбирает хвост буфера: последний event может прийти без завершающей пустой строки."""
        if not self.disabled and self.buffer.strip():
            self._parse_event(self.buffer)
        self.buffer = b""

    def _parse_event(self, event: bytes) -> None:
        data = [line[5:].lstrip() for line in event.splitlines() if line.startswith(b"data:")]
        if not data:
            return
        payload = b"\n".join(data)
        if payload == b"[DONE]":
            return
        try:
            obj = json.loads(payload)
        except (UnicodeDecodeError, ValueError):
            return
        usage = obj.get("usage") if isinstance(obj, dict) else None
        if isinstance(usage, dict):
            self.usage = usage


def hf_token_counter(model_id: str, *, local_files_only: bool = False) -> TokenCounter | None:
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError:
        log.warning("transformers не установлен — проверка токенов в прокси отключена")
        return None
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)

    def count(messages: list[dict[str, Any]]) -> int:
        return len(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))

    return count


# --- состояние сервиса ----------------------------------------------------

class ServiceState:
    def __init__(self, cfg: ServiceConfig, *, http_factory: Callable[[], httpx.AsyncClient] | None = None,
                 token_counter: TokenCounter | None = None, registry: CollectorRegistry | None = None):
        self.cfg = cfg
        self.http_factory = http_factory
        self.registry = registry or CollectorRegistry()
        self.metrics = Metrics(self.registry)
        self.library_dir = cfg.library_dir or str(default_library_dir(cfg.root))
        self.library = Library.load_dir(self.library_dir)
        self.reports_dir = Path(cfg.reports_dir).resolve()
        self.targets = {t.name: t for t in cfg.targets}
        for t in cfg.targets:
            self.metrics.interval.labels(t.name).set(t.interval)
            self.metrics.last_ts.labels(t.name).set_to_current_time()
            self.metrics.consecutive_failures.labels(t.name).set(0)
        self.locks = {t.name: asyncio.Lock() for t in cfg.targets}
        self.last: dict[str, dict[str, Any]] = {}
        self._consecutive_failures = {t.name: 0 for t in cfg.targets}
        self._suites: dict[str, Suite] = {}
        self._backend_cfg: tuple[Any] | tuple[()] = ()  # кеш load_backends(cfg.root)
        self._tasks: list[asyncio.Task[None]] = []
        self._proxy_http: httpx.AsyncClient | None = None
        self._token_counter = token_counter
        self._token_counter_loaded = token_counter is not None
        self._token_counter_lock = asyncio.Lock()
        self._sr = secrets.SystemRandom()

    # suites кешируются; относительные пути — от рабочего каталога сервиса
    def suite(self, path: str) -> Suite:
        if path not in self._suites:
            self._suites[path] = load_suite(path)
        return self._suites[path]

    def _endpoint(self, t: TargetConfig) -> tuple[str, str, str | None]:
        """Адрес, модель и ключ target'а: явный base_url либо маршрут по бэкендам."""
        if t.base_url:
            api_key = os.environ.get(t.api_key_env) if t.api_key_env else None
            if t.api_key_env and not api_key:
                raise RuntimeError(f"переменная окружения {t.api_key_env} не задана")
            return t.base_url, t.model, api_key
        if not self._backend_cfg:
            cfg, warnings, _ = load_backends(self.cfg.root)
            for w in warnings:
                log.warning("бэкенды: %s", w)
            self._backend_cfg = (cfg,)
        try:
            route = route_backend(self._backend_cfg[0], t.backend, t.model)
        except ValueError as e:
            raise RuntimeError(str(e)) from None
        return route.base_url, route.model, route.api_key

    async def run_audit(self, name: str) -> Report:
        t = self.targets[name]
        async with self.locks[name]:
            self.metrics.last_attempt.labels(name).set_to_current_time()
            ref = self.library.resolve_trusted(t.reference)
            if ref is None:
                raise LookupError(f"доверенный эталон {t.reference!r} не найден в библиотеке")
            rng = random.Random(secrets.randbits(64))
            suite = self.suite(t.suite).subset(t.probe_fraction, rng)
            base_url, model, api_key = self._endpoint(t)
            http = self.http_factory() if self.http_factory else None
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            async with ChatClient(base_url, model, api_key, http=http, own_http=True,
                                  timeout_s=t.timeout_s, extra_body=t.extra_body,
                                  rpm=t.rpm, rate_limit_wait_s=t.rate_limit_wait_s) as client:
                fp = await collect(client, suite, label=f"audit-{name}", concurrency=t.concurrency, rng=rng,
                                   thinking=t.thinking or ref.collection.get("thinking", "as-is"))
            rep = compare(fp, ref, self.cfg.thresholds, rng=np.random.default_rng(secrets.randbits(64)))
            self.metrics.duration.labels(name).observe(loop.time() - t0)
            out = self.reports_dir / name
            fp.save(out / f"{fp.id}.fingerprint.json")
            report_path = out / f"{fp.id}.report.json"
            report_tmp = report_path.with_suffix(report_path.suffix + ".tmp")
            report_tmp.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
            report_tmp.replace(report_path)
            self._prune_reports(out, report_path)
            self._consecutive_failures[name] = (
                self._consecutive_failures[name] + 1 if rep.verdict == "fail" else 0
            )
            self.metrics.observe_report(name, rep, self._consecutive_failures[name])
            self.metrics.last_ts.labels(name).set_to_current_time()
            self.last[name] = {"verdict": rep.verdict, "at": rep.created_at, "report": f"{fp.id}.report.json",
                               "errors": len(fp.errors), "consecutive_failures": self._consecutive_failures[name]}
            log.info("аудит %s: %s", name, rep.verdict)
            return rep

    def _prune_reports(self, directory: Path, current: Path) -> None:
        limit = self.cfg.max_reports_per_target
        if limit is None:
            return
        try:
            if directory.is_symlink() or not directory.resolve().is_relative_to(self.reports_dir):
                return
            pairs = []
            for report in directory.glob("*.report.json"):
                if report == current or not re.fullmatch(r"audit-[A-Za-z0-9_.-]+-\d{8}T\d{6}Z-[0-9a-f]{6}\.report\.json", report.name):
                    continue
                snapshot = report.with_name(report.name.removesuffix(".report.json") + ".fingerprint.json")
                if not (report.is_symlink() or snapshot.is_symlink()) and report.is_file() and snapshot.is_file():
                    pairs.append((report.stat().st_mtime_ns, report, snapshot))
            for _, report, snapshot in sorted(pairs, reverse=True)[limit - 1:]:
                report.unlink(missing_ok=True)
                snapshot.unlink(missing_ok=True)
        except OSError:
            log.exception("Не удалось применить лимит хранения отчётов в %s", directory)

    async def _loop(self, t: TargetConfig) -> None:
        # Первый запуск со случайной задержкой, дальше интервал ± jitter (криптостойкий ГСЧ,
        # чтобы провайдер не мог предсказать момент проверки).
        await asyncio.sleep(self._sr.uniform(0, min(300, t.interval * t.jitter)))
        while True:
            try:
                await self.run_audit(t.name)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.metrics.errors.labels(t.name).inc()
                log.exception("аудит %s завершился ошибкой", t.name)
            await asyncio.sleep(t.interval * self._sr.uniform(1 - t.jitter, 1 + t.jitter))

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._loop(t), name=f"audit-{t.name}") for t in self.cfg.targets]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._proxy_http:
            await self._proxy_http.aclose()

    # --- прокси --------------------------------------------------------
    def proxy_http(self) -> httpx.AsyncClient:
        if self._proxy_http is None:
            self._proxy_http = self.http_factory() if self.http_factory else httpx.AsyncClient(
                timeout=self.cfg.proxy.timeout_s)
        return self._proxy_http

    async def token_counter(self) -> TokenCounter | None:
        """Лениво загружает HF-токенизатор в отдельном потоке.

        AutoTokenizer.from_pretrained может скачивать файлы с хаба — синхронный вызов
        в обработчике блокировал бы весь event loop, включая проксирование.
        """
        if self._token_counter_loaded:
            return self._token_counter
        async with self._token_counter_lock:
            if not self._token_counter_loaded:
                if self.cfg.proxy.hf_tokenizer:
                    try:
                        options = {"local_files_only": True} if self.cfg.proxy.hf_local_files_only else {}
                        self._token_counter = await asyncio.wait_for(
                            asyncio.to_thread(hf_token_counter, self.cfg.proxy.hf_tokenizer, **options),
                            timeout=self.cfg.proxy.hf_load_timeout_s,
                        )
                    except Exception:
                        log.exception("не удалось загрузить токенизатор %s — проверка токенов отключена",
                                      self.cfg.proxy.hf_tokenizer)
                        self._token_counter = None
                self._token_counter_loaded = True
        return self._token_counter

    async def check_tokens(self, body: dict[str, Any], resp: dict[str, Any]) -> None:
        """Сверяет usage.prompt_tokens с локальным chat template. В логи и метрики не пишется
        содержимое запросов — только разница счётчиков."""
        if body.get("tools") or body.get("functions"):
            return  # шаблоны tool-calling у провайдеров различаются слишком сильно
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in msgs):
            return
        pt = (resp.get("usage") or {}).get("prompt_tokens")
        try:
            if not isinstance(pt, int):
                return
            counter = await self.token_counter()
            if counter is None:
                return
            expected = await asyncio.to_thread(counter, msgs) + self.cfg.proxy.template_overhead
        except Exception:
            log.exception("ошибка подсчёта токенов")
            return
        delta = pt - expected
        self.metrics.proxy_delta.observe(delta)
        if delta != 0:
            self.metrics.proxy_mismatch.inc()


# --- приложение -----------------------------------------------------------

def create_app(cfg: ServiceConfig, *, http_factory: Callable[[], httpx.AsyncClient] | None = None,
               token_counter: TokenCounter | None = None, start_scheduler: bool = True) -> FastAPI:
    state = ServiceState(cfg, http_factory=http_factory, token_counter=token_counter)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_scheduler:
            state.start()
        yield
        await state.stop()

    app = FastAPI(title="backend-fingerprint", version=__version__, lifespan=lifespan)
    app.state.svc = state

    def bearer(request: Request) -> str:
        h = request.headers.get("authorization", "")
        return h[7:].strip() if h.lower().startswith("bearer ") else ""

    def require_admin(request: Request) -> None:
        env = cfg.admin_token_env
        expected = os.environ.get(env) if env else None
        if not expected:
            raise HTTPException(403, "admin API отключён (admin_token_env не задан)")
        if not hmac.compare_digest(bearer(request).encode(), expected.encode()):
            raise HTTPException(401, "неверный токен")

    def target_or_404(name: str) -> TargetConfig:
        if name not in state.targets:
            raise HTTPException(404, "неизвестный target")
        return state.targets[name]

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "library": len(state.library), "targets": len(state.targets)}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(state.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/targets")
    async def targets() -> list[dict[str, Any]]:
        return [{"name": t.name, "model": t.model, "reference": t.reference, "interval_s": t.interval,
                 "last": state.last.get(t.name)} for t in cfg.targets]

    @app.get("/api/library")
    async def library() -> list[dict[str, Any]]:
        return [{"id": f.id, "label": f.label, "trusted": f.trusted, "created_at": f.created_at,
                 "model": f.endpoint.model} for f in state.library.items.values()]

    @app.post("/api/library/reload", dependencies=[Depends(require_admin)])
    async def library_reload() -> dict[str, Any]:
        state.library = Library.load_dir(state.library_dir)
        return {"library": len(state.library)}

    @app.post("/api/audits/{name}", dependencies=[Depends(require_admin)])
    async def audit_now(name: str) -> JSONResponse:
        target_or_404(name)
        try:
            rep = await state.run_audit(name)
        except LookupError as e:
            raise HTTPException(409, str(e)) from None
        return JSONResponse(json.loads(rep.model_dump_json()))

    @app.get("/api/reports/{name}")
    async def reports(name: str) -> list[str]:
        target_or_404(name)
        d = state.reports_dir / name
        if not d.is_dir():
            return []
        return sorted((p.name for p in d.glob("*.report.json")), reverse=True)[:100]

    @app.get("/api/reports/{name}/{file}")
    async def report_file(name: str, file: str) -> Response:
        target_or_404(name)
        if not FILE_RE.match(file):
            raise HTTPException(400, "некорректное имя файла")
        p = (state.reports_dir / name / file).resolve()
        if not p.is_relative_to(state.reports_dir) or not p.is_file():
            raise HTTPException(404, "нет такого отчёта")
        return Response(p.read_bytes(), media_type="application/json")

    # --- прокси ------------------------------------------------------------
    async def relay_stream(up: httpx.Response, body: dict[str, Any],
                           extractor: SSEUsageExtractor | None) -> AsyncIterator[bytes]:
        try:
            async for chunk in up.aiter_bytes():
                if extractor is not None:
                    extractor.feed(chunk)
                yield chunk
        finally:
            await up.aclose()
            if extractor is not None:
                extractor.close()
            if extractor is not None and extractor.usage is not None:
                try:
                    await state.check_tokens(body, {"usage": extractor.usage})
                except Exception:
                    log.exception("ошибка проверки usage в streaming-ответе")

    @app.post("/v1/chat/completions")
    async def proxy_chat(request: Request) -> Response:
        pc = cfg.proxy
        if not pc.enabled:
            raise HTTPException(404, "прокси выключен")
        raw = await request.body()
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            raise HTTPException(400, "тело должно быть JSON-объектом") from None

        fwd = {k: v for k, v in request.headers.items() if k.lower() in ("content-type", "accept", "authorization")}
        if pc.upstream_api_key_env:
            expected = os.environ.get(pc.client_token_env or "", "")
            if not expected or not hmac.compare_digest(bearer(request).encode(), expected.encode()):
                raise HTTPException(401, "неверный токен клиента")
            key = os.environ.get(pc.upstream_api_key_env, "")
            if not key:
                raise HTTPException(503, "ключ провайдера не настроен")
            fwd["authorization"] = f"Bearer {key}"

        url = pc.upstream_base_url.rstrip("/") + "/chat/completions"
        http = state.proxy_http()
        stream = bool(body.get("stream"))
        state.metrics.proxy_requests.labels(str(stream).lower()).inc()
        try:
            if stream:
                req = http.build_request("POST", url, content=raw, headers=fwd, timeout=pc.timeout_s)
                up = await http.send(req, stream=True)
                headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS}
                extractor = (
                    SSEUsageExtractor() if up.status_code == 200 and state._sr.random() < pc.sample_rate else None
                )
                return StreamingResponse(relay_stream(up, body, extractor), status_code=up.status_code, headers=headers)
            up = await http.post(url, content=raw, headers=fwd, timeout=pc.timeout_s)
        except httpx.TransportError as e:
            raise HTTPException(502, f"upstream недоступен: {type(e).__name__}") from None

        headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS}
        task = None
        if up.status_code == 200 and state._sr.random() < pc.sample_rate:
            try:
                data = up.json()
                task = BackgroundTask(state.check_tokens, body, data)
            except ValueError:
                pass
        return Response(up.content, status_code=up.status_code, headers=headers, background=task)

    return app
