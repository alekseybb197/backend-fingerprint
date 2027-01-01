"""Формат отпечатка модели и библиотека эталонов."""
from __future__ import annotations

import logging
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

SCHEMA_VERSION = 2
# Отметка в collection: сборщик сам отделил потерянные ответы от пустых по решению модели.
BLANK_POLICY = "finish_reason"
SUPPORTED_SCHEMA_VERSIONS = {1, 2}
log = logging.getLogger(__name__)


Stamp = tuple[int, int, int] | tuple[()]


def file_stamp(path: str | Path) -> Stamp:
    """Отметка файла: по ней видно, что его заменили. Пустая — файла нет."""
    try:
        s = os.stat(path)
    except OSError:
        return ()
    return s.st_ino, s.st_size, s.st_mtime_ns


def _unchanged(path: Path, before: Stamp, tmp: Path) -> bool:
    """Можно ли писать в path. Имя нового файла занимается сразу: проверку и запись второй процесс мог бы разделить."""
    if before:
        return file_stamp(path) in (before, ())
    try:
        os.link(tmp, path)
    except FileExistsError:
        return False
    except OSError:  # файловая система без жёстких ссылок
        return not path.exists()
    return True


class EndpointInfo(BaseModel):
    base_url: str  # уже очищен от секретов (sanitize_url)
    model: str


class LatencyStats(BaseModel):
    tps_source: str | None = None  # у старых снимков источник не подтверждён
    ttft_ms: list[float] = Field(default_factory=list)
    tps: list[float] = Field(default_factory=list)
    total_ms: list[float] = Field(default_factory=list)


class Fingerprint(BaseModel):
    # Первым в файле: сводка для человека, см. summary.py. Для сравнения не используется.
    summary: dict[str, Any] = Field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    id: str
    label: str  # например "qwen2.5-coder-32b-instruct@bf16"
    canonical_model: str = ""  # заданное при сборе или связью; пусто — выводится из имени у провайдера
    trusted: bool = False  # True — эталон, снятый с доверенного источника
    created_at: str
    endpoint: EndpointInfo
    suite_name: str
    suite_sha256: str
    probe_hashes: dict[str, str]
    capabilities: dict[str, bool] = Field(default_factory=dict)
    # Контекст влияет на ответы, но сам (включая возможные секреты) не сохраняется.
    context_sha256: str = ""
    collection: dict[str, Any] = Field(default_factory=dict)
    # Сколько уникальных проб планировалось собрать в этом снимке после subset.
    planned_probes: dict[str, int] = Field(default_factory=dict)
    # Недоверенные метаданные endpoint: полезны для диагностики, не для доказательства.
    observed_models: dict[str, int] = Field(default_factory=dict)
    observed_system_fingerprints: dict[str, int] = Field(default_factory=dict)

    tokenizer_baseline: int | None = None
    tokenizer_deltas: dict[str, int] = Field(default_factory=dict)
    # Токены структурной пробы минус baseline или "error", если сервер отверг сообщения.
    template: dict[str, int | str] = Field(default_factory=dict)
    logprobs: dict[str, list[dict[str, float]]] = Field(default_factory=dict)
    samples: dict[str, list[str]] = Field(default_factory=dict)
    behavior: dict[str, list[str]] = Field(default_factory=dict)
    diagnostics: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    # Числовая проба: проба → названные моделью числа (ADR-0013).
    numbers: dict[str, list[int]] = Field(default_factory=dict)
    # Режим (native, react_text) → сценарий → прогоны. В сравнении моделей не участвует.
    agent: dict[str, dict[str, list[dict[str, Any]]]] = Field(default_factory=dict)
    latency: LatencyStats = Field(default_factory=LatencyStats)
    errors: list[str] = Field(default_factory=list)
    # Служебные заметки сбора (например, «провайдер не поддерживает logprobs»).
    # В отличие от errors, не означают потерю запланированных данных.
    notices: list[str] = Field(default_factory=list)

    def number_answer(self, probe: str) -> Any:
        """Ответ на числовую пробу; у сводного отпечатка (reference.py) — ответы всех прогонов с весами."""
        return self.numbers[probe]

    def drop_blank_texts(self) -> int:
        """Убирает пустые ответы из старых снимков: finish_reason там не сохранён,
        поэтому отличить потерю от осмысленно пустого ответа нельзя."""
        if self.collection.get("blank_policy") == BLANK_POLICY:
            return 0
        dropped = 0
        for section in (self.samples, self.behavior):
            for pid in list(section):
                kept = [t for t in section[pid] if t.strip()]
                dropped += len(section[pid]) - len(kept)
                if kept:
                    section[pid] = kept
                else:
                    del section[pid]
        return dropped

    def drop_zero_usage(self) -> list[str]:
        """Убирает пробы старых снимков, где провайдер сообщил prompt_tokens=0: это не число токенов."""
        zero = [k for k, v in self.tokenizer_deltas.items() if v == -(self.tokenizer_baseline or 0)]
        for pid in zero:
            del self.tokenizer_deltas[pid]
            self.probe_hashes.pop(f"tok:{pid}", None)
        return zero

    def to_bytes(self) -> bytes:
        """Содержимое файла снимка; его же хранит журнал."""
        return self.model_dump_json(indent=2).encode()

    def save(self, path: str | Path, *, before: Stamp | None = None) -> Path:
        """Записывает снимок целиком или никак и возвращает путь.

        before — состояние файла до сбора (file_stamp). Если за это время файл записал другой процесс, его результат не
        затирается: снимок сохраняется рядом, с id в имени.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Имя своё у каждой записи: общий временный файл два процесса перемешали бы.
        tmp = p.with_name(f".{p.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")
        try:
            tmp.write_bytes(self.to_bytes())
            if before is not None and not _unchanged(p, before, tmp):
                p = p.with_name(f"{p.stem}-{self.id}{p.suffix}")
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Fingerprint":
        return cls.parse(Path(path).read_bytes(), str(path))

    @classmethod
    def parse(cls, data: bytes, path: str) -> "Fingerprint":
        """Отпечаток из содержимого файла; path нужен только для сообщений об ошибках."""
        fp = cls.model_validate_json(data)
        if fp.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"{path}: schema_version {fp.schema_version}, поддерживаются {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )
        if dropped := fp.drop_blank_texts():
            fp.notices.append(f"при загрузке отброшено пустых ответов: {dropped}")
        if zero := fp.drop_zero_usage():
            fp.collection.setdefault("usage_zero", zero)
            fp.notices.append(f"при загрузке отброшены пробы с prompt_tokens=0: {', '.join(zero)}")
        return fp


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "-", text).strip("-")


def default_label(provider: str, model: str) -> str:
    """Метка «провайдер-модель»: общая для повторных прогонов, время добавляется только в id и имя файла."""
    return f"{_slug(re.sub(r'^https?://|/v1/?$', '', provider))}-{_slug(model)}"[:120]


def new_fingerprint_id(label: str) -> str:
    slug = _slug(label)[:60] or "fp"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{slug}-{ts}-{secrets.token_hex(3)}"


def short_id(run_id: str) -> str:
    """Короткий хвост id для показа и ввода. У id, составленных иначе, — весь id."""
    tail = run_id.rsplit("-", 1)[-1]
    return tail if re.fullmatch(r"[0-9a-f]{6}", tail) else run_id


def model_key(name: str) -> str:
    """Имя модели без префикса поставщика: шлюзы отдают то «qwen/qwen3.8-flash», то «qwen3.8-flash»."""
    return name.rsplit("/", 1)[-1].casefold()


# Суффиксы сборки: формат и точность весов, режим маршрутизации шлюза. Версия, размер и «instruct» сюда не входят.
_QUANT = (r"i?q\d+(?:_[a-z0-9]+)*|(?:bf|fp|int|nf|w)\d+(?:a\d+)?|\d+[-_]?bit|gguf|ggml|awq|gptq|mlx|exl[23]|bnb|"
          r"nvfp4|mxfp[48]|ud|imatrix|i1|dynamic|safetensors")
_BUILD_SUFFIX = re.compile(rf"[-_.@:]({_QUANT})$")
_ROUTE_SUFFIX = re.compile(r":(free|nitro|floor|extended|beta|latest|exacto)$")


def canonical_model(name: str) -> tuple[str, str]:
    """Каноническое имя модели и сборка: «qwen/Qwen3.8-Flash-IQ3_XXS.gguf» → («qwen3.8-flash», «iq3_xxs-gguf»).

    Убираются поставщик, формат, квантизация и режим шлюза. Разные версии, даты и размеры остаются разными
    моделями; если одна модель названа по-разному, имена связывает команда models link.
    """
    key = model_key(name.strip())
    while m := _ROUTE_SUFFIX.search(key):
        key = key[:m.start()]
    build: list[str] = []
    while (m := _BUILD_SUFFIX.search(key)) and m.start():
        build.insert(0, m[1])
        key = key[:m.start()]
    return key, "-".join(build)


def build_alias(alias: str, variant: str) -> str:
    """Имя у провайдера вместе со сборкой, если само имя её не называет: «default [q4_k_m]»."""
    return alias if not variant or canonical_model(alias)[1] == variant else f"{alias} [{variant}]"


def check_canonical(name: str) -> str:
    """Имя, заданное человеком: сборка остаётся в записи, а пустое или непечатное отвергается до сбора."""
    name = name.strip()
    if not name or not name.isprintable() or len(name) > 120 or not canonical_model(name)[0]:
        raise ValueError("каноническое имя: 1–120 печатных символов, например qwen3.8-27b")
    return name


class Library:
    """Отпечатки из каталога (*.json) или из SQLite-журнала."""

    def __init__(self, items: dict[str, Fingerprint] | None = None):
        self.items: dict[str, Fingerprint] = items or {}

    @classmethod
    def load_dir(cls, path: str | Path) -> "Library":
        items: dict[str, Fingerprint] = {}
        d = Path(path)
        if d.is_file():
            from backend_fingerprint.storage import read_fingerprints  # storage сам импортирует этот модуль
            return cls({fp.id: fp for fp in read_fingerprints(d)})
        if d.is_dir():
            for f in sorted(d.glob("*.json")):
                try:
                    fp = Fingerprint.load(f)
                except Exception as e:  # битый файл не должен ронять сервис
                    log.warning("пропускаю %s: %s", f, e)
                    continue
                items[fp.id] = fp
        return cls(items)

    def resolve(self, ref: str) -> Fingerprint | None:
        """Точный id или последний доверенный отпечаток с таким label."""
        if ref in self.items:
            return self.items[ref]
        cands = [fp for fp in self.items.values() if fp.label == ref and fp.trusted]
        return max(cands, key=lambda f: f.created_at) if cands else None

    def resolve_trusted(self, ref: str) -> Fingerprint | None:
        """Точный доверенный id или последний доверенный снимок с заданной меткой."""
        fp = self.resolve(ref)
        return fp if fp is not None and fp.trusted else None

    def find(self, ref: str) -> Fingerprint | None:
        """Точный id или самый свежий отпечаток с таким label (независимо от trusted)."""
        if ref in self.items:
            return self.items[ref]
        cands = [fp for fp in self.items.values() if fp.label == ref]
        return max(cands, key=lambda f: f.created_at) if cands else None

    def latest_per_label(self) -> list[Fingerprint]:
        best: dict[str, Fingerprint] = {}
        for fp in self.items.values():
            if fp.label not in best or fp.created_at > best[fp.label].created_at:
                best[fp.label] = fp
        return sorted(best.values(), key=lambda f: f.label)

    def __len__(self) -> int:
        return len(self.items)
