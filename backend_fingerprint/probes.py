"""Описание набора проб (suite) и его загрузка из YAML.

Каждая проба получает хеш, в который входят её текст, параметры секции и
системный промпт. Сравнение отпечатков идёт только по пробам с совпадающим
хешем: так не получится случайно сравнить ответы при разной температуре
или с разным системным промптом.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ID_PATTERN = r"^[A-Za-z0-9_.\-]+$"


class TokProbe(BaseModel):
    id: str = Field(pattern=ID_PATTERN)
    text: str


class PromptProbe(BaseModel):
    id: str = Field(pattern=ID_PATTERN)
    prompt: str


class TemplateProbe(BaseModel):
    """Структурная проба: по числу токенов видно, как шаблон чата оборачивает сообщения."""
    id: str = Field(pattern=ID_PATTERN)
    messages: list[dict[str, Any]] = Field(min_length=1)
    tools: list[dict[str, Any]] | None = None


class NumberProbe(PromptProbe):
    """Просьба назвать count «случайных» чисел от 1 до 355."""
    count: int = Field(ge=100, le=400)

    @model_validator(mode="after")
    def _count_in_prompt(self) -> "NumberProbe":
        if str(self.count) not in self.prompt:
            raise ValueError(f"в промпте {self.id} нет числа {self.count}")
        return self


def _unique(probes: list[Any]) -> list[Any]:
    ids = [p.id for p in probes]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"повторяющиеся id проб: {sorted(dup)}")
    return probes


class TokenizerSection(BaseModel):
    baseline: str = "a"
    probes: list[TokProbe]

    @field_validator("probes")
    @classmethod
    def _check_unique(cls, v: list[Any]) -> list[Any]:
        return _unique(v)


class TemplateSection(BaseModel):
    probes: list[TemplateProbe]

    @field_validator("probes")
    @classmethod
    def _check_unique(cls, v: list[Any]) -> list[Any]:
        return _unique(v)


class LogprobSection(BaseModel):
    top_k: int = Field(20, ge=1, le=20)
    repeats: int = Field(3, ge=1, le=10)
    probes: list[PromptProbe]

    @field_validator("probes")
    @classmethod
    def _check_unique(cls, v: list[Any]) -> list[Any]:
        return _unique(v)


class SamplingSection(BaseModel):
    n: int = Field(32, ge=2, le=512)
    temperature: float = Field(1.0, gt=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(24, ge=1, le=512)
    use_n_param: bool = False  # не все провайдеры поддерживают n>1
    probes: list[PromptProbe]

    @field_validator("probes")
    @classmethod
    def _check_unique(cls, v: list[Any]) -> list[Any]:
        return _unique(v)


class NumbersSection(BaseModel):
    temperature: float = Field(1.0, gt=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(2048, ge=512, le=8192)
    probes: list[NumberProbe]

    @field_validator("probes")
    @classmethod
    def _check_unique(cls, v: list[Any]) -> list[Any]:
        return _unique(v)


class BehaviorSection(BaseModel):
    repeats: int = Field(1, ge=1, le=5)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(256, ge=1, le=4096)
    probes: list[PromptProbe]

    @field_validator("probes")
    @classmethod
    def _check_unique(cls, v: list[Any]) -> list[Any]:
        return _unique(v)


class DiagnosticProbe(PromptProbe):
    expected: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _allowed(cls, params: dict[str, Any]) -> dict[str, Any]:
        if set(params) - {"tools", "tool_choice", "response_format"}:
            raise ValueError("допустимы только tools, tool_choice и response_format")
        return params


class DiagnosticSection(BehaviorSection):
    max_tokens: int = Field(64, ge=1, le=4096)
    probes: list[DiagnosticProbe]


DIAGNOSTIC_SECTIONS = {"knowledge": "kn", "error_signatures": "es", "capabilities": "cap"}


class LatencySection(BaseModel):
    runs: int = Field(5, ge=1, le=50)
    prompt: str
    max_tokens: int = Field(200, ge=8, le=4096)


class AgentSection(BaseModel):
    """Сценарии с инструментами; сами сценарии заданы в agent.py."""
    repeats: int = Field(3, ge=1, le=10)
    max_steps: int = Field(6, ge=2, le=20)
    max_tokens: int = Field(512, ge=64, le=4096)


class Suite(BaseModel):
    name: str
    version: int = 1
    # Подставьте системный промпт своего агента, чтобы пробы были неотличимы от боевого трафика.
    system_prompt: str | None = None
    tokenizer: TokenizerSection | None = None
    template: TemplateSection | None = None
    logprobs: LogprobSection | None = None
    sampling: SamplingSection | None = None
    numbers: NumbersSection | None = None
    behavior: BehaviorSection | None = None
    latency: LatencySection | None = None
    knowledge: DiagnosticSection | None = None
    error_signatures: DiagnosticSection | None = None
    capabilities: DiagnosticSection | None = None
    agent: AgentSection | None = None

    @model_validator(mode="after")
    def _non_empty(self) -> "Suite":
        if not any((self.tokenizer, self.template, self.logprobs, self.sampling, self.numbers, self.behavior, self.latency, self.knowledge, self.error_signatures, self.capabilities, self.agent)):
            raise ValueError("suite не содержит ни одной секции")
        return self

    # --- сообщения -------------------------------------------------------
    def messages(self, content: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": content})
        return msgs

    # --- хеши ------------------------------------------------------------
    def _hash(self, kind: str, content: str, section: dict[str, Any]) -> str:
        payload = json.dumps(
            {"kind": kind, "content": content, "section": section, "system": self.system_prompt},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def probe_hashes(self) -> dict[str, str]:
        """Ключ — '<kind>:<id>'. kind: base, tok, tpl, lp, smp, num, beh."""
        out: dict[str, str] = {}
        if self.tokenizer:
            out["base:baseline"] = self._hash("base", self.tokenizer.baseline, {})
            for p in self.tokenizer.probes:
                out[f"tok:{p.id}"] = self._hash("tok", p.text, {})
        if self.template:
            for p in self.template.probes:
                # Системный промпт набора в эти пробы не добавляется: они сами задают все сообщения.
                payload = json.dumps(p.model_dump(include={"messages", "tools"}), sort_keys=True, ensure_ascii=False)
                out[f"tpl:{p.id}"] = hashlib.sha256(f"tpl|{payload}".encode()).hexdigest()[:16]
        if self.logprobs:
            sec = {"top_k": self.logprobs.top_k}
            for p in self.logprobs.probes:
                out[f"lp:{p.id}"] = self._hash("lp", p.prompt, sec)
        if self.sampling:
            sec = self.sampling.model_dump(include={"temperature", "top_p", "max_tokens"})
            for p in self.sampling.probes:
                out[f"smp:{p.id}"] = self._hash("smp", p.prompt, sec)
        if self.numbers:
            sec = self.numbers.model_dump(include={"temperature", "top_p", "max_tokens"})
            for p in self.numbers.probes:
                out[f"num:{p.id}"] = self._hash("num", p.prompt, {**sec, "count": p.count})
        if self.behavior:
            sec = self.behavior.model_dump(include={"temperature", "max_tokens"})
            for p in self.behavior.probes:
                out[f"beh:{p.id}"] = self._hash("beh", p.prompt, sec)
        for name, kind in DIAGNOSTIC_SECTIONS.items():
            section = getattr(self, name)
            if section:
                params = section.model_dump(include={"temperature", "max_tokens"})
                for p in section.probes:
                    out[f"{kind}:{p.id}"] = self._hash(kind, p.prompt, {**params, **p.params, "expected": p.expected})
        if self.latency:
            out["lat:latency"] = self._hash("lat", self.latency.prompt, {"max_tokens": self.latency.max_tokens})
        return out

    def sha256(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    # --- случайное подмножество -----------------------------------------
    def subset(self, fraction: float, rng: random.Random, min_per_section: int = 3) -> "Suite":
        """Случайная выборка проб: каждый аудит выглядит по-разному, что мешает
        адаптивному провайдеру распознать проверку по фиксированному набору запросов.
        Малые секции (до min_per_section проб включительно) сохраняются целиком, как и numbers:
        у двух случайных выборок было бы слишком мало общих промптов."""
        if not 0.0 < fraction <= 1.0:
            raise ValueError("fraction должна быть в диапазоне (0, 1]")
        if fraction == 1.0:
            return self.model_copy(deep=True)

        def pick(items: list[Any]) -> list[Any]:
            k = min(len(items), max(min_per_section, round(len(items) * fraction)))
            return rng.sample(items, k)

        s = self.model_copy(deep=True)
        if s.tokenizer:
            s.tokenizer.probes = pick(s.tokenizer.probes)
        if s.logprobs:
            s.logprobs.probes = pick(s.logprobs.probes)
        if s.sampling:
            s.sampling.probes = pick(s.sampling.probes)
        if s.behavior:
            s.behavior.probes = pick(s.behavior.probes)
        for name in DIAGNOSTIC_SECTIONS:
            section = getattr(s, name)
            if section:
                section.probes = pick(section.probes)
        return s


def bound_hash(probe_hash: str, context_sha256: str) -> str:
    """Хеш пробы, привязанный к непустому контексту запроса."""
    return hashlib.sha256(json.dumps(
        {"probe_hash": probe_hash, "request_context": context_sha256}, sort_keys=True
    ).encode()).hexdigest()[:16]


def package_dir() -> Path:
    """Каталог пакета; в сборке PyInstaller (onefile) данные распакованы в sys._MEIPASS."""
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) / "backend_fingerprint" if base else Path(__file__).parent


BUILTIN_SUITES_DIR = package_dir() / "suites"
DEFAULT_SUITE_PATH = BUILTIN_SUITES_DIR / "default.yaml"


def builtin_suites() -> list[str]:
    return sorted(p.stem for p in BUILTIN_SUITES_DIR.glob("*.yaml"))


def resolve_suite_path(ref: str | Path, base_dir: Path | None = None) -> Path:
    """Путь к suite: существующий файл (относительно base_dir или cwd) либо имя встроенного набора."""
    p = Path(ref)
    candidates = [p] if p.is_absolute() else ([base_dir / p] if base_dir else []) + [p]
    for c in candidates:
        if c.is_file():
            return c
    if p.suffix == "" and p.name == str(ref) and (BUILTIN_SUITES_DIR / f"{p.name}.yaml").is_file():
        return BUILTIN_SUITES_DIR / f"{p.name}.yaml"
    raise FileNotFoundError(f"suite {str(ref)!r} не найден (встроенные: {', '.join(builtin_suites())})")


def load_suite(path: str | Path, base_dir: Path | None = None) -> Suite:
    data = yaml.safe_load(resolve_suite_path(path, base_dir).read_text(encoding="utf-8"))
    return Suite.model_validate(data)
