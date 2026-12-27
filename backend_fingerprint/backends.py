"""Подключение к LLM-бэкендам в формате backend-adapter и корень настроек.

Формат YAML совместим с `ADAPTER_BACKEND_CONFIG` из backend-adapter:

    backend:
      - name: home
        base: "http://127.0.0.1:8002"
        key: ADAPTER_HOME_KEY     # имя переменной окружения либо прямой токен

Корень настроек (`--root`) устроен как домашняя папка адаптера: `adapter.yaml`
с конфигурацией бэкендов и `adapter.env` с переменными окружения. Без явного
`--root` корень ищется в порядке: текущая папка (если в ней есть `adapter.env`
или `adapter.yaml`), затем `~/.ba`. Подстановка из `adapter.env` — через
`os.environ.setdefault`: явное окружение всегда сильнее файла.
"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import yaml

NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_ROOT = Path("~/.ba")
BACKEND_FILENAME = "adapter.yaml"
ENV_FILENAME = "adapter.env"
ROOT_ENV = "BACKEND_FINGERPRINT_ROOT"
LIBRARY_DIRNAME = "fingerprints"


@dataclass
class Backend:
    name: str
    base: str          # базовый URL бэкенда без /v1/
    key: str | None    # раскрытый Bearer-токен (или None)
    key_ref: str | None = None  # исходное поле key из YAML (имя env-переменной или литерал)


@dataclass
class BackendConfig:
    backends: list[Backend] = field(default_factory=list)
    path: Path | None = None

    def by_name(self, name: str) -> Backend | None:
        for b in self.backends:
            if b.name == name:
                return b
        return None


def resolve_key(raw: Any, env: Mapping[str, str] | None = None) -> tuple[str | None, str | None]:
    """Поле `key`: имя переменной окружения (если задана) либо прямой токен.

    Возвращает (раскрытое значение, исходная ссылка). Если raw похоже на имя
    переменной окружения, но переменная не задана, считается, что это прямой
    токен — принцип адаптера «сначала подставляется значение переменной».
    """
    if raw is None:
        return None, None
    value = str(raw).strip()
    if not value:
        return None, None
    source = os.environ if env is None else env
    if ENV_KEY_RE.match(value):
        env_value = source.get(value)
        if env_value is not None:
            return env_value, value
    return value, value


def parse_backend_yaml(data: Any, env: Mapping[str, str] | None = None) -> tuple[list[Backend], list[str]]:
    """Разбирает YAML со структурой `backend:`. Битые записи пропускаются с предупреждением."""
    warnings: list[str] = []
    if not isinstance(data, dict):
        return [], ["конфиг бэкендов: ожидается YAML-объект с ключом backend"]
    raw = data.get("backend")
    if not isinstance(raw, list):
        return [], ["конфиг бэкендов: отсутствует список backend"]
    backends: list[Backend] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            warnings.append(f"backend[{i}]: запись не объект — пропущена")
            continue
        name = item.get("name")
        base = item.get("base")
        if not isinstance(name, str) or not NAME_RE.match(name) or name in seen:
            warnings.append(f"backend[{i}]: неверное или повторяющееся имя {name!r} — запись пропущена")
            continue
        if not isinstance(base, str) or urlsplit(base).scheme not in ("http", "https") or not urlsplit(base).netloc:
            warnings.append(f"backend[{i}] ({name}): base должен быть http(s)-адресом — запись пропущена")
            continue
        key_value, key_ref = resolve_key(item.get("key"), env)
        seen.add(name)
        backends.append(Backend(name=name, base=base.rstrip("/"), key=key_value, key_ref=key_ref))
    return backends, warnings


def load_backend_yaml(path: str | Path, env: Mapping[str, str] | None = None) -> tuple[BackendConfig, list[str]]:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    backends, warnings = parse_backend_yaml(data, env)
    return BackendConfig(backends=backends, path=p), warnings


def load_backend_config_file(path: str | Path) -> tuple[BackendConfig, list[str]]:
    """Удобная загрузка YAML-конфига без корня (например, в сервисе)."""
    try:
        return load_backend_yaml(path)
    except Exception as e:
        return BackendConfig(path=Path(path)), [f"{path}: {type(e).__name__}: {e}"]


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Читает простой файл `KEY=value` (поддерживает `export`, кавычки, комментарии)."""
    result: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].strip()
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if not ENV_KEY_RE.match(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            # необрамлённое значение может содержать комментарий: «value  # comment»
            try:
                parts = shlex.split(value, comments=True)
                value = parts[0] if parts else ""
            except ValueError:
                value = value.split("#", 1)[0].strip()
        result[key] = value
    return result


def apply_env_defaults(root: Path, env: dict[str, str] | None = None) -> list[str]:
    """Подставляет переменные окружения по умолчанию (setdefault), не перетирая явные."""
    env_path = root / ENV_FILENAME
    if env is None:
        if not env_path.is_file():
            return []
        try:
            env = parse_env_file(env_path)
        except OSError:
            return []
    applied: list[str] = []
    for key, value in env.items():
        if key not in os.environ:
            os.environ[key] = value
            applied.append(key)
    # адаптер задаёт корень данных сам, если его нет в окружении
    if "ADAPTER_DATA_ROOT" not in os.environ:
        os.environ["ADAPTER_DATA_ROOT"] = str(root)
    if "ADAPTER_BACKEND_CONFIG" not in os.environ and (root / BACKEND_FILENAME).is_file():
        os.environ["ADAPTER_BACKEND_CONFIG"] = str(root / BACKEND_FILENAME)
    return applied


def root_from_env() -> str | None:
    return os.environ.get(ROOT_ENV) or None


def find_root(explicit: str | Path | None = None) -> Path | None:
    """Поиск корня настроек.

    Порядок: (1) явный `--root` (или `$BACKEND_FINGERPRINT_ROOT`); (2) текущая
    папка, если в ней есть `adapter.env` или `adapter.yaml`; (3) `~/.ba` по тому
    же признаку. Если корень не найден, возвращается None. Явный `--root`
    используется даже при отсутствии файлов.
    """
    explicit = explicit if explicit is not None else root_from_env()
    if explicit:
        return Path(explicit).expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / ENV_FILENAME).is_file() or (cwd / BACKEND_FILENAME).is_file():
        return cwd.resolve()
    home = DEFAULT_ROOT.expanduser()
    if (home / ENV_FILENAME).is_file() or (home / BACKEND_FILENAME).is_file():
        return home.resolve()
    return None


def default_library_dir(root: str | Path | None = None) -> Path:
    """Каталог библиотеки отпечатков: `<корень настроек>/fingerprints`.

    Корень ищется как обычно (`--root`, env, cwd, `~/.ba`). Если корень не найден
    (нет ни `adapter.yaml`, ни `adapter.env`), используется домашняя папка `~/.ba`:
    библиотека живёт вместе с настройками бэкендов, а не в дереве проекта.
    """
    found = find_root(root)
    if found is None:
        found = DEFAULT_ROOT.expanduser().resolve()
    return found / LIBRARY_DIRNAME


def backend_config_path(root: Path) -> Path:
    """Путь к конфигу бэкендов: ADAPTER_BACKEND_CONFIG (явный/из env) либо <root>/adapter.yaml."""
    env_path = os.environ.get("ADAPTER_BACKEND_CONFIG")
    if env_path:
        p = Path(env_path).expanduser()
        if not p.is_absolute():
            p = root / p
        if p.is_file():
            return p
    return root / BACKEND_FILENAME


def load_backends(root: str | Path | None = None) -> tuple[BackendConfig, list[str], Path | None]:
    """Загружает конфиг бэкендов из корня настроек.

    Применяет `adapter.env` через setdefault (явное окружение сильнее файла),
    затем читает конфиг по `ADAPTER_BACKEND_CONFIG` или `<root>/adapter.yaml`.
    Если корень не найден или файл конфига отсутствует — возвращает пустой конфиг.
    """
    found = find_root(root)
    if found is None:
        # корня нет — но конфиг может быть задан явной переменной окружения
        env_path = os.environ.get("ADAPTER_BACKEND_CONFIG")
        if env_path and Path(env_path).expanduser().is_file():
            cfg, warnings = load_backend_yaml(Path(env_path).expanduser())
            return cfg, warnings, None
        return BackendConfig(), [], None
    if found.exists() and not found.is_dir():
        return BackendConfig(), [f"корень настроек не каталог: {found}"], found
    apply_env_defaults(found)
    cfg_path = backend_config_path(found)
    if not cfg_path.is_file():
        return BackendConfig(path=cfg_path), [f"конфиг бэкендов не найден: {cfg_path}"], found
    try:
        cfg, warnings = load_backend_yaml(cfg_path)
    except Exception as e:  # битый YAML — работаем дальше, как в адаптере
        return BackendConfig(path=cfg_path), [f"{cfg_path}: {type(e).__name__}: {e}"], found
    return cfg, warnings, found


@dataclass
class Route:
    backend: Backend
    model: str          # модель без префикса бэкенда
    base_url: str       # базовый URL с /v1 для ChatClient
    api_key: str | None
    prefixed: bool = False


def route_model(cfg: BackendConfig, model: str) -> Route:
    """Маршрутизация модели по бэкендам.

    1. Модель с префиксом `<name>.` уходит на этот бэкенд, префикс обрезается.
    2. Без префикса: если бэкенд один — он; если несколько — первый (fallback).
    """
    if not cfg.backends:
        raise ValueError("не задано ни одного бэкенда (проверьте корень настроек и adapter.yaml)")
    for b in cfg.backends:
        prefix = f"{b.name}."
        if model.startswith(prefix) and len(model) > len(prefix):
            return Route(backend=b, model=model[len(prefix):], base_url=api_base(b.base),
                         api_key=b.key, prefixed=True)
    b = cfg.backends[0]
    return Route(backend=b, model=model, base_url=api_base(b.base), api_key=b.key, prefixed=False)


def route_backend(cfg: BackendConfig, backend_name: str | None, model: str) -> Route:
    """Маршрут к явно указанному бэкенду либо через общую маршрутизацию по префиксу."""
    if backend_name:
        b = cfg.by_name(backend_name)
        if b is None:
            raise ValueError(f"бэкенд {backend_name!r} не найден (есть: {', '.join(x.name for x in cfg.backends) or '—'})")
        return Route(backend=b, model=model, base_url=api_base(b.base), api_key=b.key, prefixed=False)
    return route_model(cfg, model)


def api_base(base: str) -> str:
    """URL бэкенда без /v1 (как в адаптере) → URL для OpenAI-клиента с /v1."""
    base = base.rstrip("/")
    if base.endswith("/v1"):
        return base
    return base + "/v1"


@dataclass
class CheckResult:
    root: Path
    backends: BackendConfig
    errors: list[str]
    warnings: list[str]


def diagnose(root: str | Path | None = None) -> CheckResult:
    """Офлайн-проверка корня настроек: файлы дома и живое окружение, без сетевых запросов.

    Без явного `--root` проверяется `~/.ba` (автопоиск не используется, как и у
    `backend-adapter --check`). Битые записи конфига — предупреждения (принцип
    «битый файл — работаем дальше»); ошибками считаются отсутствие корня/конфига,
    неверный YAML и корень-файл.
    """
    explicit = root if root is not None else root_from_env()
    target = Path(explicit).expanduser().resolve() if explicit else DEFAULT_ROOT.expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []
    if target.exists() and not target.is_dir():
        return CheckResult(target, BackendConfig(), [f"корень настроек не каталог: {target}"], [])
    if not target.is_dir():
        return CheckResult(target, BackendConfig(), [f"корень настроек не найден: {target}"], [])

    env_file = target / ENV_FILENAME
    file_env: dict[str, str] = {}
    if env_file.is_file():
        try:
            file_env = parse_env_file(env_file)
        except Exception as e:
            errors.append(f"{env_file}: {type(e).__name__}: {e}")
    else:
        warnings.append(f"нет {ENV_FILENAME} в {target}")

    effective: dict[str, str] = {**file_env, **os.environ}
    cfg_env = effective.get("ADAPTER_BACKEND_CONFIG")
    if cfg_env:
        p = Path(cfg_env).expanduser()
        cfg_path = p if p.is_absolute() else target / p
        if not cfg_path.is_file():
            errors.append(f"ADAPTER_BACKEND_CONFIG указывает на несуществующий файл: {cfg_path}")
    else:
        cfg_path = target / BACKEND_FILENAME
    if not cfg_path.is_file():
        errors.append(f"конфиг бэкендов не найден: {cfg_path}")
        return CheckResult(target, BackendConfig(path=cfg_path), errors, warnings)

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception as e:
        errors.append(f"{cfg_path}: {type(e).__name__}: {e}")
        return CheckResult(target, BackendConfig(path=cfg_path), errors, warnings)

    backends, yaml_warnings = parse_backend_yaml(raw, effective)
    warnings.extend(yaml_warnings)
    if isinstance(raw, dict):
        entries = raw.get("backend")
        if isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict) and isinstance(item.get("key"), str):
                    ref = item["key"].strip()
                    if ENV_KEY_RE.match(ref) and ref not in effective:
                        warnings.append(
                            f"key {ref}: переменная окружения не задана — значение будет использовано как токен"
                        )
    if not backends:
        errors.append(f"{cfg_path}: не найдено ни одного валидного бэкенда")
    return CheckResult(target, BackendConfig(backends=backends, path=cfg_path), errors, warnings)
