# CLAUDE.md

Проект backend-fingerprint: отпечатки LLM и обнаружение подмены модели у провайдера. Методика — `docs/adr/0001…0021`.

## Структура

- `backend_fingerprint/client.py` — httpx-клиент OpenAI-compatible API (ретраи, стрим)
- `backend_fingerprint/backends.py` — конфиг бэкендов в формате backend-adapter (`adapter.yaml`, `adapter.env`, корень настроек, маршрутизация модели, библиотека `<root>/fingerprints`)
- `backend_fingerprint/probes.py`, `backend_fingerprint/suites/default.yaml` — набор проб и хеши проб
- `backend_fingerprint/collector.py` — сбор отпечатка
- `backend_fingerprint/stats.py` — JS для top-k logprobs, char-ngram признаки, MMD-тест
- `backend_fingerprint/compare.py` — проверки, вердикт, `fingerprint_distance`, identify, вывод
- `backend_fingerprint/storage.py`, `history.py` — SQLite-журнал прогонов и команда `history`
- `backend_fingerprint/measurements.py` — какие данные снимка попадают в базу
- `backend_fingerprint/migrations.py` — шаги схемы базы, обновление, копии, команды `db`
- `backend_fingerprint/progress.py` — строка состояния при сборе
- `backend_fingerprint/numbers.py` — числовая проба: разбор ответа и парный тест
- `backend_fingerprint/consensus.py` — согласие снимков без эталона, медианы по группе, команда `consensus`
- `backend_fingerprint/conditions.py` — рассуждала ли модель на самом деле; по этому сопоставляются прогоны
- `backend_fingerprint/likeness.py` — шкала сходства 0–100 и её опорные точки
- `backend_fingerprint/reference.py` — эталон канонической модели, выводы по провайдерам, `report` и `models`
- `backend_fingerprint/summary.py` — сводка `summary` в начале отпечатка
- `backend_fingerprint/agent.py` — сценарии с инструментами и текстовый ReAct
- `backend_fingerprint/template.py` — шаблон чата по числу токенов: таблица, `template`
- `backend_fingerprint/integrity.py` — поиск порчи в ответах
- `backend_fingerprint/family.py` — семейство по токенизатору: таблица открытых токенизаторов, `family`
- `backend_fingerprint/catalog.py` — `scan` по models.yaml, выбор эталона, матрица расстояний
- `backend_fingerprint/cli.py` — CLI (collect, compare, identify, scan, library, suites, backends)
- `tests/fake_provider.py` — фейковый провайдер для тестов
- `packaging/` — PyInstaller spec и точка входа; `scripts/build.sh` — сборка бинарника

## Политики

- Все временные файлы, инструментальные скрипты, рабочие планы и прочие технические данные — только в `tmp/` в корне рабочей директории проекта. Системный /tmp и любую иную папку с именем `tmp` вне проекта использовать запрещено.
- Не менять рабочий каталог исполнения: всегда корень проекта, все остальные ресурсы указываются относительными путями от рабочей папки проекта.
- Никогда не делать самостоятельно коммит — только подготавливать его.
- Любой созданный или запускаемый Python-скрипт исполнять только из локального виртуального окружения `./venv`.
- Все необходимые Python-компоненты устанавливать только в локальное окружение `./venv`; после любого изменения `venv` пересохранять `requirements.txt`.
- Диалоги, документация, комментарии и сам `CLAUDE.md` — на русском языке.
- Все правки комментируются в `changelog.md`, чтобы вести историю разработки.
- Новая рабочая зависимость — также в `requirements-runtime.txt` (пин версии), сборочная — в `requirements-build.txt`.
- Встроенные ресурсы искать через `probes.package_dir()` (учитывает `sys._MEIPASS` в бинарнике).
- Изменения методики — сначала ADR в `docs/adr/`, потом код.
- Схему базы менять только новым шагом в конце `MIGRATIONS`; выпущенные шаги не править. Схему описывает `docs/db.md`, обновлять вместе.
- id проб в suite не менять: от них зависит сопоставимость с существующими эталонами.

## Команды

- Тесты: `./venv/bin/python -m pytest -q`
- CLI: `./venv/bin/python -m backend_fingerprint --help`
- Бэкенды: `./venv/bin/python -m backend_fingerprint backends list --root ~/.ba` (секреты не выводятся)
- Бинарник: `scripts/build.sh` → `dist/backend-fingerprint`
