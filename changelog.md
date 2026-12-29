# Changelog

## Unreleased

- Поиск порчи в ответах (ADR-0008, модуль `integrity.py`): текст другой пробы, склейка алфавитов, смена языка
  внутри фразы, посторонняя письменность, обрывок кода, зацикливание. Итог и примеры — в `collection.integrity`.
- `collect` и `scan`: испорченный снимок автоматически снимается заново с `concurrency=1`; сводка первого
  снимка сохраняется, в `notices` пишется, пропала ли порча. `collect --no-recheck` отключает повтор.
- Порча признаётся, только если задеты хотя бы 3 пробы. Странности в одной-двух пробах (смешение языков у Qwen4
  в `animal_ru`) отмечаются в `notices` и `collection.integrity.localized`, но снимок не повторяют.
- `compare`: справочная проверка `integrity` (только `warn`), работает и на старых снимках; предупреждение,
  что провал `mmd` при порче сам по себе не доказывает подмену.
- `--thinking auto|off`: добавлены способы `chat_template_kwargs.reasoning=false` (GigaChat 4) и
  `reasoning.enabled=false` (формат OpenRouter). Раньше GigaChat 4 снимался с рассуждениями, и `lp`-пробы
  описывали первое слово рассуждения. Такие снимки (`thinking: minimal`) с новыми (`off`) не сопоставимы.
- Тестовый провайдер больше не смешивает алфавиты в словаре. Тесты `tests/test_integrity.py`.

## v0.5.2 — 2026-12-29

- Семейство модели по токенизатору (ADR-0007): команда `family` с таблицей открытых токенизаторов, справочная
  проверка `family` и поле `relation` в отчёте `compare`/`scan` («та же модель», «то же семейство», «другое
  семейство»). На вердикт и коды выхода не влияют.
- `compare`: предупреждение о разной точности logits (шаг сетки, похожий на BF16 или FP16); подсказка,
  если токенизатор расходится только в пробах, зависящих от сервера.
- Новый режим `--thinking auto` (по умолчанию в `collect`, `stability`, `scan`): рассуждения отключаются,
  а если модель этого не позволяет (gpt-oss) — сокращаются (`minimal`: `reasoning_effort=low` и запас
  1024 токена к `max_tokens`). `off` остаётся строгим; снимки `off` из v0.5.1 сопоставимы. ADR-0006.
- Исправлено: у моделей формата harmony logprobs снимались со служебного токена `<|channel|>` с
  вероятностью 1, и проверка `logprobs` давала PASS для любых весов. Теперь берётся первый токен после
  заголовка; такие `lp`-пробы получают новый хеш и со старыми снимками не сравниваются.
- Исправлено: в `lp`-пробах токены с неполным символом UTF-8 (эмодзи) приходят с одинаковым пустым текстом
  и затирали друг друга; уцелевал самый слабый. Теперь их вероятности складываются.
- `compare`: совпавшие logprobs, не зависящие от промпта, дают `skip`, а не `pass`; в расстоянии они не учитываются.
- Сбор: семплы пробы, потерявшей больше 20% ответов, исключаются как смещённые (`errors`); ответ,
  оборванный внутри заголовка harmony, считается потерянным.

## v0.5.1 — 2026-12-29

- Версия перешла на префикс `v` (`v0.5.1`); `--version` выводит `backend-fingerprint v0.5.1`.
- Исправлено: в `docs/guide.md` убрано упоминание несуществующей команды `library resolve`;
  сверка `--help` всех команд/подкоманд с документацией выполнена (`serve` отсутствует, опции
  и умолчания совпадают).
- Исправлено: пустые ответы модели с рассуждениями (исчерпан `max_tokens`, `content=null`, HTTP 200)
  попадали в выборки `samples`/`behavior`; теперь сборщик сохраняет `finish_reason`-политику
  (`collection.blank_policy`), отбрасывает потери данных и отличает их от осознанно пустого ответа
  (`finish_reason=stop` без рассуждения), пишет ошибки/заметки и долю ответов с рассуждением
  (`collection.reasoning_share`).
- Исправлено: клиент понимает оба имени поля рассуждения в ответах и SSE (`reasoning` и
  `reasoning_content`; vLLM переименовал поле).
- Исправлено: `lp`-проба без logprobs во всех повторах считается свойством endpoint (`notices`),
  а не ошибкой сбора; массовая потеря по-прежнему ловится порогом покрытия.
- Исправлено: пустые ответы старых снимков (без `blank_policy`) отбрасываются при загрузке с заметкой;
  `char_ngrams` даёт признак пустому тексту, чтобы одинаково пустые выборки имели нулевое расстояние.
- `compare` предупреждает о разном режиме рассуждений по `reasoning_share`; `behavior` учитывает
  покрытие плана; `stability` считает полноту по `min_probe_coverage`.
- Тесты `tests/test_blank_outputs.py`.
- Рассуждения отключаются по умолчанию (`--thinking off`, в `models.yaml` и конфиге сервиса
  `thinking: off`): новый модуль `thinking.py` подбирает рабочий способ (`chat_template_kwargs`,
  `enable_thinking`, `thinking.type`, `reasoning_effort`) и проверяет результат пробным запросом;
  режим входит в контекст сравнения, заданный в `extra_body` пользователем параметр сильнее.
  Сервис наследует режим сбора эталона; `--thinking as-is` отключает автоподбор.
- Тесты `tests/test_thinking.py`.
- Устойчивость к ограничению частоты запросов (429): общий ограничитель темпа `ratelimit.py`
  (пауза по `retry-after`/`retry-after-ms`, адаптивное снижение темпа с восстановлением, бюджет
  ожидания `rate_limit_wait_s`), повторы и для потоковых запросов, отдельная обработка
  `insufficient_quota`; опции `--rpm`/`--rate-limit-wait`, поля `rpm`/`rate_limit_wait_s`
  в `models.yaml` и конфиге сервиса; при 429 счётчик `collection.rate_limited` и заметка.
- Тесты `tests/test_rate_limit.py`.
- Удалён режим `serve` (HTTP-сервис с планировщиком, Prometheus-метриками, REST API отчётов и
  прокси-режимом): удалены `backend_fingerprint/service.py`, команда `serve` из CLI,
  `tests/test_service.py`, `config.example.yaml`, `deploy/alerts.yaml`, корневой `Dockerfile`;
  из `requirements-runtime.txt`/`requirements.txt` и `venv` убраны `fastapi`, `starlette`, `uvicorn`,
  `prometheus_client` и их зависимости (`click`, `opentelemetry-api`, `annotated-doc`); spec
  PyInstaller больше не тащит `uvicorn`/`service`; фейковый провайдер в тестах переведён на
  `httpx.MockTransport` без FastAPI. Регулярные аудиты — через `scan`/`compare` по cron/CI
  (раздел 9 `docs/guide.md`), обоснование — `docs/adr/0005-remove-serve.md`. Обновлены README,
  `docs/guide.md`, `CLAUDE.md`; сервисные тесты удалены из `tests/test_regressions.py`,
  `tests/test_review_corrections.py`, `tests/test_backends.py`, `tests/test_thinking.py`.

## 0.5.0 — 2026-12-28

- Подключение к бэкендам в формате backend-adapter: новый модуль `backend_fingerprint/backends.py`
  (`adapter.yaml` со списком `backend: name/base/key`, `adapter.env` через `setdefault`, поиск корня
  `--root` → cwd → `~/.ba`, env `BACKEND_FINGERPRINT_ROOT`, маршрутизация `<backend>.model` и fallback).
- CLI: в `collect` и `stability` `--base-url` стал необязательным — без него endpoint берётся из конфига
  бэкендов по `--model` (префикс бэкенда) и опциональному `--backend`; `--root`; новая команда
  `backends list|check` без вывода секретов; явный `--base-url`/`--api-key-env` сохранён.
- Сервис: `targets` поддерживают `backend: <name>` вместо `base_url`/`api_key_env` (корень — `root`/`serve --root`).
- Документация: `backends.example.yaml`, раздел README о корне настроек и маршрутизации, примеры в `config.example.yaml`.
- Тесты `tests/test_backends.py`: разбор YAML и ключей, маршрутизация, поиск корня, приоритет окружения,
  `diagnose`, CLI `backends/collect/stability`, сервис с target по `backend`.
- Создано локальное окружение `venv/` (Python 3.15.2), установлены зависимости из `requirements.txt`,
  50 тестов и CLI проходят; `pip freeze` совпадает с `requirements.txt`.
- Уточнена формулировка политики о фиксации изменений в `changelog.md`; проверено игнорирование
  `tmp/`, `venv/` и служебного содержимого `.claude` в `.gitignore`.
- Библиотека отпечатков по умолчанию перенесена из дерева проекта в корень настроек:
  `<корень настроек>/fingerprints` (`~/.ba/fingerprints`). `collect` без `--out` и сервис
  (`library_dir` по умолчанию) используют этот каталог; `--root` добавлен всем командам библиотеки
  и `fingerprint show`. Приоритет: `--library` → `$BACKEND_FINGERPRINT_LIBRARY` → `<root>/fingerprints`.
  Папка `fingerprints/` удалена из дерева проекта; обновлены README, `docs/guide.md`, примеры конфига;
  тесты в `tests/test_backends.py` покрывают путь по умолчанию, `--library`, env, `--out` и сервис.
- Добавлена подробная инструкция `docs/guide.md`: настройка окружения и бэкендов, подготовка эталона,
  проверка провайдера, `scan`, библиотека, `stability`/`calibrate`, пороги, сервис, диагностика.
- Документация `.github/` (шаблоны issue и PR) и `CONTRIBUTING.md` приведена в соответствие
  с проектом `backend-fingerprint`: обновлено имя проекта и ссылки, удалены несуществующие
  инструменты (`ruff`, `mypy`, `requirements-dev.txt`, CI-джобы `act`) и устаревшие примеры,
  исправлено имя `changelog.md`, команды проверок переведены на локальное окружение `./venv`.

## 0.4.0 — 2026-12-21

- Проект переименован в `backend-fingerprint`: Python-пакет `backend_fingerprint`, CLI и бинарник
  `backend-fingerprint` (spec `packaging/backend-fingerprint.spec`), метрики `backend_fingerprint_*`,
  env-переменные `BACKEND_FINGERPRINT_*`, имя группы алертов `backend-fingerprint`.
- Подготовлено окружение: каталоги `tmp/` и `venv/`; `.gitignore` игнорирует служебное содержимое `.claude/`
  (кроме настроек, команд и агентов проекта).
- Уточнены политики в `CLAUDE.md` (расположение временных данных, cwd, venv, язык, changelog).

- ADR-0004: сравнение учитывает все реплики logprobs и behavior с одинаковым весом проб;
  шум кандидата виден в отчёте, но не ослабляет порог JS. Повторы behavior (три в `default`)
  и logprobs сохраняются отдельно от хешей проб.
- Добавлены команды `stability`, `calibrate`, `fingerprint show`, оценки сходства в `identify`/`scan`
  и опциональный набор `diagnostics` для проверки ответов на факты, характерных ошибок и возможностей API.
- Скорость сравнивается только по подтверждённым токенам/с для совпадающей пробы; параллельный `scan`
  предупреждает о конкуренции. Отчёт поясняет пропуск logprobs. Документированы коды выхода.
- Первый аудит стартует не позднее пяти минут; у загрузки HF-токенизатора ограничено ожидание
  и доступен режим локальных файлов. Опциональный лимит хранит пары отчёт–отпечаток.

## 0.3.0 — 2026-12-19

- ADR-0003: пакетный сбор, сопоставление с библиотекой, исправления 0.2.0, бинарная сборка.
- `scan --models models.yaml`: сбор отпечатков списка моделей в библиотеку, ближайшие отпечатки и полное
  сравнение (явный `reference`, контроль дрейфа для доверенных снимков, иначе ближайший доверенный эталон).
- `library list|match|matrix|compare`: отпечатки адресуются файлом, id или label; матрица попарных расстояний
  (текст/CSV/JSON); `compare`/`identify` также принимают id/label; команда `suites`; `--version`.
- `fingerprint_distance` — общая симметричная функция расстояния для `identify` и матрицы.
- Suite можно задавать именем встроенного набора (`default`); относительные пути в `models.yaml` — от файла.
- Исправлено: `endpoint_metadata` давал ложный `warn` на каждом аудите с `probe_fraction < 1` (сравнивались
  счётчики) и сравнивал имена моделей разных endpoint; теперь — множества, только для того же endpoint,
  плюс `warn` при нескольких `model`/`system_fingerprint` внутри одного снимка.
- Исправлено: отсутствие logprobs у endpoint считалось ошибкой сбора (`collection=warn` навсегда);
  добавлено поле `notices`, 400/404/422/501 трактуются как «не поддерживается».
- Исправлено: streaming-прокси терял `usage` в последнем SSE event без завершающей пустой строки.
- Исправлено: HF-токенизатор прокси загружался синхронно в event loop — теперь в потоке под блокировкой.
- Исправлено: gauge пропущенной проверки сохранял значение прошлого аудита — теперь NaN.
- Исправлено: `backend_fingerprint_audit_last_timestamp` и `consecutive_failures` инициализируются при старте,
  алерт `BackendFingerprintAuditsStale` срабатывает, даже если аудиты падают с запуска; добавлен `BackendFingerprintAuditErrors`.
- Сборка PyInstaller onefile: `packaging/backend-fingerprint.spec`, `scripts/build.sh`, `packaging/Dockerfile.build`
  (glibc 2.31) для переносимого бинарника.
- Зависимости разделены: `requirements-runtime.txt` (Docker, бинарник), `requirements-build.txt`;
  `requirements.txt` — полный freeze venv. Dockerfile ставит только рабочие зависимости.
- Тесты: регрессии на все исправления, scan/library/matrix, endpoint без logprobs (`alpha-nolp`).

## 0.2.0 — 2026-12-19

- ADR-0002: устойчивое сравнение top-k, контроль полноты сбора и подтверждение повторных `FAIL`.
- Заменена KL на пересечении top-k на Jensen–Shannon divergence на объединении токенов с массой `OTHER`.
- Пороги `logprob_kl_*` заменены на `logprob_js_*`; шум оценивается по 90-му процентилю повторов эталона.
- Несовпадение top-1 на near-ties больше не даёт самостоятельный `FAIL`; учитываются медиана и 90-й процентиль JS.
- `schema_version=2`: план сбора, хеш `extra_body`, параметры коллектора и диагностические метаданные endpoint.
- Добавлены минимальное покрытие и число проб; неполный снимок и недоверенный эталон не дают молчаливый `pass`.
- Сервис отклоняет недоверенные эталоны и экспортирует `backend_fingerprint_audit_consecutive_failures`.
- Критический алерт требует два завершённых `FAIL` подряд вместо удержания прежнего значения gauge.
- Streaming-прокси теперь извлекает `usage` из SSE и проверяет `prompt_tokens` без буферизации текста.
- Добавлены регрессионные тесты top-k, request context, неполного сбора, доверия эталону, повторных `FAIL` и SSE.
- Исправлена доступная совместимая версия Starlette в зафиксированных зависимостях.

## 0.1.0 — 2026-12-18

- ADR-0001: методика многослойных отпечатков (tokenizer, template overhead, logprobs, MMD, behavior, latency).
- Набор проб по умолчанию `backend_fingerprint/suites/default.yaml`: 16 tokenizer, 20 logprobs, 8 sampling, 10 behavior, latency.
- `collect`: асинхронный сбор отпечатка с OpenAI-совместимого API; перемешанный порядок проб, подмножество проб.
- `compare`: проверки с вердиктом pass/warn/fail/inconclusive; порог logprobs от шумового пола эталона; MMD-тест со стратифицированными перестановками.
- `identify`: ранжирование эталонов библиотеки по взвешенному расстоянию.
- `serve`: планировщик аудитов с криптостойким jitter, Prometheus-метрики, REST API отчётов, admin-токен.
- Прокси-режим: прозрачный проброс (включая стрим) и сверка `prompt_tokens` с локальным HF chat template на выборке боевого трафика.
- Тесты на фейковом провайдере: подлинная модель, квантизация, скрытый системный промпт, другое семейство, сервис, прокси.
- Пример алертов Prometheus, Dockerfile.
