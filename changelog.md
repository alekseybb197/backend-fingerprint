# Changelog

## 0.4.0 — 2026-12-21

- Проект переименован в `backend-fingerprint`: Python-пакет `backend_fingerprint`, CLI и бинарник
  `backend-fingerprint` (spec `packaging/backend-fingerprint.spec`), метрики `backend_fingerprint_*`,
  env-переменные `BACKEND_FINGERPRINT_*`, имя группы алертов `backend-fingerprint`.
- Подготовлено окружение: каталоги `tmp/` и `venv/`; `.gitignore` игнорирует служебное содержимое `.claude/`
  (кроме настроек, команд и агентов проекта).
- Уточнены политики в `CLAUDE.md` (расположение временных данных, cwd, venv, язык, changelog).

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
