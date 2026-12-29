# backend-fingerprint
Сбор отпечатков (fingerprints) LLM и обнаружение подмены модели у провайдера:
другое семейство, модель поменьше, квантизация, скрытый системный промпт.

Работает с любым OpenAI-совместимым API (`/v1/chat/completions`).

Подробное пошаговое руководство по настройке и сбору отпечатков — [`docs/guide.md`](docs/guide.md).

## Идея

Спрашивать модель «кто ты» бесполезно: самоидентификация задаётся системным
промптом и обучающими данными. Вместо этого снимаем с **доверенного источника**
(официальный API вендора или открытые веса в своём vLLM/sglang) отпечаток
по фиксированному набору проб и регулярно сравниваем с ним отпечаток провайдера.

```
 доверенный источник ─► collect --trusted ─► <root>/fingerprints/<id>.json  (эталон)
                                                    │
 провайдер ──► collect (случайное подмножество проб)│
                    │                               ▼
                    └──────────────────────► compare ─► отчёт + вердикт
                                             identify ─► ближайшие эталоны
```

### Что входит в отпечаток

| Слой | Что меряем | Что ловит | Подделать |
|---|---|---|---|
| **tokenizer** | `usage.prompt_tokens(text) − prompt_tokens(baseline)` на 16 «трудных» строках (кириллица, эмодзи с ZWJ, CJK, пробелы, код, служебные токены) | несовместимость usage с эталонным токенизатором | поле контролируется провайдером; это не аттестация |
| **template overhead** | абсолютный `prompt_tokens(baseline)` | скрытый системный промпт провайдера, чужой chat template | поле контролируется провайдером |
| **logprobs** | top-20 logprobs первого токена на 20 «размытых» промптах (×3 повтора); JS на объединении top-k + `OTHER` | другие веса, квантизация, файнтюн | трудно при пассивной подмене; активный провайдер может подделать |
| **mmd** | 32 продолжения при T=1 на 8 промптах, двухвыборочный MMD-тест (ядро: char-3gram cosine × совпадение промпта), стратифицированные перестановки | всё вышеперечисленное, **без logprobs** | очень трудно |
| **behavior** | ответы при T=0 (×3 в `default`): самоидентификация, cutoff, эхо служебных токенов, стиль, отказы | грубая подмена; полезно для identify | легко (системным промптом) |
| **latency** | TTFT и tokens/s (стрим) | модель сильно меньше заявленной | легко; сравнимо только при похожей инфраструктуре |

Жёсткие проверки (дают `fail`): `tokenizer`, `logprobs`, `mmd`. Мягкие (максимум `warn`): `behavior`, `latency`,
`collection`, метаданные endpoint (несколько разных `model`/`system_fingerprint` в одном снимке — признак
маршрутизации; сравнение имён с эталоном — только для того же endpoint) и расхождение template overhead. Для жёстких проверок требуется минимальное
число общих проб и покрытие плана сбора; неполный снимок не должен превращаться в уверенный `pass`.
Недоверенный эталон даёт `inconclusive`, а сервис отклоняет такой эталон при запуске аудита.

`schema_version=2` дополнительно связывает пробы с хешем `extra_body`. Снимки версии 1 читаются, но эталоны,
собранные с непустым `extra_body`, необходимо переснять: старая версия не сохраняла этот контекст.

### Защита от адаптивного провайдера

Провайдер может распознать проверку и отдать на неё настоящую модель. Контрмеры:

- каждый аудит использует **случайное подмножество** проб (`probe_fraction`) в **случайном порядке**;
- расписание с **криптостойким jitter** (`secrets.SystemRandom`) — момент проверки непредсказуем;
- `system_prompt` в suite: подставьте системный промпт своего агента, чтобы пробы были похожи на боевой трафик;
- **прокси-режим**: сверка `prompt_tokens` с локальным chat template на выборке **реальных** запросов агента,
  включая потоковые ответы с `stream_options.include_usage` — отличить проверку от трафика невозможно,
  потому что это и есть трафик. Текст SSE-ответа при этом не буферизируется.

Полностью от адаптивного провайдера это не защищает (он может отдавать настоящую модель на всё,
что похоже на пробы), но сильно поднимает стоимость обмана.

## Установка

Готовый бинарник — см. раздел «Исполняемый файл». Из исходников:

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements-runtime.txt      # только для работы
./venv/bin/pip install -r requirements.txt              # окружение разработки (pytest, PyInstaller)
# для проверки токенов в прокси-режиме (опционально):
./venv/bin/pip install transformers jinja2
```

Ниже `backend-fingerprint` = `./venv/bin/python -m backend_fingerprint` или `dist/backend-fingerprint`.

## Использование

### 1. Эталон

Для открытых весов — поднимите модель сами в **том же формате весов**, что обещает провайдер (обычно BF16):

```bash
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --dtype bfloat16 --max-logprobs 20
```

```bash
./venv/bin/python -m backend_fingerprint collect \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --label qwen2.5-coder-32b@bf16 --trusted
```

Для закрытых моделей эталон — только официальный API вендора (`--api-key-env ANTHROPIC_KEY` и т.п.).

Для «думающих» моделей рассуждения по умолчанию отключаются (`--thinking off`): способ подбирается
и проверяется пробным запросом. Чтобы не трогать режим — `--thinking as-is` или свой параметр в
`--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'` (он сильнее).

### 2. Разовая проверка провайдера

```bash
export PROVIDER_KEY=...
./venv/bin/python -m backend_fingerprint collect --base-url https://api.provider.example/v1 \
  --model qwen-coder-32b --api-key-env PROVIDER_KEY --label provider-x --out tmp/provider-x.json

./venv/bin/python -m backend_fingerprint identify tmp/provider-x.json
./venv/bin/python -m backend_fingerprint compare tmp/provider-x.json qwen2.5-coder-32b@bf16
```

Коды выхода `compare`: `0` pass, `3` warn, `2` fail, `4` inconclusive, `1` ошибка — удобно для CI/cron.

### 2a. Конфигурация бэкендов (`--root`, формат backend-adapter)

`collect` и `stability` могут брать адрес и ключ не из `--base-url`, а из конфига бэкендов
в формате backend-adapter: в корне настроек лежит `adapter.yaml` (список `backend:` с `name`, `base`, `key`)
и `adapter.env` с переменными окружения. Пример — `backends.example.yaml`.

```bash
./venv/bin/python -m backend_fingerprint backends list --root ~/.ba
./venv/bin/python -m backend_fingerprint backends check --root ~/.ba   # офлайн-проверка, код 1 при ошибках

# модель с префиксом бэкенда; префикс обрезается перед запросом к API
./venv/bin/python -m backend_fingerprint collect --root ~/.ba \
  --model vendor.qwen-coder-32b --label provider-x
# явный бэкенд вместо префикса
./venv/bin/python -m backend_fingerprint collect --root ~/.ba \
  --backend vendor --model qwen-coder-32b --label provider-x
# без --root корень ищется в cwd (adapter.yaml/adapter.env), затем в ~/.ba
./venv/bin/python -m backend_fingerprint stability --model local.Qwen/Qwen2.5-Coder-32B-Instruct --runs 5
```

- `key` в `adapter.yaml` — имя переменной окружения либо прямой токен; `adapter.env` подставляется через
  `setdefault`, явное окружение сильнее файла. В выводе `backends list/check` значения ключей не показываются.
- Маршрутизация модели: запись `<backend>.model` уходит на указанный бэкенд с обрезанным префиксом;
  без префикса используется первый бэкенд (fallback). `--backend` выбирает бэкенд явно, не меняя имя модели
  (в том числе с префиксом имя модели не обрезается — для явного `--backend` передавайте имя без префикса).
- Явный `--base-url` сохраняет прежнее поведение (`--api-key-env`); он несовместим с `--backend` и
  конфигом бэкендов. Неизвестный бэкенд и битые записи конфига дают понятную ошибку/предупреждение.
- Корень настроек: `--root`, иначе `$BACKEND_FINGERPRINT_ROOT`, иначе текущая папка с `adapter.yaml`/
  `adapter.env`, иначе `~/.ba`. Сервис (`serve`) также поддерживает `--root` и цели с `backend: <name>`
  вместо `base_url` и `api_key_env` (см. `config.example.yaml`).

### 3. Пакетный сбор и сопоставление (`scan`, `library`)

Список моделей описывается в YAML (пример — `models.example.yaml`): endpoint'ы с именами переменных
окружения для ключей и модели — доверенные эталоны и модели провайдеров.

```bash
export PROVIDER_X_KEY=... VENDOR_KEY=...
backend-fingerprint scan --models models.yaml --report tmp/scan.json --strict
```

Для каждой модели `scan` снимает отпечаток, кладёт его в библиотеку и показывает ближайшие отпечатки
среди уже собранных. Затем выполняет полное сравнение:

| Модель в YAML | С чем сравнивается |
|---|---|
| задан `reference: <label>` | с этим доверенным эталоном — «то ли нам продают» |
| `trusted: true` | с прошлым доверенным снимком той же метки — контроль дрейфа источника |
| ни то, ни другое | с ближайшим доверенным эталоном — «что это на самом деле» |

Опции: `--only a,b` — часть моделей; `--skip-existing` — не пересобирать метки, уже лежащие в библиотеке;
`--parallel N` — модели параллельно (по умолчанию 1; при параллельном сборе замеры латентности могут влиять друг на друга);
`--no-compare`; `--json`. Сбой одной модели не прерывает прогон (код выхода 1); с `--strict` любой `FAIL`
даёт код 2 — удобно для cron/CI.

Работа с библиотекой (отпечаток задаётся файлом, id или label):

```bash
backend-fingerprint library list
backend-fingerprint library match provider-x/cheap-unknown --trusted-only
backend-fingerprint library matrix                     # последний снимок каждой метки; --all-snapshots, --csv, --json
backend-fingerprint library compare provider-x/qwen-coder qwen2.5-coder-32b@bf16
```

Матрица показывает попарные расстояния (0 — неотличимы, 1 — максимально далеки): по ней видно, какие
«разные» модели провайдеров на деле одна и та же модель, и к какому эталону каждая ближе.
`identify`, `library match` и `scan` показывают оценку сходства и доступные компоненты. Эта оценка
не является вероятностью совпадения модели. `backend-fingerprint fingerprint show <файл|id|label>`
показывает покрытие, возможности, заметки и ошибки без вывода ответов на пробы.
Библиотека отпечатков по умолчанию — `<корень настроек>/fingerprints` (рядом с `adapter.yaml`/
`adapter.env`: `~/.ba/fingerprints` или папка проекта, если в ней есть конфиг бэкендов). Без `--out`
`collect` кладёт отпечаток туда же. Приоритет: `--library` → `$BACKEND_FINGERPRINT_LIBRARY` →
`<корень настроек>/fingerprints`; `--root` поддерживается всеми командами библиотеки.

### 4. Стабильность и дополнительная диагностика

```bash
backend-fingerprint stability --base-url http://localhost:8000/v1 --model MODEL --runs 5
backend-fingerprint calibrate REFERENCE_LABEL --margin 0.02
```

`stability` повторяет одно подмножество проб без замеров латентности. Разброс выше `--threshold` (по
умолчанию `0.1`) не доказывает смену бэкенда. Коды выхода: `0` stable, `3` unstable, `4` inconclusive,
`1` ошибка ввода. `calibrate` без запросов к API оценивает не менее трёх доверенных снимков одной
метки; рекомендация `q90 + margin` относится к попарному расстоянию, а не к порогам `compare`.
Для серии используйте одинаковые параметры и полный набор проб при сборе эталонов.

`probe_fraction` сохраняет минимум три пробы на секцию (или все, если их меньше). Отдельный набор
`--suite diagnostics` добавляет вопросы о фактах, задачи на характерные ошибки и короткие ответы API.
В пользовательских YAML можно включить эти секции вместе с основными пробами. `capabilities`
поддерживает опциональные `params` с `tools`, `tool_choice` и `response_format`; диагностика смотрит на
наличие вызова или формат ответа, а не исполняет инструменты и не проверяет соответствие JSON Schema.
Отличия диагностических ответов дают максимум `warn`, а отсутствие таких проб в старых снимках — `skip`.

### 5. Сервис

```bash
cp config.example.yaml config.yaml   # отредактировать
export BACKEND_FINGERPRINT_ADMIN_TOKEN=$(openssl rand -hex 24) PROVIDER_X_KEY=...
./venv/bin/python -m backend_fingerprint serve --config config.yaml --host 127.0.0.1 --port 8088
```

| Метод | Путь | Описание |
|---|---|---|
| GET | `/healthz` | состояние |
| GET | `/metrics` | Prometheus |
| GET | `/api/targets` | цели и последний вердикт |
| GET | `/api/library` | эталоны |
| POST | `/api/library/reload` | перечитать библиотеку (admin) |
| POST | `/api/audits/{target}` | аудит немедленно (admin) |
| GET | `/api/reports/{target}` | список отчётов |
| GET | `/api/reports/{target}/{file}` | отчёт |
| POST | `/v1/chat/completions` | прокси к провайдеру (если `proxy.enabled`) |

Ключевые метрики: `backend_fingerprint_audit_verdict`, `backend_fingerprint_check_status`, `backend_fingerprint_logprob_js_median`,
`backend_fingerprint_mmd_pvalue`, `backend_fingerprint_template_overhead_delta`, `backend_fingerprint_proxy_token_mismatch_total`.
Для критического алерта используется `backend_fingerprint_audit_consecutive_failures >= 2`: счётчик меняется только
после нового завершённого аудита, поэтому удержание старого `FAIL` не имитирует подтверждение.
Пример алертов — `deploy/alerts.yaml`. Первый плановый аудит получает стартовую задержку не больше
пяти минут. `max_reports_per_target` ограничивает число сохранённых пар отчёт–отпечаток; по умолчанию
очистка отключена. `proxy.hf_load_timeout_s` ограничивает ожидание загрузки токенизатора, не прерывая
сам рабочий поток; после тайм-аута проверка токенов отключается до перезапуска сервиса.
`proxy.hf_local_files_only: true` запрещает загрузчику обращаться к HF Hub.

## Исполняемый файл (PyInstaller)

```bash
scripts/build.sh                 # → dist/backend-fingerprint и dist/backend-fingerprint.sha256
dist/backend-fingerprint --version
dist/backend-fingerprint scan --models models.yaml
```

- Один файл, без Python на целевой машине; встроенный набор проб доступен как `--suite default`.
- Бинарник привязан к ОС и архитектуре. На Linux он требует glibc **не новее, чем на машине сборки**:
  сборка на Ubuntu 24.04 требует glibc 2.38 и не запустится на Debian 12, Ubuntu 22.04 и RHEL 9.
  Для переносимой сборки (glibc 2.31) используйте контейнер:
  `docker build -f packaging/Dockerfile.build --output dist .`
- Проверить требование к glibc у собранного файла: запустите его (например, `serve`), найдите каталог
  распаковки `/tmp/_MEI*` и выполните
  `find /tmp/_MEI* -name '*.so*' -exec objdump -T {} \; | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1`.
- transformers в сборку не входит (иначе гигабайты): в бинарнике прокси не сверяет токены, остальное
  работает полностью. Для прокси с проверкой токенов запускайте из исходников или Docker-образа.

## Калибровка порогов

Пороги по умолчанию (`Thresholds` в `backend_fingerprint/compare.py`) — разумный старт, но откалибруйте их:

1. Снимите эталон несколько раз в разное время и сопоставьте независимые пары снимков — так оценивается
   межснимочный шум и частота ложных `FAIL`. Повторы внутри одного снимка измеряют только локальный шум.
2. Снимите отпечаток заведомо квантизованной версии (FP8/AWQ/GGUF Q4) и сравните с эталоном — должен быть `fail`.
3. Проверьте неполный сбор и смену `extra_body`: результат не должен быть молчаливым `pass`.
4. Положите пороги в YAML и передавайте `--thresholds` / секцию `thresholds:` в конфиге.

Учтите множественные проверки: при `mmd_alpha: 0.01` и аудите каждые 6 часов ложное срабатывание MMD
ожидается примерно раз в 25 дней. Алертить стоит на повторный `fail`, а не на единичный.

## Ограничения

- **Закрытые модели**: вендор может тихо обновить снапшот — это неотличимо от подмены, если имя модели не версионировано. Пересобирайте эталон.
- **logprobs у провайдера нет** — остаются токенизатор и MMD; квантизацию MMD ловит, но нужны сотни семплов.
- **Недетерминизм батчинга** (разные GPU, размер батча) даёт дрейф logprobs даже на правильной модели.
  Автоматический порог использует 90-й процентиль внутриснимочного шума эталона; межснимочный drift нужно
  калибровать отдельными доверенными сборами. Шум кандидата — диагностическая метрика, не порог.
- **Скорость генерации** сравнивается только для одной и той же пробы и подтверждённого `completion_tokens`
  с обеих сторон. У старых замеров единица измерения не гарантирована; для сравнения их нужно переснять.
- **Свой системный промпт провайдера** смещает logprobs и MMD; виден по `template_overhead_delta`.
- Прокси пропускает запросы с `tools`: шаблоны tool calling у провайдеров слишком различаются.
- `PASS` означает «отклонение не обнаружено при доступном покрытии», а не равенство распределений и не
  криптографическое доказательство исполняемых весов.

## Безопасность

- Ключи — только через переменные окружения; в аргументы CLI не принимаются, в отпечатки и отчёты не пишутся (`sanitize_url` вырезает userinfo/query).
- Admin API выключен, пока не задан `admin_token_env`; сравнение токенов — `hmac.compare_digest`.
- Прокси с подстановкой ключа провайдера (`upstream_api_key_env`) **требует** `client_token_env` — иначе это открытый релей к платному ключу; конфиг без него не загрузится.
- Прокси не логирует содержимое запросов, только разницу счётчиков токенов.
- По умолчанию сервис слушает `127.0.0.1`.
- Чтение отчётов: строгий regex имени файла + проверка `is_relative_to` (path traversal).

## Тесты

```bash
./venv/bin/python -m pytest -q
```

Тесты идут на фейковом провайдере (`tests/fake_provider.py`) с моделями `alpha`, `alpha-q` (квантизация),
`alpha-mix` (частичная подмена 50/50), `alpha-sys` (скрытый системный промпт), `alpha-nolp` (endpoint без
logprobs) и `beta` (другое семейство).
