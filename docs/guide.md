# Руководство по настройке и сбору отпечатков

Пошаговое практическое руководство: как подготовить окружение, подключиться к бэкендам,
снять эталон, проверить провайдера, вести библиотеку отпечатков и настроить регулярные аудиты.
Методика и обоснование порогов — в ADR `docs/adr/0001…0007`; краткая справка — в `README.md`.

## 1. Установка и окружение

Все команды ниже выполняются из корня проекта через локальное виртуальное окружение `./venv`:

```bash
./venv/bin/python -m backend_fingerprint --help
```

Если окружение ещё не создано:

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements-runtime.txt   # рабочие зависимости
./venv/bin/pip install -r requirements.txt           # плюс pytest/PyInstaller для разработки
```

В готовом бинарнике вместо `./venv/bin/python -m backend_fingerprint` используется `dist/backend-fingerprint`
(сборка — `scripts/build.sh`). Временные файлы и рабочие артефакты складывайте в `tmp/`.

## 2. Подключение к бэкендам

Есть два способа задать endpoint и ключ.

### 2.1. Явный `--base-url` (простой случай)

```bash
export PROVIDER_KEY=...
./venv/bin/python -m backend_fingerprint collect \
  --base-url https://api.provider.example/v1 \
  --model qwen-coder-32b \
  --api-key-env PROVIDER_KEY \
  --label provider-x --out tmp/provider-x.json
```

Ключ передаётся только именем переменной окружения (`--api-key-env`), не значением.
`--api-key-env` допустим только вместе с `--base-url`.

### 2.2. Конфиг бэкендов в формате backend-adapter (`--root`)

Если адреса и ключи уже описаны в `adapter.yaml` / `adapter.env`, укажите **корень настроек**
и **модель** — endpoint подберётся автоматически. Пример — `backends.example.yaml`.

Структура корня:

```
~/.ba/
├── adapter.yaml   # список backend: name / base / key
├── adapter.env    # переменные окружения (подставляются через setdefault)
└── fingerprints/  # библиотека отпечатков (эталоны и снимки)
```

Правила:

- `base` указывается без `/v1` — клиент добавит `/v1` сам (если `/v1` есть, повторно не добавится).
- `key` — имя переменной окружения либо прямой токен; `adapter.env` заполняет только незаданные
  переменные (явное окружение сильнее файла).
- Корень ищется по порядку: `--root` → `$BACKEND_FINGERPRINT_ROOT` → текущая папка с `adapter.yaml`/
  `adapter.env` → `~/.ba`. Если корень явно не найден, библиотека всё равно живёт в `~/.ba/fingerprints`.
- Маршрутизация `<backend>.model`: префикс бэкенда обрезается перед запросом к API;
  без префикса модель уходит на первый бэкенд (fallback). `--backend NAME` выбирает бэкенд явно,
  имя модели при этом не обрезается.

Проверка конфига без вывода секретов:

```bash
./venv/bin/python -m backend_fingerprint backends list  --root ~/.ba
./venv/bin/python -m backend_fingerprint backends check --root ~/.ba   # код 1 при ошибках
```

Сбор отпечатка через конфиг бэкендов:

```bash
./venv/bin/python -m backend_fingerprint collect --root ~/.ba \
  --model vendor.qwen-coder-32b --label provider-x
./venv/bin/python -m backend_fingerprint collect --root ~/.ba \
  --backend vendor --model qwen-coder-32b --label provider-x
```

`--base-url` и конфиг бэкендов несовместимы: при явном `--base-url` используется только он.
Значения ключей не выводятся ни в `backends list/check`, ни в отпечатки, ни в отчёты.

## 3. Подготовка эталона (доверенный источник)

Отпечаток сравнивается с эталоном, снятым с **доверенного источника**: официального API вендора
или открытых весов, поднятых у себя в том же формате, что обещает провайдер (обычно BF16):

```bash
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --dtype bfloat16 --max-logprobs 20

./venv/bin/python -m backend_fingerprint collect \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --label qwen2.5-coder-32b@bf16 --trusted
```

Ключевые моменты:

- `--trusted` помечает эталон как доверенный — только такие эталоны используются в сравнении
  (недоверенный эталон даёт `inconclusive`).
- `--label` — человекочитаемая метка; по ней адресуются последние снимки (файл, `id` или `label`
  в `compare`, `identify`, `library match/compare`, `fingerprint show`).
- По умолчанию `--suite default` и полный набор проб (`--probe-fraction 1`). Для эталона
  не уменьшайте покрытие — от него зависит шумовой пол порогов.
- `--thinking auto` (по умолчанию) отключает рассуждения: способы (`chat_template_kwargs`,
  `enable_thinking`, `thinking.type`, `reasoning_effort`) подбираются по факту и проверяются пробным
  запросом. Если отключить нельзя (gpt-oss), включается режим `minimal`: `reasoning_effort=low` и запас
  1024 токена к `max_tokens` семплов и поведения. Итоговый режим — в `collection.thinking`.
  `--thinking off` вместо перехода к `minimal` прерывает сбор с `ThinkingError`. Снимки `off` и `minimal`
  между собой не сравниваются.
- Не задавайте `reasoning_effort` через `--extra-body`: режим станет `as-is`, и рассуждение будет
  расходовать токены, отведённые на ответ.
- У моделей формата harmony (gpt-oss) logprobs снимаются с первого токена после служебного заголовка
  (`collection.logprob_position`). Если распределения не зависят от промпта, проверка `logprobs`
  даёт `skip`, а не `pass`.
  Режим — часть контекста сравнения, поэтому эталон и кандидат остаются сопоставимыми при разных
  способах отключения. `--thinking as-is` ничего не меняет; параметр в `--extra-body`
  (например `{"chat_template_kwargs":{"enable_thinking":false}}`) сильнее и сам входит в
  `context_sha256`: сравнение снимков с разным `extra_body` помечается предупреждением.
- `system_prompt` в suite: чтобы пробы были похожи на боевой трафик (и против адаптивного
  провайдера), укажите собственный системный промпт в YAML-копии suite.
- `schema_version=2` хранит привязку проб к `context_sha256`. Старые снимки версии 1 читаются,
  но эталоны с непустым `extra_body`, собранные в v1, нужно переснять.

Рекомендуется снять эталон **несколько раз** (минимум три для `calibrate`) в разное время —
для оценки межснимочного дрейфа (см. раздел 8).

## 4. Проверка провайдера

### 4.1. Сбор отпечатка кандидата

```bash
export PROVIDER_KEY=...
./venv/bin/python -m backend_fingerprint collect \
  --base-url https://api.provider.example/v1 \
  --model qwen-coder-32b --api-key-env PROVIDER_KEY \
  --label provider-x --probe-fraction 0.5 --out tmp/provider-x.json
```

`--probe-fraction 0.5` — случайное подмножество проб (не менее трёх на секцию), которое
меняется от аудита к аудиту и затрудняет адаптивную подмену. Если endpoint не возвращает
logprobs, это не считается ошибкой: в отпечаток пишется `notices`, а проверка `logprobs`
будет пропущена — остаются tokenizer и MMD. При 429 сбор ждёт и снижает темп сам (в
`collection.rate_limited` попадает число отказов); `--rpm N` задаёт предел запросов в минуту,
`--rate-limit-wait` — сколько секунд один запрос может ждать снятия 429 (по умолчанию 300).

### 4.2. Сравнение с эталоном

```bash
./venv/bin/python -m backend_fingerprint compare tmp/provider-x.json qwen2.5-coder-32b@bf16
./venv/bin/python -m backend_fingerprint identify tmp/provider-x.json
```

`identify` ранжирует все эталоны библиотеки по взвешенному расстоянию. `library compare`
и `library match` — то же самое по id/label (см. раздел 6). Отчёт можно получить в JSON
флагом `--json`; пороги — `--thresholds thresholds.yaml` (см. раздел 8).

### 4.3. Как читать вердикт и проверки

Проверки:

- **`tokenizer` (жёсткая)** — совпадение `usage.prompt_tokens(text) − prompt_tokens(baseline)`
  на общих пробах; признаки `template overhead` (абсолютный `prompt_tokens(baseline)`).
- **`logprobs` (жёсткая)** — медиана и 90-й процентиль JS на объединении top-k с `OTHER`,
  доля совпадения top-1 (near-ties допускаются в пределах `logprob_top1_tolerance`),
  Jaccard пересечения top-k.
- **`mmd` (жёсткая)** — двухвыборочный MMD-тест на продолжениях (работает и без logprobs).
- **`family` (справочная)** — общий ли токенизатор: 14 проб без `special_tokens` и
  `korean_arabic_hindi`, которые зависят от сервера. От 13 совпадений — `pass`, до 9 — `warn`, между
  ними — `skip`. Сравнивает и снимки, снятые в разных режимах рассуждений.
- **`behavior`, `latency` (мягкие)** — максимум `warn`.
- **`collection` (мягкая)** — полнота сбора, покрытие плана, ошибки сбора.
- **`endpoint_metadata` (мягкая)** — несколько разных `model`/`system_fingerprint` в одном
  снимке (признак маршрутизации); сравнение имён с эталоном — только для того же endpoint.
- **диагностические** (`knowledge`, `error_signatures`, `capabilities`, если они есть в suite) —
  максимум `warn`; отсутствие таких проб в старых снимках даёт `skip`.

Правила вердикта:

- любой `fail` жёсткой проверки → **`fail`** (код выхода 2);
- недоверенный эталон → **`inconclusive`** (код 4);
- ни одной `pass` среди жёстких проверок → **`inconclusive`**;
- для жёстких проверок требуется минимум общих проб и покрытие плана (`min_probe_coverage`):
  неполный снимок не превращается в уверенный `pass`;
- любой `warn` → **`warn`** (код 3);
- иначе **`pass`** (код 0).

Строка «Вывод» (`relation` в JSON) отвечает на другой вопрос и на вердикт не влияет:

- `same_model` — отличий по logprobs и семплам не найдено;
- `same_family` — токенизатор общий, но отличается модель, сборка, квантизация или настройки;
- `different_family` — токенизаторы разные;
- `unknown` — данных недостаточно, например снимки сняты в разных режимах.

Токенизатор не отличает большую модель от маленькой того же семейства: подмену 70B на 8B видно только
по `logprobs` и `mmd` при доверенном эталоне. Число токенов сообщает сам провайдер, поэтому совпадение
семейства — не доказательство.

Предупреждение «разная точность logits» — косвенный признак другой сборки: у BF16 шаг сетки logits
обычно 1/8–1/16, у FP16 — 1/64–1/128.

Коды выхода `compare`: `0` pass, `3` warn, `2` fail, `4` inconclusive, `1` ошибка ввода.
Предупреждения в отчёте: пропуск logprobs, недоверенный эталон, ошибки сбора, разные suite,
разный `context_sha256`, `schema_version=1`.

`PASS` означает «отклонение не обнаружено при доступном покрытии», а не равенство
распределений и не криптографическое доказательство исполняемых весов.

## 5. Пакетный сбор: `scan` по `models.yaml`

Для списка моделей опишите конфиг (пример — `models.example.yaml`): `defaults`, `endpoints`
с именами переменных для ключей и `models`. Относительные пути suite считаются от каталога YAML.

```bash
export PROVIDER_X_KEY=... VENDOR_KEY=...
./venv/bin/python -m backend_fingerprint scan --models models.yaml \
  --report tmp/scan.json --strict
```

Что делает `scan` для каждой модели: снимает отпечаток, кладёт в библиотеку, показывает ближайшие
отпечатки, затем выполняет полное сравнение:

| Модель в YAML | С чем сравнивается |
|---|---|
| задан `reference: <label>` | с этим доверенным эталоном — «то ли нам продают» |
| `trusted: true` | с прошлым доверенным снимком той же метки — контроль дрейфа источника |
| ни то, ни другое | с ближайшим доверенным эталоном — «что это на самом деле» |

Опции: `--only a,b` — часть моделей; `--skip-existing` — не пересобирать уже лежащие в библиотеке
метки; `--parallel N` — модели параллельно (параллельный сбор может влиять на замеры латентности —
`scan` об этом предупреждает); `--top N`; `--no-compare`; `--json`; `-q`. Сбой одной модели
не прерывает прогон (код выхода 1); с `--strict` любой `FAIL` даёт код 2 — удобно для cron/CI.

## 6. Библиотека отпечатков и просмотр

Библиотека отпечатков по умолчанию лежит рядом с настройками бэкендов — `<корень настроек>/fingerprints`
(`~/.ba/fingerprints`, а если корень найден в текущей папке — там). Без `--out` `collect` тоже пишет
отпечаток в эту папку. Приоритет: `--library` → `$BACKEND_FINGERPRINT_LIBRARY` → `<корень настроек>/fingerprints`.
`--root` поддерживается всеми командами библиотеки и `fingerprint show`.
Отпечаток адресуется файлом, `id` или `label` (для метки берётся последний доверенный снимок).

```bash
./venv/bin/python -m backend_fingerprint library list
./venv/bin/python -m backend_fingerprint library match provider-x/cheap-unknown --trusted-only
./venv/bin/python -m backend_fingerprint library matrix                  # последний снимок каждой метки
./venv/bin/python -m backend_fingerprint library compare provider-x/qwen-coder qwen2.5-coder-32b@bf16
./venv/bin/python -m backend_fingerprint fingerprint show <файл|id|label>
./venv/bin/python -m backend_fingerprint suites
```

- `library matrix` — попарные расстояния (0 — неотличимы, 1 — максимально далеки); опции
  `--labels`, `--all-snapshots`, `--csv`, `--json`. По матрице видно, какие «разные» модели
  провайдеров на деле одна и та же модель и к какому эталону каждая ближе.
- `identify`/`library match`/`scan` показывают оценку сходства (`similarity_band`: высокое,
  частичное, заметные различия, недостаточно сигналов). **Оценка сходства не является
  вероятностью совпадения модели.**
- `family <файл|id|label>` определяет семейство по встроенной таблице открытых токенизаторов, без эталона.
  Работает для снимков набора `default`.
- `fingerprint show` выводит покрытие, возможности, заметки и ошибки без ответов на пробы.

## 7. Стабильность, калибровка и диагностика

```bash
./venv/bin/python -m backend_fingerprint stability --base-url http://localhost:8000/v1 \
  --model MODEL --runs 5
./venv/bin/python -m backend_fingerprint stability --root ~/.ba --model local.Qwen/Qwen2.5-Coder-32B-Instruct --runs 5
./venv/bin/python -m backend_fingerprint calibrate REFERENCE_LABEL --margin 0.02
```

- `stability` повторяет одно подмножество проб без замеров латентности; разброс выше `--threshold`
  (по умолчанию `0.1`) не доказывает смену бэкенда. Коды выхода: `0` stable, `3` unstable,
  `4` inconclusive, `1` ошибка ввода.
- `calibrate` без запросов к API оценивает не менее трёх доверенных снимков одной метки;
  рекомендация `q90 + margin` относится к попарному расстоянию, а не к порогам `compare`.
  Для серии используйте одинаковые параметры и полный набор проб.

Отдельный набор `--suite diagnostics` добавляет вопросы о фактах, задачи на характерные ошибки
и короткие ответы API (`knowledge`, `error_signatures`, `capabilities`). Он не заменяет `default`.
В пользовательских YAML эти секции можно включить вместе с основными пробами. `capabilities`
поддерживает опциональные `params` с `tools`, `tool_choice` и `response_format`; диагностика
смотрит на наличие вызова или формат ответа, а не исполняет инструменты и не проверяет
соответствие JSON Schema.

## 8. Пороги и пользовательский suite

Пороги по умолчанию (`Thresholds` в `backend_fingerprint/compare.py`) — разумный старт, но
откалибруйте их (подробно — в разделе «Калибровка порогов» README):

1. Снимите эталон несколько раз в разное время и сопоставьте независимые пары — оцените
   межснимочный шум и частоту ложных `FAIL`.
2. Снимите заведомо квантизованную версию (FP8/AWQ/GGUF Q4) — должен быть `fail`.
3. Проверьте неполный сбор и смену `extra_body` — результат не должен быть молчаливым `pass`.
4. Положите пороги в YAML и передавайте `--thresholds`.

Свой набор проб — YAML по образцу `backend_fingerprint/suites/default.yaml`. **id проб менять
нельзя**: от них зависят `probe_hashes` и сопоставимость с существующими эталонами.
`probe_fraction` сохраняет минимум три пробы на секцию (или все, если их меньше).
Изменения методики — сначала ADR в `docs/adr/`, потом код.

## 9. Регулярные аудиты (cron/CI)

Отдельного сервиса нет: регулярный аудит — это запуск `scan` (или `compare`) по расписанию с
проверкой кода выхода. Пример записи в crontab (раз в неделю в случайный по минутам момент):

```bash
# 0 3 * * 1  cd /opt/backend-fingerprint && set -a && source .env && set +a && \
#   ./venv/bin/python -m backend_fingerprint scan --models models.yaml \
#     --report tmp/scan.json --strict && notify-ok || notify-fail
```

- `--strict` даёт код 2 при любом `FAIL`; сбой сбора даёт код 1, `WARN`/неполный снимок — не тихий `pass`.
- `--skip-existing` пропускает уже собранные метки, `--only a,b` ограничивает список моделей.
- Для `compare` код выхода: `0` pass, `3` warn, `2` fail, `4` inconclusive, `1` ошибка.
- `--thinking` и `--rpm`/`--rate-limit-wait` работают так же, как в `collect`.
- Чтобы не срабатывать на единичный шум, реагируйте на повторный `fail` (два прогона подряд);
  при необходимости собирайте свежий снимок и сравнивайте с эталоном вручную.

## 10. Частые ошибки и диагностика

- **`--api-key-env` без `--base-url`** или **`--backend` вместе с `--base-url`** — ошибка ввода:
  способы подключения несовместимы.
- **Неизвестный бэкенд / пустой конфиг** — `backends check --root <корень>` покажет конкретную
  ошибку (нет `adapter.yaml`, нет валидного бэкенда, корень не каталог).
- **Ключ не найден** — проверьте, задана ли переменная из `key`/`adapter.env`; в `backends list`
  незаданная переменная отображается предупреждением (без значения).
- **`logprobs` пропущен** — endpoint не отдаёт logprobs (400/404/422/501 трактуются как
  «не поддерживается»); остаются tokenizer и MMD.
- **Предупреждение о разном `suite`/`context_sha256`** — эталон и кандидат сняты с разными
  наборами проб или `extra_body`; сравнение может быть некорректным.
- **Предупреждение параллельного `scan`** — латентность измеряется при конкуренции.
- **429 / заметка `rate_limited`** — endpoint ограничивает частоту; уменьшите `--rpm` или
  `--concurrency` либо увеличьте `--rate-limit-wait`, если ожидание упирается в предел.

## 11. Безопасность

- Ключи — только через переменные окружения или `adapter.env`/`adapter.yaml`; в аргументы CLI
  значения не передаются, в отпечатки и отчёты не пишутся (`sanitize_url` вырезает userinfo/query).
- `backends list/check` не показывают значения ключей.
- Отчёты и отпечатки не содержат секретов; для cron-задач передавайте ключи через окружение
  или `adapter.env`, а не аргументами командной строки.
