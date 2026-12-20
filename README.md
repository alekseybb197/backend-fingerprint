# llmverify

Сбор отпечатков (fingerprints) LLM и обнаружение подмены модели у провайдера:
другое семейство, модель поменьше, квантизация, скрытый системный промпт.

Работает с любым OpenAI-совместимым API (`/v1/chat/completions`).

## Идея

Спрашивать модель «кто ты» бесполезно: самоидентификация задаётся системным
промптом и обучающими данными. Вместо этого снимаем с **доверенного источника**
(официальный API вендора или открытые веса в своём vLLM/sglang) отпечаток
по фиксированному набору проб и регулярно сравниваем с ним отпечаток провайдера.

```
 доверенный источник ─► collect --trusted ─► fingerprints/<id>.json  (эталон)
                                                    │
 провайдер ──► collect (случайное подмножество проб)│
                    │                               ▼
                    └──────────────────────► compare ─► отчёт + вердикт
                                             identify ─► ближайшие эталоны
```

### Что входит в отпечаток

| Слой | Что меряем | Что ловит | Подделать |
|---|---|---|---|
| **tokenizer** | `usage.prompt_tokens(text) − prompt_tokens(baseline)` на 16 «трудных» строках (кириллица, эмодзи с ZWJ, CJK, пробелы, код, служебные токены) | другое семейство моделей | только если провайдер врёт и в биллинге |
| **template overhead** | абсолютный `prompt_tokens(baseline)` | скрытый системный промпт провайдера, чужой chat template | трудно |
| **logprobs** | top-20 logprobs первого токена на 20 «размытых» промптах (×3 повтора — шумовой пол) | другие веса, квантизация, файнтюн | очень трудно: нужна сама модель |
| **mmd** | 32 продолжения при T=1 на 8 промптах, двухвыборочный MMD-тест (ядро: char-3gram cosine × совпадение промпта), стратифицированные перестановки | всё вышеперечисленное, **без logprobs** | очень трудно |
| **behavior** | ответы при T=0: самоидентификация, cutoff, эхо служебных токенов, стиль, отказы | грубая подмена; полезно для identify | легко (системным промптом) |
| **latency** | TTFT и tokens/s (стрим) | модель сильно меньше заявленной | легко; сравнимо только при похожей инфраструктуре |

Жёсткие проверки (дают `fail`): `tokenizer`, `logprobs`, `mmd`. Мягкие (максимум `warn`): `behavior`, `latency`,
расхождение template overhead.

### Защита от адаптивного провайдера

Провайдер может распознать проверку и отдать на неё настоящую модель. Контрмеры:

- каждый аудит использует **случайное подмножество** проб (`probe_fraction`) в **случайном порядке**;
- расписание с **криптостойким jitter** (`secrets.SystemRandom`) — момент проверки непредсказуем;
- `system_prompt` в suite: подставьте системный промпт своего агента, чтобы пробы были похожи на боевой трафик;
- **прокси-режим**: сверка `prompt_tokens` с локальным chat template на выборке **реальных** запросов агента —
  отличить проверку от трафика невозможно, потому что это и есть трафик.

Полностью от адаптивного провайдера это не защищает (он может отдавать настоящую модель на всё,
что похоже на пробы), но сильно поднимает стоимость обмана.

## Установка

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
# для проверки токенов в прокси-режиме (опционально):
./venv/bin/pip install transformers jinja2
```

## Использование

### 1. Эталон

Для открытых весов — поднимите модель сами в **том же формате весов**, что обещает провайдер (обычно BF16):

```bash
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct --dtype bfloat16 --max-logprobs 20
```

```bash
./venv/bin/python -m llmverify collect \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-32B-Instruct \
  --label qwen2.5-coder-32b@bf16 --trusted --out fingerprints/
```

Для закрытых моделей эталон — только официальный API вендора (`--api-key-env ANTHROPIC_KEY` и т.п.).

Для «думающих» моделей зафиксируйте режим рассуждений одинаково на обеих сторонах, например
`--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'`.

### 2. Разовая проверка провайдера

```bash
export PROVIDER_KEY=...
./venv/bin/python -m llmverify collect --base-url https://api.provider.example/v1 \
  --model qwen-coder-32b --api-key-env PROVIDER_KEY --label provider-x --out tmp/provider-x.json

./venv/bin/python -m llmverify compare tmp/provider-x.json fingerprints/qwen2.5-coder-32b-*.json
./venv/bin/python -m llmverify identify tmp/provider-x.json --library fingerprints/
```

Коды выхода `compare`: `0` pass, `3` warn, `2` fail, `4` inconclusive, `1` ошибка — удобно для CI/cron.

### 3. Сервис

```bash
cp config.example.yaml config.yaml   # отредактировать
export LLMVERIFY_ADMIN_TOKEN=$(openssl rand -hex 24) PROVIDER_X_KEY=...
./venv/bin/python -m llmverify serve --config config.yaml --host 127.0.0.1 --port 8088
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

Ключевые метрики: `llmverify_audit_verdict`, `llmverify_check_status`, `llmverify_logprob_kl_median`,
`llmverify_mmd_pvalue`, `llmverify_template_overhead_delta`, `llmverify_proxy_token_mismatch_total`.
Пример алертов — `deploy/alerts.yaml`.

## Калибровка порогов

Пороги по умолчанию (`Thresholds` в `llmverify/compare.py`) — разумный старт, но откалибруйте их:

1. Снимите эталон дважды с одного источника и сравните — это ваш шум (`compare` должен дать `pass`).
2. Снимите отпечаток заведомо квантизованной версии (FP8/AWQ/GGUF Q4) и сравните с эталоном — должен быть `fail`.
3. Положите пороги в YAML и передавайте `--thresholds` / секцию `thresholds:` в конфиге.

Учтите множественные проверки: при `mmd_alpha: 0.01` и аудите каждые 6 часов ложное срабатывание MMD
ожидается примерно раз в 25 дней. Алертить стоит на повторный `fail`, а не на единичный.

## Ограничения

- **Закрытые модели**: вендор может тихо обновить снапшот — это неотличимо от подмены, если имя модели не версионировано. Пересобирайте эталон.
- **logprobs у провайдера нет** — остаются токенизатор и MMD; квантизацию MMD ловит, но нужны сотни семплов.
- **Недетерминизм батчинга** (разные GPU, размер батча) даёт дрейф logprobs даже на правильной модели — поэтому порог считается от шумового пола эталона.
- **Свой системный промпт провайдера** смещает logprobs и MMD; виден по `template_overhead_delta`.
- Прокси пропускает запросы с `tools`: шаблоны tool calling у провайдеров слишком различаются.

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
`alpha-sys` (скрытый системный промпт) и `beta` (другое семейство).
