# CLAUDE.md

Проект llmverify: отпечатки LLM и обнаружение подмены модели у провайдера. Методика — `docs/adr/0001-fingerprint-methodology.md`.

## Структура

- `llmverify/client.py` — httpx-клиент OpenAI-compatible API (ретраи, стрим)
- `llmverify/probes.py`, `llmverify/suites/default.yaml` — набор проб и хеши проб
- `llmverify/collector.py` — сбор отпечатка
- `llmverify/stats.py` — JS для top-k logprobs, char-ngram признаки, MMD-тест
- `llmverify/compare.py` — проверки, вердикт, identify, вывод
- `llmverify/service.py` — FastAPI: планировщик, метрики, API, прокси
- `tests/fake_provider.py` — фейковый провайдер для тестов

## Политики

- Все временные файлы, вспомогательные скрипты и планы — только в `tmp/` проекта, не в системном /tmp.
- Не менять рабочий каталог: всегда корень проекта и относительные пути.
- Никогда не коммитить самостоятельно — только подготовить коммит.
- Python запускать только из `./venv`; пакеты ставить только в venv и после каждого изменения пересохранять `requirements.txt`.
- Диалоги, документация, комментарии и этот файл — на русском.
- Каждое изменение фиксировать в `changelog.md`.
- Изменения методики — сначала ADR в `docs/adr/`, потом код.
- id проб в suite не менять: от них зависит сопоставимость с существующими эталонами.

## Команды

- Тесты: `./venv/bin/python -m pytest -q`
- CLI: `./venv/bin/python -m llmverify --help`
