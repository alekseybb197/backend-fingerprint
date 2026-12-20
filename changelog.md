# Changelog

## 0.1.0 — 2026-12-18

- ADR-0001: методика многослойных отпечатков (tokenizer, template overhead, logprobs, MMD, behavior, latency).
- Набор проб по умолчанию `llmverify/suites/default.yaml`: 16 tokenizer, 20 logprobs, 8 sampling, 10 behavior, latency.
- `collect`: асинхронный сбор отпечатка с OpenAI-совместимого API; перемешанный порядок проб, подмножество проб.
- `compare`: проверки с вердиктом pass/warn/fail/inconclusive; порог logprobs от шумового пола эталона; MMD-тест со стратифицированными перестановками.
- `identify`: ранжирование эталонов библиотеки по взвешенному расстоянию.
- `serve`: планировщик аудитов с криптостойким jitter, Prometheus-метрики, REST API отчётов, admin-токен.
- Прокси-режим: прозрачный проброс (включая стрим) и сверка `prompt_tokens` с локальным HF chat template на выборке боевого трафика.
- Тесты на фейковом провайдере: подлинная модель, квантизация, скрытый системный промпт, другое семейство, сервис, прокси.
- Пример алертов Prometheus, Dockerfile.
