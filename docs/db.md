# Устройство базы данных

База — файл SQLite `observations.sqlite3` в каталоге библиотеки (`<корень настроек>/fingerprints` или `--library`). Она хранит
прогоны, замеры для сравнения моделей и рассчитанные по ним эталоны. Документ описывает **схему 5**.

- [Что где хранится](#что-где-хранится)
- [Связи таблиц](#связи-таблиц)
- [Справочники](#справочники): `providers`, `models`, `model_aliases`
- [Прогоны и замеры](#прогоны-и-замеры): `runs`, `measurements`, представление `pairs`
- [Эталоны и выводы](#эталоны-и-выводы): `model_references`, `reference_runs`, `model_evaluations`
- [Версия базы](#версия-базы): `schema_migrations`
- [Как база меняется](#как-база-меняется)
- [Примеры запросов](#примеры-запросов)
- [Ограничения](#ограничения)

## Что где хранится

| Данные | Файл `<id>.json` | База |
|---|---|---|
| Ответы, вероятности токенов, числа, токенизатор, шаблон, скорость | да | да, `measurements` |
| Сводка: вывод, замечания, режим рассуждений | да | да, `runs.summary_json` |
| Число ошибок сбора | да | да, `runs.errors_count` |
| Тексты ошибок и заметок сбора | да | нет |
| Сценарии с инструментами | да | только итог в сводке |
| Отброшенные ответы числовой пробы и причины | да | нет |
| Подробности сбора: трафик, способ отключения рассуждений, примеры порчи | да | нет, частично в сводке |
| Канонические имена, доверие, эталоны, выводы | имя и доверие на момент сбора | да |

**Полный снимок есть только в файле.** База ссылается на него (`runs.file_path`) и хранит его SHA-256. Удалённый файл из базы не
восстановить: `library unpack` выгружает только замеры. Для сравнения моделей файлы не нужны, достаточно базы.

Ключи API и `extra_body` не попадают ни в файл, ни в базу; `extra_body` представлен хешем `context_sha256`. В базе есть ответы
моделей и полный путь к файлу, обычно с именем учётной записи. Учитывайте это, передавая базу.

## Связи таблиц

```mermaid
erDiagram
    providers ||--o{ model_aliases : "называет модели"
    models ||--o{ model_aliases : "имеет имена"
    providers ||--o{ runs : ""
    models ||--o{ runs : ""
    runs ||--o| measurements : "замеры"
    models ||--o{ model_references : "версии эталона"
    model_references ||--o{ reference_runs : "построен по"
    runs ||--o{ reference_runs : ""
    model_references ||--o{ model_evaluations : "выводы по парам"
```

Три понятия, на которых держится схема:

- **Модель** — каноническое имя: `qwen3.8-flash-next`. Без поставщика и сборки. Указывается при сборе ключом `--canonical`.
- **Пара** — провайдер и имя модели у него: `airu` + `qwen/qwen3.8-flash`. Повторные прогоны накапливаются под ней.
- **Сборка** (`variant`) — квантизация и формат: `iq3_xxs`, `fp8`. Разные сборки сравниваются, но вместе не усредняются.

## Справочники

### providers

Провайдеры: бэкенды из `adapter.yaml`, endpoint из `models.yaml` или адрес, если задан `--base-url`.

| Столбец | Тип | Значение |
|---|---|---|
| `id` | INTEGER, ключ | |
| `name` | TEXT, уникальный | имя провайдера |
| `base_url` | TEXT | последний адрес без логина, пароля и параметров |

### models

Канонические модели.

| Столбец | Тип | Значение |
|---|---|---|
| `id` | INTEGER, ключ | |
| `canonical_name` | TEXT, уникальный | имя в нижнем регистре, без поставщика и сборки |

Модель, на которую больше никто не ссылается, удаляется при `models link`.

### model_aliases

Как провайдер называет модель. Ключ — (`provider_id`, `alias`).

| Столбец | Тип | Значение |
|---|---|---|
| `provider_id` | INTEGER → `providers` | |
| `alias` | TEXT | имя модели у провайдера |
| `model_id` | INTEGER → `models` | последняя каноническая модель этого имени |
| `variant` | TEXT | последняя сборка |
| `manual` | INTEGER | 0 — имя совпало с правилами; 1 — `models link` для всех провайдеров; 2 — задано для этой пары |

Это только имя по умолчанию для импорта и `models link`. К какой модели относится конкретный прогон, записано в нём самом:
локальный сервер под именем `default` в разное время раздаёт разные модели.

## Прогоны и замеры

### runs

Один прогон `collect`, одна модель `scan` или один импортированный файл. Строка появляется до первого запроса к провайдеру.

| Столбец | Тип | Значение |
|---|---|---|
| `id` | TEXT, ключ | `<метка>-<время UTC>-<6 hex>`, совпадает с именем файла |
| `provider_id` | INTEGER → `providers` | |
| `model_id` | INTEGER → `models` | каноническая модель этого прогона |
| `requested_model` | TEXT | имя, заданное при запуске, вместе с префиксом бэкенда |
| `label` | TEXT | метка; по умолчанию «провайдер-модель» |
| `endpoint` | TEXT | адрес без секретов |
| `created_at`, `finished_at` | TEXT | начало сбора и запись результата, UTC |
| `status` | TEXT | `running`, `complete`, `failed` |
| `file_path` | TEXT | полный снимок |
| `file_sha256` | TEXT | SHA-256 этого файла |
| `suite_sha256` | TEXT | хеш набора проб |
| `context_sha256` | TEXT | хеш условий сбора (`extra_body`); пустой — условия обычные |
| `trusted_source` | INTEGER | 1 — прогон доверенный; меняет `library trust` |
| `coverage` | REAL | доля собранных проб от плана, 0–1 |
| `errors_count` | INTEGER | ошибок при сборе |
| `summary_json` | TEXT | сводка: `verdict`, `findings`, `provider`, `speed`, `thinking`, `model`, `agent` |
| `error` | TEXT | причина сбоя для `failed` |
| `alias` | TEXT | имя модели у провайдера |
| `trust_note` | TEXT | пояснение к доверию |
| `variant` | TEXT | сборка этого прогона |

`running` старше суток остался от прерванного процесса; `history` показывает его как «прерван». Доверие в базе важнее пометки в файле.

### measurements

Замеры готового прогона. Строки нет, если прогон не завершён или записан схемой 1 (`library pack` добавит замеры из файла).

| Столбец | Тип | Значение |
|---|---|---|
| `run_id` | TEXT, ключ → `runs` | |
| `format` | INTEGER | версия содержимого `data`, сейчас 1 |
| `sha256` | TEXT | хеш JSON до сжатия; сверяется при каждом чтении |
| `data` | BLOB | JSON, сжатый zlib |

Поля JSON (пустые пропускаются):

| Поле | Содержимое | Где используется |
|---|---|---|
| `id` | id прогона | проверка, что замеры лежат под своим прогоном |
| `created_at`, `suite_name` | время и имя набора | порядок прогонов, предупреждение о разных наборах |
| `tokenizer_baseline` | токенов в базовом запросе | шаблон, скрытый системный промпт |
| `tokenizer_deltas` | проба → токенов сверх базового | токенизатор, семейство |
| `template` | структурная проба → токенов или `error` | шаблон чата |
| `logprobs` | проба → повторы → {токен: log p} | вероятности токенов |
| `samples` | проба → ответы при T=1 | тексты (MMD), порча |
| `behavior` | проба → ответы при T=0 | стиль |
| `numbers` | проба → названные числа | любимые числа |
| `diagnostics` | диагностический набор → проба → ответы | проверка параметров генерации, набор `diagnostics` |
| `latency` | `ttft_ms`, `tps`, `total_ms`, `tps_source` | скорость |
| `observed_models`, `observed_system_fingerprints` | имя из ответа → сколько раз | подмена и маршрутизация |
| `planned_probes` | вид пробы → план | полнота |
| `capabilities` | например `{"logprobs": true}` | почему проверки нет |
| `collection` | `blank_policy`, `reasoning_share`, `integrity.parallel` | правило пустых ответов, доля рассуждений, порча под нагрузкой |
| `probe_hashes` | `вид:проба` → хеш пробы и условий | **сравниваются только пробы с одинаковым хешем** |

Виды проб: `tok`, `tpl`, `lp`, `smp`, `beh`, `num`, `lat`, `base`.

Прочитать замеры:

```python
import json, sqlite3, zlib
db = sqlite3.connect("file:observations.sqlite3?mode=ro", uri=True)
blob, = db.execute("SELECT data FROM measurements WHERE run_id=?", (run_id,)).fetchone()
print(json.loads(zlib.decompress(blob))["numbers"])
```

### pairs

Представление, а не таблица: повторные прогоны, собранные под ключом «провайдер-модель».

| Столбец | Значение |
|---|---|
| `pair` | ключ: `airu-qwen-qwen3.8-flash`; с него начинаются имена файлов, если `--label` не задан |
| `provider`, `alias` | из чего он составлен |
| `model`, `variant` | каноническая модель и сборка |
| `runs`, `complete`, `trusted` | всего прогонов, готовых, доверенных |
| `first_run`, `last_run` | время первого и последнего |

Если под одним именем раздавались разные модели или сборки, у пары несколько строк.

## Эталоны и выводы

Рассчитываются из замеров, поэтому их можно удалить и получить заново: `models rebuild`. Правила — в ADR-0015.

### model_references

Версии эталона. Действует строка с наибольшим `id` для модели, прежние показывают, как он уточнялся.

| Столбец | Тип | Значение |
|---|---|---|
| `id` | INTEGER, ключ | |
| `model_id` | INTEGER → `models` | |
| `created_at` | TEXT | время расчёта |
| `kind` | TEXT | `trusted` — по доверенным прогонам; `consensus` — по большинству не менее чем трёх провайдеров; `provisional` — провайдеров мало; `none` — построить нельзя |
| `inputs_sha256` | TEXT | хеш состава прогонов; не изменился — новая версия не пишется |
| `runs_count`, `providers_count` | INTEGER | сколько прогонов и провайдеров в эталоне |
| `parameters_json` | TEXT | параметры эталона |

`parameters_json`: `runs`, `providers`, `probes` (сколько проб каждого вида), `tokenizer_baseline`, `tokenizer`, `template`,
`spread` (разброс между прогонами: чем он меньше, тем точнее эталон), `metrics` (скорость, время до первого токена, доля порчи),
`logprobs_noise`, `favourite_numbers`. Для `none` пусто.

### reference_runs

Прогоны, вошедшие в версию эталона. Ключ — (`reference_id`, `run_id`).

| Столбец | Тип | Значение |
|---|---|---|
| `reference_id` | INTEGER → `model_references` | |
| `run_id` | TEXT → `runs` | |

### model_evaluations

Вывод по каждой паре этой модели на момент расчёта. Ключ — (`reference_id`, `provider`, `alias`).

| Столбец | Тип | Значение |
|---|---|---|
| `reference_id` | INTEGER → `model_references` | |
| `provider`, `alias` | TEXT | пара; к имени добавлена сборка в скобках, если само имя её не называет |
| `verdict` | TEXT | см. ниже |
| `result_json` | TEXT | основания: `evidence`, `problems`, `details`, число прогонов |

| `verdict` | Смысл |
|---|---|
| `match` | отличий от эталона не найдено |
| `serving` | модель похожа, отличается обслуживание |
| `model` | отличается модель: веса, версия или сборка |
| `unclear` | отличается и то и другое, причину не разделить |
| `differs` | расходится с предварительным эталоном, кто прав — неизвестно |
| `split` | источники расходятся, эталона нет |
| `self` | эталон построен только по этой паре |
| `unknown` | общих проб мало |

Сравнения с другими моделями не хранятся: `report` считает их при запросе.

## Версия базы

Версия записана в `PRAGMA user_version` и должна сходиться с таблицей `schema_migrations`.

### schema_migrations

| Столбец | Тип | Значение |
|---|---|---|
| `version` | INTEGER, ключ | номер шага |
| `name` | TEXT | что он сделал |
| `applied_at` | TEXT | когда; пусто — до появления истории |
| `app_version` | TEXT | какой версией программы |
| `duration_ms` | INTEGER | длительность |
| `backup` | TEXT | имя копии базы, сделанной перед обновлением |

| Схема | Что изменилось |
|---|---|
| 1 | провайдеры, модели, имена, прогоны |
| 2 | `snapshots`: полный снимок внутри базы |
| 3 | канонические имена, доверие, эталоны и выводы |
| 4 | история обновлений |
| 5 | `measurements` вместо `snapshots`, `runs.variant`, `pairs`; пустые `pair_baselines`, `baseline_runs`, `evaluations` удалены |

При переходе на схему 5 снимок, чьего файла нет на месте или файл изменён, выгружается в `from-database/` рядом с базой.
Порядок обновления и откат описаны в ADR-0016.

## Как база меняется

| Команда | Что пишет |
|---|---|
| `collect`, `scan` | до сбора `providers`, `models`, `model_aliases`, `runs` (`running`); после — `runs` (`complete` или `failed`), `measurements` и эталон модели |
| `library import` | то же для готового файла; сам файл копируется в библиотеку |
| `library trust` | `runs.trusted_source`, `runs.trust_note`, эталон |
| `library pack` | недостающие `measurements` |
| `models link` | `model_aliases`, `runs.model_id`, эталоны обеих моделей |
| `models rebuild` | эталоны всех моделей |
| `db migrate`, `db restore` | схему или всю базу, сначала делается копия |

`report`, `history`, `models list`, `consensus`, `compare`, `identify` и `db status` базу не меняют.

Запись идёт короткими транзакциями в режиме WAL, сеть и расчёты — вне их. Несколько процессов могут собирать снимки одновременно
(ADR-0017). Рядом с открытой базой лежат `-wal` и `-shm`: копировать файл базы в это время нельзя, дождитесь конца сбора.

## Примеры запросов

Открывайте базу только для чтения: `sqlite3 "file:observations.sqlite3?mode=ro"`.

```sql
-- сколько накоплено по каждой паре
SELECT pair, model, variant, complete, trusted, last_run FROM pairs ORDER BY model, provider;

-- действующие эталоны и выводы по провайдерам
SELECT m.canonical_name, r.kind, e.provider, e.alias, e.verdict
FROM model_references r
JOIN models m ON m.id = r.model_id
JOIN model_evaluations e ON e.reference_id = r.id
WHERE r.id IN (SELECT max(id) FROM model_references GROUP BY model_id)
ORDER BY 1, 3;

-- каким моделям не хватает провайдеров для консенсуса
SELECT model, count(DISTINCT provider) AS providers, sum(complete) AS runs
FROM pairs GROUP BY model HAVING providers < 3;

-- замечания у провайдера: сколько прогонов их показали
SELECT p.name, json_extract(f.value, '$.code') AS finding, count(*) AS runs
FROM runs r JOIN providers p ON p.id = r.provider_id, json_each(r.summary_json, '$.findings') f
WHERE json_extract(f.value, '$.level') <> 'info'
GROUP BY 1, 2 ORDER BY 3 DESC;

-- как уточнялся эталон модели
SELECT r.created_at, r.kind, r.runs_count, json_extract(r.parameters_json, '$.spread.numbers.median') AS spread
FROM model_references r JOIN models m ON m.id = r.model_id
WHERE m.canonical_name = 'qwen3.8-flash-next' ORDER BY r.id;
```

## Ограничения

- Меняйте базу командами программы: ручная правка `schema_migrations` или `user_version` сделает её недоступной.
- База должна лежать на локальном диске: WAL на сетевой папке не работает.
- Прежняя версия программы базу более новой схемы не откроет.
- Почти весь объём занимают ответы и вероятности токенов, в среднем 12 КБ на прогон.
- Изменения схемы — только новым шагом в `migrations.py`, с правкой этого документа. Тест сверяет его со схемой.
