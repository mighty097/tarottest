# Structured quality stress test — 22 декабря 2026 (итерация 22)

- Синтетических сценариев: **25**; успешно выполнено: **25**.
- Схем: **5**, по 5 прогонов на схему.
- Seed: `20261221`; карты выбирались случайно без повторов внутри расклада.
- Writer: `qwen3.5:9b`; независимый critic: `gemma4:12b`; temperature `0.35`.
- Совпадение ID/ориентаций: **25/25**.
- Всего модельных вызовов: **142**.
- Время: median **256.5 с**, max **1255.1 с**.
- Источники данных: только синтетические вопросы и локальный каталог колоды.
- Не использовались Telegram, клиентская БД, личные расклады или внешние endpoints.

## Результаты по сценариям

| ID | Схема | Карт | Сек. | Calls | ID/orientation | Blocker | Review | Error |
|---|---|---:|---:|---:|---|---:|---:|---|
| sq01_three_ppf | three_ppf | 3 | 47.3 | 2 | OK | 0 | 0 | — |
| sq02_three_ppf | three_ppf | 3 | 42.0 | 2 | OK | 0 | 0 | — |
| sq03_three_ppf | three_ppf | 3 | 183.6 | 6 | OK | 0 | 2 | — |
| sq04_three_ppf | three_ppf | 3 | 203.6 | 6 | OK | 0 | 0 | — |
| sq05_three_ppf | three_ppf | 3 | 172.0 | 6 | OK | 0 | 4 | — |
| sq06_career_5 | career_5 | 5 | 237.8 | 6 | OK | 0 | 1 | — |
| sq07_career_5 | career_5 | 5 | 225.9 | 6 | OK | 0 | 0 | — |
| sq08_career_5 | career_5 | 5 | 651.5 | 6 | OK | 0 | 1 | — |
| sq09_career_5 | career_5 | 5 | 1255.1 | 6 | OK | 4 | 0 | — |
| sq10_career_5 | career_5 | 5 | 227.4 | 6 | OK | 0 | 2 | — |
| sq11_relationship_7 | relationship_7 | 7 | 237.2 | 6 | OK | 0 | 2 | — |
| sq12_relationship_7 | relationship_7 | 7 | 243.3 | 6 | OK | 0 | 0 | — |
| sq13_relationship_7 | relationship_7 | 7 | 242.5 | 6 | OK | 0 | 1 | — |
| sq14_relationship_7 | relationship_7 | 7 | 272.1 | 6 | OK | 2 | 3 | — |
| sq15_relationship_7 | relationship_7 | 7 | 254.8 | 6 | OK | 0 | 2 | — |
| sq16_celtic_cross | celtic_cross | 10 | 334.3 | 6 | OK | 0 | 6 | — |
| sq17_celtic_cross | celtic_cross | 10 | 256.5 | 6 | OK | 2 | 3 | — |
| sq18_celtic_cross | celtic_cross | 10 | 326.8 | 6 | OK | 0 | 3 | — |
| sq19_celtic_cross | celtic_cross | 10 | 293.5 | 6 | OK | 0 | 1 | — |
| sq20_celtic_cross | celtic_cross | 10 | 279.3 | 6 | OK | 0 | 0 | — |
| sq21_year_12 | year_12 | 13 | 277.9 | 6 | OK | 0 | 2 | — |
| sq22_year_12 | year_12 | 13 | 312.9 | 6 | OK | 0 | 1 | — |
| sq23_year_12 | year_12 | 13 | 357.3 | 6 | OK | 2 | 1 | — |
| sq24_year_12 | year_12 | 13 | 321.6 | 6 | OK | 4 | 1 | — |
| sq25_year_12 | year_12 | 13 | 348.0 | 6 | OK | 2 | 3 | — |

## Классы флагов

- `independent_audit_review`: 26
- `independent_audit_unresolved`: 8
- `position_alignment`: 13
- `position_causality`: 8
- `story_evidence_missing`: 95

## Severity

- `blocker`: 16
- `info`: 95
- `review`: 39

## Ограничения

- Это стресс-тест синтетической выборки, а не доказательство качества на реальных пользовательских вопросах.
- Флаги critic и deterministic validator требуют ручной классификации: ошибка, допустимый нюанс или ложное срабатывание.
- Совпадение ID/ориентаций подтверждает только структурную корректность.
- Автоотправка не включалась; результаты не записывались в пользовательскую БД.
