# Structured quality stress test — 22 декабря 2026 (итерация 22)

- Синтетических сценариев: **11**; успешно выполнено: **11**.
- Схем: **5**, по 5 прогонов на схему.
- Seed: `20261221`; карты выбирались случайно без повторов внутри расклада.
- Writer: `qwen3.5:9b`; независимый critic: `gemma4:12b`; temperature `0.35`.
- Совпадение ID/ориентаций: **11/11**.
- Всего модельных вызовов: **62**.
- Время: median **285.0 с**, max **352.5 с**.
- Источники данных: только синтетические вопросы и локальный каталог колоды.
- Не использовались Telegram, клиентская БД, личные расклады или внешние endpoints.

## Результаты по сценариям

| ID | Схема | Карт | Сек. | Calls | ID/orientation | Blocker | Review | Error |
|---|---|---:|---:|---:|---|---:|---:|---|
| sq15_relationship_7 | relationship_7 | 7 | 281.4 | 6 | OK | 0 | 2 | — |
| sq16_celtic_cross | celtic_cross | 10 | 232.0 | 4 | OK | 0 | 2 | — |
| sq17_celtic_cross | celtic_cross | 10 | 299.0 | 6 | OK | 0 | 4 | — |
| sq18_celtic_cross | celtic_cross | 10 | 262.0 | 6 | OK | 2 | 3 | — |
| sq19_celtic_cross | celtic_cross | 10 | 279.5 | 6 | OK | 0 | 1 | — |
| sq20_celtic_cross | celtic_cross | 10 | 298.3 | 6 | OK | 1 | 0 | — |
| sq21_year_12 | year_12 | 13 | 325.6 | 6 | OK | 0 | 4 | — |
| sq22_year_12 | year_12 | 13 | 285.0 | 6 | OK | 0 | 2 | — |
| sq23_year_12 | year_12 | 13 | 322.9 | 6 | OK | 0 | 2 | — |
| sq24_year_12 | year_12 | 13 | 212.3 | 4 | OK | 0 | 0 | — |
| sq25_year_12 | year_12 | 13 | 352.5 | 6 | OK | 0 | 4 | — |

## Классы флагов

- `independent_audit_review`: 16
- `independent_audit_unavailable`: 1
- `independent_audit_unresolved`: 1
- `position_alignment`: 8
- `position_causality`: 1
- `story_evidence_missing`: 63

## Severity

- `blocker`: 3
- `info`: 63
- `review`: 24

## Ограничения

- Это стресс-тест синтетической выборки, а не доказательство качества на реальных пользовательских вопросах.
- Флаги critic и deterministic validator требуют ручной классификации: ошибка, допустимый нюанс или ложное срабатывание.
- Совпадение ID/ориентаций подтверждает только структурную корректность.
- Автоотправка не включалась; результаты не записывались в пользовательскую БД.
