# Structured quality stress test — 21 декабря 2026

- Синтетических сценариев: **25**; успешно выполнено: **25**.
- Схем: **5**, по 5 прогонов на схему.
- Seed: `20261221`; карты выбирались случайно без повторов внутри расклада.
- Writer: `qwen3.5:9b`; независимый critic: `gemma4:12b`; temperature `0.35`.
- Совпадение ID/ориентаций: **25/25**.
- Всего модельных вызовов: **100**.
- Время: median **195.8 с**, max **334.1 с**.
- Источники данных: только синтетические вопросы и локальный каталог колоды.
- Не использовались Telegram, клиентская БД, личные расклады или внешние endpoints.

## Результаты по сценариям

| ID | Схема | Карт | Сек. | Calls | ID/orientation | Blocker | Review | Error |
|---|---|---:|---:|---:|---|---:|---:|---|
| sq01_three_ppf | three_ppf | 3 | 110.9 | 4 | OK | 3 | 0 | — |
| sq02_three_ppf | three_ppf | 3 | 106.8 | 4 | OK | 2 | 0 | — |
| sq03_three_ppf | three_ppf | 3 | 107.7 | 4 | OK | 2 | 2 | — |
| sq04_three_ppf | three_ppf | 3 | 100.7 | 4 | OK | 2 | 1 | — |
| sq05_three_ppf | three_ppf | 3 | 126.6 | 4 | OK | 3 | 2 | — |
| sq06_career_5 | career_5 | 5 | 136.7 | 4 | OK | 1 | 1 | — |
| sq07_career_5 | career_5 | 5 | 142.7 | 4 | OK | 2 | 0 | — |
| sq08_career_5 | career_5 | 5 | 176.2 | 4 | OK | 2 | 0 | — |
| sq09_career_5 | career_5 | 5 | 319.7 | 4 | OK | 1 | 1 | — |
| sq10_career_5 | career_5 | 5 | 334.1 | 4 | OK | 2 | 2 | — |
| sq11_relationship_7 | relationship_7 | 7 | 260.8 | 4 | OK | 2 | 1 | — |
| sq12_relationship_7 | relationship_7 | 7 | 279.0 | 4 | OK | 1 | 1 | — |
| sq13_relationship_7 | relationship_7 | 7 | 280.1 | 4 | OK | 2 | 0 | — |
| sq14_relationship_7 | relationship_7 | 7 | 177.8 | 4 | OK | 2 | 2 | — |
| sq15_relationship_7 | relationship_7 | 7 | 153.3 | 4 | OK | 1 | 1 | — |
| sq16_celtic_cross | celtic_cross | 10 | 217.4 | 4 | OK | 4 | 3 | — |
| sq17_celtic_cross | celtic_cross | 10 | 195.8 | 4 | OK | 3 | 4 | — |
| sq18_celtic_cross | celtic_cross | 10 | 180.0 | 4 | OK | 2 | 1 | — |
| sq19_celtic_cross | celtic_cross | 10 | 176.8 | 4 | OK | 0 | 2 | — |
| sq20_celtic_cross | celtic_cross | 10 | 208.6 | 4 | OK | 2 | 1 | — |
| sq21_year_12 | year_12 | 13 | 201.3 | 4 | OK | 0 | 0 | — |
| sq22_year_12 | year_12 | 13 | 279.6 | 4 | OK | 5 | 0 | — |
| sq23_year_12 | year_12 | 13 | 247.4 | 4 | OK | 2 | 0 | — |
| sq24_year_12 | year_12 | 13 | 232.9 | 4 | OK | 5 | 0 | — |
| sq25_year_12 | year_12 | 13 | 235.2 | 4 | OK | 3 | 0 | — |

## Классы флагов

- `card_distribution_claim`: 1
- `independent_audit_unresolved`: 46
- `position_alignment`: 24
- `soft_total_length`: 8
- `story_evidence_missing`: 95
- `synthesis_causality`: 8

## Severity

- `blocker`: 54
- `info`: 103
- `review`: 25

## Ограничения

- Это стресс-тест синтетической выборки, а не доказательство качества на реальных пользовательских вопросах.
- Флаги critic и deterministic validator требуют ручной классификации: ошибка, допустимый нюанс или ложное срабатывание.
- Совпадение ID/ориентаций подтверждает только структурную корректность.
- Автоотправка не включалась; результаты не записывались в пользовательскую БД.

## Post-run revalidation with the final deterministic rules

The 25 model runs above are a baseline: they were executed before the final expansion of the synthesis-causality and reverse-order prevalence rules. The stored outputs were then rechecked offline with the current validators; no model calls or user data were involved in this second pass.

- The current synthesis rule identifies causal constructions in **17/25** synthesis fields. The baseline run had flagged 8; **9 additional** cases were missed by the older pattern and are now covered by the expanded rule and regression tests.
- Adding those 9 newly detected causal blockers to the baseline's 54 blockers gives **at least 63 blocker findings** under the current deterministic rules. The number of scenarios with at least one blocker rises from 23/25 baseline to **24/25** after revalidation; `sq21_year_12` remains the only scenario without a blocker (it still has info notices).
- Distribution revalidation found one unsupported suit-prevalence claim, already present in the baseline flags: `sq11_relationship_7`, quills 2/5 minor cards.
- Reverse-order prevalence tests now cover constructions such as `Перья доминируют`, `Старшие арканы доминируют`, and `Придворные карты преобладают`; the baseline model run itself was not repeated after this code change.
- A bare bold thesis, a dangling position sentence, a sanitized fallback placeholder, and a failed targeted repair now block sending.
- Final code checks after these changes: `211 passed`, Ruff passed, mypy passed for 27 source files, and `git diff --check` passed.

The post-run pass changes validator coverage, not the underlying model text. It does not convert the benchmark into an expert-quality evaluation; 24/25 scenarios have at least one blocker under the current rules.
