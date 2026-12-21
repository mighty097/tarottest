# v2 self-audit field benchmark — 2026-12-21

Локальный Ollama; только qwen3.5:9b; температура 0.35; num_ctx=8192; num_predict=3072; keep_alive=30m.
10 реальных вызовов: 5 gold-сценариев × extended/minimal schema. Варианты чередуются по порядку.

| Вариант | Успешные ответы | Медиана, мс | Максимум, мс | Средние prompt tokens | Средние output tokens | Средние self-audit chars |
|---|---:|---:|---:|---:|---:|---:|
| extended | 5/5 | 46532.66 | 76934.08 | 2231.6 | 1195.2 | 698.4 |
| minimal | 5/5 | 35348.0 | 47988.97 | 2218.6 | 786.6 | 0 |

## Per-call details

| Сценарий | Карт | Вариант | Время, мс | Prompt | Output | Ответ, символы | ID/orientation |
|---|---:|---|---:|---:|---:|---:|---|
| g05_two_pairs_silent | 5 | extended | 40215.83 | 1637 | 753 | 2507 | OK |
| g05_two_pairs_silent | 5 | minimal | 26816.05 | 1624 | 525 | 1860 | OK |
| g09_triple_tens | 5 | extended | 39070.6 | 1634 | 826 | 3072 | OK |
| g09_triple_tens | 5 | minimal | 26280.72 | 1621 | 510 | 1868 | OK |
| g01_horseshoe7_two_threes | 7 | extended | 46532.66 | 1960 | 1032 | 3525 | OK |
| g01_horseshoe7_two_threes | 7 | minimal | 35348.0 | 1947 | 693 | 2452 | OK |
| g02_tree10_clarifier_11 | 11 | extended | 60158.02 | 2700 | 1472 | 4992 | OK |
| g02_tree10_clarifier_11 | 11 | minimal | 46081.93 | 2687 | 1024 | 3695 | OK |
| g12_year13_clarifier_14 | 14 | extended | 76934.08 | 3227 | 1893 | 6255 | OK |
| g12_year13_clarifier_14 | 14 | minimal | 47988.97 | 3214 | 1181 | 4538 | OK |

Raw responses: `benchmarks/v2_self_audit_benchmark_2026-12-21.jsonl`

Среда: Ollama 0.40.24, локальная модель `qwen3.5:9b` (7.6 GB, NVFP4; metadata context length 262144, в тесте явно задано 8192). Вызовы шли на локальный Ollama endpoint; облачные модели и скачивание моделей не использовались.

## Decision for the production schema

- Keep `position_fit` only as a compact triage hint (`fit` / `tension` / `unclear`). It is explicitly not treated as proof; any `tension` or `unclear` value creates a human-review flag.
- Remove `position_reason`: the explanations are verbose and largely restate the generated interpretation. The extended variant added about 408 output tokens and roughly 11 seconds at the median across these five paired scenarios; the extra prose did not provide independent evidence.
- Remove `uncertainties`: it was populated only in the 14-card extended response and overlapped with position-fit warnings.
- Remove `ending_target`: none of the five selected gold spreads exercised the `what_ends` position, so this field had no measured benefit here; its previous lexical reconciliation also produced false positives.
- The 10 calls check JSON/identity structure and latency, not literary or interpretive quality. A person must still judge the generated prose. The five-scenario sample is small and not a model-quality benchmark.

The production schema now requests `position_fit` but does not request `position_reason`, `ending_target`, or `uncertainties`.
