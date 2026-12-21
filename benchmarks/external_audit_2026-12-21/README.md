# External audit package — 2026-12-21

This folder contains the independent audit of the structured tarot-reading pipeline and the full synthetic model-run corpus used for that audit.

## Files

- `FINAL_AUDIT.md` — scope, reproducibility notes, quantitative results, confirmed semantic failures, validator false negatives/positives, and recommended fixes.
- `model_runs.jsonl` — 16 synthetic local-model runs, including exact card IDs, orientations, positions, deterministic oracle facts, model outputs, timing, call counts, and validation flags.

## Reproduction context

- Model: `qwen3.5:9b` via local Ollama 0.40.24.
- Temperature: 0.35; context: 8192; prediction limit: 3072; thinking disabled.
- 16 generated spreads, 98 cards total, 1–14 cards per spread.
- No cloud model calls, model downloads, production database, or Telegram delivery.

## Other useful repository material

The repository also includes `REPORT_V2_2026-12-21.md`, the `benchmarks/` gold fixtures and self-audit reports, deterministic tests, and the full implementation. The published audit corpus is synthetic; it does not contain real client requests.

## Deliberately excluded

Local credentials, `.env`, private backups, local caches, and the older interactive lab log were not added to this package. The old lab log contains a personal tarot question and is not needed to reproduce the synthetic audit.
