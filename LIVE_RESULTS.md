# Live agent and backtest check — December 10, 2026

Run with `qwen3.5:latest` in Ollama, `tabpfn-client==0.11.4`, the included
`data/rail.csv`, and the Prior Labs hosted default model. The API key is not
stored in this repository. Model versions and server defaults can change, so
these are results of this run rather than a performance guarantee.

These recorded results predate the median-estimate / SHAP integration. They remain
historical evidence, not fresh scores for the combined code.

## End-to-end routing

- Recorded-data question: “What was the average recorded arrival delay at Berlin
  Hbf?” Routed to lookup, returned exactly **8.975 minutes**, and did not call
  TabPFN.
- Decision question: “Which Christmas Eve trains need extra delivery buffer?”
  Routed to regression, selected `arrival_delay_minutes`, predicted all 20 masked
  December 24, 2024 arrivals, and produced q10/q90 model quantiles. The
  10-minute baseline plus q90 rule recommended extra buffer for 17 trains.

The live planner initially added a redundant filter on the missing target and
a constant station feature. The planner now removes target filters and uses the
five documented schedule-time rail features before execution; regression also
rejects target filters at its boundary. Two tests cover this correction.

## Retrospective scores

| Holdout date | Earlier training rows | Holdout rows | TabPFN MAE | Overall median MAE | Service median MAE | Hour median MAE |
|---|---:|---:|---:|---:|---:|---:|
| Dec 8 | 212 | 40 | 10.87 | 5.65 | 14.89 | 5.38 |
| Dec 15 | 445 | 41 | 10.07 | 10.37 | 10.59 | 10.49 |
| Dec 22 | 717 | 37 | 8.19 | 4.22 | 8.70 | 4.59 |
| Dec 24 | 800 | 20 | 6.81 | 5.60 | 6.10 | 5.63 |

Across the three earlier folds (118 rows), row-weighted TabPFN MAE was **9.75
minutes**, versus **6.84** for the overall training median. TabPFN beat the best
simple baseline on one of three fold dates. The December 24 sample is a separate
20-row final holdout and is not included in that 118-row summary.

On the 20 December 24 arrivals, 19 recorded delays were no larger than their
TabPFN q90 estimate. The suggested buffer covered 19, versus 17 under a flat
10-minute buffer. This is a tiny retrospective sample; q90 coverage has not been
calibrated and the extra buffer has a cost. It does not establish a general
benefit for real-world delivery planning.

Run the same checks with:

```bash
uv run --no-editable bahn-agent data/rail.csv \
  "What was the average recorded arrival delay at Berlin Hbf?"
uv run --no-editable bahn-agent data/rail.csv \
  "Which Christmas Eve trains need extra delivery buffer?" \
  --output results/buffer_decision.json
uv run --no-editable python scripts/evaluate.py results/buffer_decision.json
uv run --no-editable python scripts/backtest.py
```

The rail data contains archived changed times rather than independently verified
final arrival times. Cancellations are excluded. None of these rows are live 2026
trains.
