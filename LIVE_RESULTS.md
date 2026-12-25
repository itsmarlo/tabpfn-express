# TabPFN-4 live evaluation · December 25, 2026

The agent ran locally with Ollama `qwen3.5:latest` and the included rail CSV.
The hosted regression runs used `tabpfn-client==0.11.4` with the explicit
`v4_default` alias. Prior Labs may update the checkpoint behind that alias.
[Full precision scores](benchmark_scores.json) include the requested model for each date.

## Routing checks

Both historical questions used the lookup route. The mean delay was 8.975 minutes
at Berlin Hbf and 29.3333 minutes for ICE 1008. Both the direct Christmas Eve
prediction and the buffer question selected regression on `arrival_delay_minutes`.
They scored identically on the same 20 masked rows, counted once below.

## Delay errors in minutes

Each fold uses only earlier arrivals. The service and scheduled-hour baselines
fall back to the overall training median for unseen groups. Lower MAE is better.

| December 2024 | Training | Held out | TabPFN-4 MAE | Overall median | Service median | Hour median |
|---|---:|---:|---:|---:|---:|---:|
| Dec 8 | 212 | 40 | 10.95 | 5.65 | 14.89 | 5.38 |
| Dec 15 | 445 | 41 | 10.04 | 10.37 | 10.59 | 10.49 |
| Dec 22 | 717 | 37 | 8.18 | 4.22 | 8.70 | 4.59 |
| Dec 24 | 800 | 20 | 6.77 | 5.60 | 6.10 | 5.63 |

Across the first 118 arrivals, row-weighted MAE was 9.77 minutes for TabPFN-4
and 6.84 for the overall median. December 24 is a separate holdout.

## Buffer decisions

An arrival is covered when its recorded delay fits within the allocated time.
The model policy rounds each predicted q90 up to whole minutes and allows at
least 10 minutes. Historical p90 uses the rounded-up 90th percentile of earlier
delays for every train on the date.

| Date | Fixed 10 min covered | Historical p90 covered | Historical minutes | Model policy covered | Model mean minutes |
|---|---:|---:|---:|---:|---:|
| Dec 8 | 33/40 | 40/40 | 30 | 39/40 | 36.18 |
| Dec 15 | 29/41 | 39/41 | 31 | 38/41 | 31.07 |
| Dec 22 | 32/37 | 37/37 | 30 | 35/37 | 26.92 |
| Dec 24 | 17/20 | 19/20 | 27 | 19/20 | 17.80 |

On Christmas Eve the agent increased 17 buffers and allocated 184 fewer minutes
in total than historical p90 at equal coverage. Across the earlier folds it
allocated more time on average and covered four fewer arrivals. These small
samples do not establish a general advantage or calibrated q90 coverage.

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
