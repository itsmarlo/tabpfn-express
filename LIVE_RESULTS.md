# TabPFN-4 experiments · December 25, 2026

All three experiments used the hosted `v4_default` alias with `tabpfn-client==0.11.4`.
The original mean results come from [the prior run](https://github.com/itsmarlo/tabpfn-express/blob/4bf5ef8/benchmark_scores.json).
The alias can change over time. [Download all scores](benchmark_experiments.json)
or [just the CLI default on the original stops](benchmark_scores.json).

## Which change helped?

The tables report mean absolute error in minutes, weighted by arrival count.
Each training window ends before the day being scored. We first changed the
point estimate to the median, then used every eligible earlier arrival in the
December archive, then added four prior-week features. The three baselines use
the same history as each model. Missing service or hour groups fall back to the
overall training median.

| Test stops | Model | TabPFN-4 | Overall median | Service median | Hour median |
|---|---|---:|---:|---:|---:|
| Original 118 | Sample mean | 9.77 | 6.84 | 11.45 | 6.91 |
| Original 118 | Sample median | 7.03 | 6.84 | 11.45 | 6.91 |
| Original 118 | Expanded median | 6.95 | 6.94 | 8.35 | 6.75 |
| Original 118 | Expanded + prior week | 6.88 | 6.94 | 8.35 | 6.75 |
| All 592 | Sample median | 7.34 | 7.18 | 10.28 | 7.32 |
| All 592 | Expanded median | 7.10 | 7.23 | 8.31 | 7.24 |
| All 592 | Expanded + prior week | 7.15 | 7.23 | 8.31 | 7.24 |
| Christmas Eve 20 | Sample mean | 6.77 | 5.60 | 6.10 | 5.63 |
| Christmas Eve 20 | Sample median | 5.35 | 5.60 | 6.10 | 5.63 |
| Christmas Eve 20 | Expanded median | 6.15 | 5.60 | 8.10 | 5.65 |
| Christmas Eve 20 | Expanded + prior week | 6.11 | 5.60 | 8.10 | 5.65 |

Switching to the median cut error by 28% on the original 118 stops.
For the larger test, the expanded schedule-only configuration beat the best
aggregate baseline by 1.9%. Adding prior-week features narrowed that lead to 1.2%.

## Variation by date

The first three rows cover all eligible arrivals on those dates. The December 24
row uses the original 20 masked stops. The expanded baseline column shows the
lowest of the three baseline errors for each date, chosen after scoring.

| December 2024 | Sample / expanded training rows | Test rows | Sample median model | Expanded median model | With prior week | Best expanded baseline |
|---|---:|---:|---:|---:|---:|---:|
| Dec 8 | 212 / 1,192 | 165 | 8.83 | 8.02 | 8.36 | 8.04 |
| Dec 15 | 445 / 2,408 | 212 | 9.53 | 9.17 | 9.31 | 9.27 |
| Dec 22 | 717 / 3,876 | 215 | 4.03 | 4.35 | 4.09 | 4.22 |
| Dec 24 | 800 / 4,322 | 20 | 5.35 | 6.15 | 6.11 | 5.60 |

The original 118 stops are included in the 592. The latter are three dates
at one station, so consecutive trains can share a disruption. We inspected
Christmas Eve throughout development. A new period is needed to assess how
well any selected configuration generalizes.

## Buffer decisions

The agent takes the greater of 10 minutes and the rounded-up predicted q90.
Coverage counts delays within the allocated time. Historical p90 uses the
rounded-up 90th percentile of each fold's earlier observations.

| Policy | Earlier 592 covered | Mean minutes | Dec 24 covered | Mean minutes |
|---|---:|---:|---:|---:|
| Fixed 10 minutes | 469 | 10.00 | 17 | 10.00 |
| Expanded historical p90 | 569 | 36.75 | 19 | 32.00 |
| Sample median model | 556 | 30.20 | 19 | 17.80 |
| Expanded median model | 556 | 28.36 | 20 | 21.60 |
| Expanded + prior week | 546 | 25.83 | 20 | 20.40 |

On the 592 arrivals, the extra features reduced mean allocated time by
2.53 minutes per train and left 10 additional delays uncovered. These
quantiles have no separate calibration. The retrospective data excludes
cancellations and uses archived changed arrival times as outcome proxies.

## Reproduction and agent checks

See the [README commands](README.md#reproduce-the-comparisons).
In the experiment JSON, `median`, `expanded` and `features` use the original
stops plus Christmas Eve. The `full-` prefix selects all arrivals on the
three earlier dates. The original 800 training IDs are in
[original_sample_ids.csv](data/original_sample_ids.csv).

The CLI used local Ollama `qwen3.5:latest`. Berlin Hbf and ICE 1008 routed to
lookups. Their means changed from 8.975 and 29.333 minutes to 9.972 and 12.826
after expansion. Both prediction prompts target `arrival_delay_minutes`.
