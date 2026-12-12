# TabPFN Express 🎅🚆

**An LLM agent that knows when to check the timetable and when to call TabPFN.**

It is December 23, and the sleigh is in the workshop. Again.

“We have a rail network,” Santa says. “How hard can this be?”

He books Deutsche Bahn for the gift deliveries. The elves pack the presents into
suitcases. Rudolph, temporarily promoted to Head of Ground Logistics, opens a
spreadsheet of train arrivals.

Santa points at Berlin Hauptbahnhof. “How late have these trains actually been?”

That is a lookup. Rudolph's agent reads the recorded delays and calculates the
average. No prediction needed.

“And what about the Christmas Eve journeys whose delays we don't know yet?”

That is a prediction. The agent sends the earlier journeys to TabPFN, estimates
the missing arrival delays, and shows Santa which estimates came from which rows.

Santa studies the results. Then he adds some buffer time and calls the sleigh mechanic.

Built for [Prior Labs Advent, day 10](https://platform.priorlabs.ai/advent/day/10).
The story is fictional; the primary demo uses real historical Deutsche Bahn data.

## Run it

Requires Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), and a running
[Ollama](https://ollama.com/) instance. The local model makes the routing decision;
the Prior Labs API runs TabPFN predictions.

```bash
uv sync --python 3.12 --no-editable
ollama pull qwen3.5
# Start `ollama serve` in another terminal if Ollama is not already running.
```

Create `.env.local` using `.env.example` if you do not already have it. Set
`TABPFN_TOKEN` there using your [Prior Labs API token](https://platform.priorlabs.ai/account/api-keys).
The file is ignored by version control. `OLLAMA_MODEL` and `OLLAMA_HOST` are optional.
No OpenAI key is required.

```bash
# Lookup: exact calculation over the 800 recorded sample arrivals.
uv run --no-editable bahn-agent data/rail.csv \
  "What was the average recorded arrival delay at Berlin Hbf?"

# Prediction: the LLM chooses regression; TabPFN estimates 20 missing outcomes.
uv run --no-editable bahn-agent data/rail.csv \
  "Predict arrival delay in minutes for the held-out Christmas Eve trains." \
  --output results/christmas_eve.json

# Filter to a service that appears in the CSV.
uv run --no-editable bahn-agent data/rail.csv \
  "What was the average recorded delay for ICE 1008?"

# Decision demo: retrospective 2024 Christmas Eve buffer planning.
uv run --no-editable bahn-agent data/rail.csv \
  "Which Christmas Eve trains need extra delivery buffer?" \
  --output results/buffer_decision.json
```

The CLI prints the route, explanation, answer and prediction table. `--output`
saves the complete validated plan and results, including pre-flight checks and SHAP feature importance. Model/provider failures exit with
code 1; requests that need clarification return a clarification answer.

For the buffer question, the output also shows the exact historical mean and
median beside a ranked decision table. The decision rule starts with a 10-minute
planning buffer and raises it to the rounded-up TabPFN q90 delay estimate when
larger. This is a retrospective December 2024 exercise. The q90 is a model
quantile, not a calibrated on-time probability or a live travel guarantee.

## How it works

```text
question + one CSV
        │
        ▼
Ollama LLM → validated JSON plan
        ├── lookup      → pandas filters / aggregation → exact recorded answer
        ├── prediction  → TabPFN fit + predict         → estimates + row evidence
        └── clarify     → explain what information is missing
```

The LLM receives column types, missing counts, ranges, category examples and a few
sample rows. It first classifies the question, then builds a plan under a
route-specific JSON schema requiring explicit prediction features. Python validates
the plan and performs the calculation. The final
answer is rendered from tool results; there is no second LLM call inventing numbers.
No model-generated code is executed.

Regression returns the median point estimate, the mean, and a nominal 80% interval
(q10–q90). The same endpoints are saved as `interval_80` and `model_q10` / `model_q90`,
so interval scoring and the buffer report use the same distribution. These model
quantiles have not been calibrated on a separate validation set. Classification
returns class probabilities and confidence. Both tasks report SHAP feature importance
and each row's strongest drivers using tabpfn-client's `permutation_shap` explainer.

Before a hosted fit, pre-flight checks validate the target, task, row and feature
counts and missing query inputs. They drop constant, identifier-like and entirely
unseen categorical features, explaining each removal. Live limits are checked when
available; the client still enforces the selected hosted model's limits. The local
ceiling of 1 million training rows and 20,000 features remains in place. Structured
checks stay in `preflight`; the CLI also prints the feature drops and importance.

For another CSV, include labelled historical rows and query rows whose target is
blank. All prediction features must already be known for those query rows. The
agent does not invent a future timetable, weather, or missing target definitions.
It handles basic row selection and aggregations, not joins or arbitrary analysis.
Large category vocabularies and complicated questions may require clarification.

## Real data and evaluation

The included [rail.csv](data/rail.csv) is derived from
[piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data),
collected from the Deutsche Bahn Timetables API and published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Deutsche Bahn
and dataset maintainer `piebro`. Preparation changes and the raw-file checksum
are recorded in [rail_metadata.json](data/rail_metadata.json).

- **Grain:** one observed, noncancelled ICE arrival per stop at Berlin Hbf.
- **Context:** 800 sampled arrivals from December 1–23, 2024.
- **Query:** 20 sampled arrivals on December 24, 2024, with outcomes hidden.
- **Target:** changed arrival timestamp minus planned arrival timestamp, in minutes.
- **Default features:** service, scheduled hour/minute, weekday and day of month,
  preserving the existing chronological-backtest setup. Destination and route stop
  number are also retained in the CSV and preparation output for explicit feature
  experiments; they are not added to the default rail planner's feature set.

These are retrospective predictions for a historical Christmas Eve. The dataset
contains no live timetable, and the Santa story adds no fabricated train records.
Actual/changed timestamps, cancellations and delay proxies are excluded from model
features. Cancellations are excluded from this arrival-delay task, never counted
as on-time arrivals. Changed times are archived API observations, not independently
verified final arrival times. A small sample at one station cannot establish
performance across Germany or predict December 2026 conditions.

Rebuild the included sample (downloads one monthly Parquet file, around 60 MB):

```bash
uv run --no-editable python scripts/prepare_rail_data.py
```

The separate `rail_holdout_truth.csv` contains the masked outcomes for scoring.
It is never loaded by the agent. After generating a prediction JSON, score it with:

```bash
uv run --no-editable python scripts/evaluate.py results/christmas_eve.json
```

The scorer compares TabPFN MAE with training-only overall, service and hour median
baselines, reports the sample size, and measures empirical 80% interval coverage
when the prediction includes intervals. The recorded mean-estimate run on
the 20 Christmas Eve arrivals scored **6.81 minutes MAE** for TabPFN versus
**5.60** for the best simple baseline. The three earlier chronological folds
cover 118 arrivals: TabPFN's row-weighted MAE was **9.75** versus **6.84** for
the overall training-median baseline. It beat the best simple baseline on one
of three fold dates. See [LIVE_RESULTS.md](LIVE_RESULTS.md) for the full readout.
Those scores describe the earlier mean-estimate version in `LIVE_RESULTS.md`.
The combined version now reports the median and adds SHAP; its live quality scores
must be regenerated before claiming a performance change. The original PR's 5.89
MAE used a different feature set and is not a matched comparison with this default.
Use the ranked table as a demo of a transparent decision workflow rather than
evidence of accurate forecasts.

Run a broader chronological check on December 8, 15 and 22 using all recorded
arrivals on each day (40, 41 and 37 rows in the included sample):

```bash
uv run --no-editable python scripts/backtest.py
```

Each fold trains only on earlier recorded arrivals and reports TabPFN MAE against
the same three simple baselines, plus interval coverage. Each fold fits TabPFN and
computes uncertainty and SHAP, so it makes multiple hosted requests and uses more
quota than a point-prediction-only backtest. It needs a token in `.env.local` or the
environment.

The CSV stays local for lookups and local LLM planning. Predictions send the
selected feature columns and training target to the Prior Labs API.

## Development

```bash
uv run --no-editable pytest -q
uv run --no-editable ruff check .
uv run --no-editable ruff format --check .
```

If you edit source after installing with `--no-editable`, rebuild the local wheel
with `uv sync --no-editable --reinstall-package bahncast` before rerunning the CLI.

Tests cover deterministic lookups, routing integration, invalid plans, leakage
checks, regression, classification, provider errors, and rail-data preparation.
They use test doubles at external model boundaries and require no tokens.
