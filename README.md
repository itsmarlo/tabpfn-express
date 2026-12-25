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

## Santa’s Railway Control Room

Run the Streamlit app from the repository root with Python 3.12 or 3.13 and
[uv](https://docs.astral.sh/uv/). The saved examples work without Ollama or an
API key. The first command also refreshes older non-editable installations.

```bash
uv sync --frozen --python 3.12 --no-editable --reinstall-package bahncast
uv run --frozen --no-editable streamlit run app.py --server.address 127.0.0.1
```

Open [the local control room](http://127.0.0.1:8501) or follow the terminal URL.

1. Choose the Berlin Hbf average under **Ask the dispatcher**. The route explains
   why pandas can answer from recorded delays. Expand the plan to see the filter.
2. Select the Christmas Eve buffer question. The board ranks 20 masked arrivals
   by planned buffer. Each green band spans TabPFN-4’s q10 to q90 estimates.
   The dot marks the median and the red line marks the buffer, all in minutes.
3. Move **Risk tolerance** from 0 (q90) toward 100 (median). The app blends
   those two times, rounds up and keeps a 10-minute minimum. The slider changes
   the plan without calling a model. Its value is not a probability.
4. Click **Reveal actual outcomes** to join the separate holdout file by stop ID.
   Diamonds show recorded delays. The saved run covers 20/20 at 0 and 17/20
   at 100. Try other settings, hide outcomes again or download the current plan.
   Only revealed downloads include recorded delays.

**Saved run** replays [recorded agent responses](data/control_room.json) on
the bundled December 2024 data. **Ask a new question…** runs the agent on
the same CSV using the live setup below. Live predictions consume Prior Labs
quota. Live refers to model execution, and the timetable remains historical.
Keep the app local when using your credentials.

## Live agent and CLI

Requires Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), and a running
[Ollama](https://ollama.com/) instance. The local model makes the routing decision;
the Prior Labs API runs TabPFN-4 for both regression and classification.
Prediction JSON records the requested model alias (`v4_default`).
Both estimators use `create_default_for_version("v4")` with the locked client.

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
# Lookup: exact calculation over the 4,322 recorded arrivals.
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
saves the complete validated plan and results. Model/provider failures exit with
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

TabPFN regression returns the predictive median for absolute-error scoring. Classification uses `TabPFNClassifier`
and returns probabilities when the CSV has a suitable categorical target. The rail
demo uses regression: predicted minutes are not calibrated probabilities of delay.
Before a hosted fit, the executor checks the selected target, task, feature count,
training row count and whether query feature values are missing. It reports these
checks in `preflight`. The local ceiling is 1 million training rows and 20,000
features; the client validates the selected hosted model's current limits, which
may be stricter. See the [client size-limit documentation](https://github.com/PriorLabs/tabpfn-client#size-limitations).
When supported, regression rows include q10 and q90 model quantiles. They have not
been calibrated on a separate validation set.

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
- **Context:** 4,322 eligible arrivals before December 24 in the December 2024 archive, including one scheduled on November 30.
- **Query:** 20 sampled arrivals on December 24, 2024, with outcomes hidden.
- **Target:** changed arrival timestamp minus planned arrival timestamp, in minutes.
- **Features:** service, scheduled hour/minute, weekday, day of month and four prior-week summaries.

At midnight before each travel day, the agent can use the previous seven calendar
days of observed service counts, median delays, shares of delays over 10 minutes
and station-wide median delay at the scheduled hour. Preparation excludes trains
whose changed arrival time reaches or crosses that midnight. Unseen services get
a count of zero and missing statistics. Backtests rebuild features after masking
each fold. The archive has no separate timestamp for when each update was received,
so changed arrival time is our proxy for availability.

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

### What improved with TabPFN-4?

We switched the point forecast from the mean to the median because the benchmark
scores mean absolute error (MAE). Lower is better. Each row below uses the same
test stops as the other rows in its column. The 118 original arrivals are a subset
of the 592 arrivals on December 8, 15 and 22. Christmas Eve is separate.

| Configuration | Original 118 | All 592 | Christmas Eve 20 |
|---|---:|---:|---:|
| Original sample, mean | 9.77 | — | 6.77 |
| Original sample, median | 7.03 | 7.34 | **5.35** |
| Expanded history, median | 6.95 | **7.10** | 6.15 |
| Expanded history, median + prior week (CLI default) | 6.88 | 7.15 | 6.11 |
| Best simple baseline with expanded history | **6.75** | 7.23 | 5.60 |

**The expanded schedule-only model had the lowest MAE across all 592 stops.**
Both expanded models beat the overall, service and hour medians on that group.
The four historical features helped on the original 118 stops but raised MAE by
0.05 minutes on the larger group. With only three dates, these small differences
may not persist. The original median model won on the 20 Christmas Eve stops,
which we revisited during development.

### Would Santa have had enough time?

On Christmas Eve the default agent increased 12 of 20 buffers. It covered all
20 delays while allocating 232 fewer minutes in total than the historical p90.
The larger evaluation shows the trade-off between coverage and time reserved.

| Policy | Christmas Eve covered | Mean minutes | All three earlier dates covered | Mean minutes |
|---|---:|---:|---:|---:|
| Fixed 10 minutes | 17/20 | 10.00 | 469/592 | 10.00 |
| Training p90 rounded up | 19/20 | 32.00 | 569/592 | 36.75 |
| Default TabPFN-4 q90, minimum 10 | 20/20 | 20.40 | 546/592 | 25.83 |

[Full results and methodology](LIVE_RESULTS.md) · [Machine-readable experiments](benchmark_experiments.json)

### Reproduce the comparisons

Each command makes hosted predictions. By default the script scores the original
40, 41 and 37 arrivals on each date. Add `--all` to any command for 165, 212 and
215 arrivals instead. Omit `--eve` to skip the separate Christmas Eve evaluation.

```bash
uv run --no-editable python scripts/backtest.py --sample --schedule-only --eve
uv run --no-editable python scripts/backtest.py --schedule-only --eve
uv run --no-editable python scripts/backtest.py --eve
```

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
