"""Download a single public monthly archive and create a small temporal backtest CSV."""

import hashlib
import json
from pathlib import Path

import httpx
import pandas as pd
import pyarrow.parquet as pq

from predictive_agent.rail_data import FEATURES, TARGET, prepare_rail

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main/"
    "monthly_processed_data/data-2024-12.parquet"
)


def main():
    raw_path = ROOT / "data/raw/db-2024-12.parquet"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        partial = raw_path.with_suffix(".part")
        with httpx.stream("GET", URL, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        partial.replace(raw_path)
    columns = [
        "id",
        "station_name",
        "train_type",
        "train_number",
        "final_destination_station",
        "train_line_station_num",
        "arrival_is_canceled",
        "arrival_planned_time",
        "arrival_change_time",
    ]
    parts = []
    for batch in pq.ParquetFile(raw_path).iter_batches(batch_size=100_000, columns=columns):
        frame = batch.to_pandas()
        selected = frame.loc[
            frame["station_name"].isin(["Berlin Hbf", "Berlin Hauptbahnhof"])
            & frame["train_type"].eq("ICE")
        ]
        if not selected.empty:
            parts.append(selected)
    if not parts:
        raise ValueError("No Berlin Hbf ICE rows found in archive.")
    clean = prepare_rail(pd.concat(parts, ignore_index=True))
    boundary = "2024-12-24"
    history = clean.loc[clean["scheduled_arrival"] < boundary]
    train = history.sample(n=min(800, len(history)), random_state=10).sort_values(
        "scheduled_arrival"
    )
    later = clean.loc[
        (clean["scheduled_arrival"] >= boundary) & (clean["scheduled_arrival"] < "2024-12-25")
    ]
    query = later.sample(n=min(20, len(later)), random_state=10).sort_values("scheduled_arrival")
    if len(train) < 10 or query.empty:
        raise ValueError("Not enough rows for the temporal backtest.")
    query[["stop_id", TARGET]].to_csv(ROOT / "data/rail_holdout_truth.csv", index=False)
    hidden = query.copy()
    hidden[TARGET] = float("nan")
    pd.concat([train, hidden], ignore_index=True).to_csv(ROOT / "data/rail.csv", index=False)
    metadata = {
        "source": "piebro/deutsche-bahn-data; original data: Deutsche Bahn Timetables API",
        "source_url": URL,
        "license": "CC BY 4.0",
        "attribution_url": "https://huggingface.co/datasets/piebro/deutsche-bahn-data",
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "timezone": "Europe/Berlin local time, as published; no timezone conversion",
        "scope": "Noncancelled ICE arrivals at Berlin Hbf with planned and changed timestamps",
        "target": "Changed arrival minus planned arrival, in minutes; negative means early",
        "features": FEATURES,
        "training_rows": len(train),
        "query_rows": len(query),
        "random_seed": 10,
        "cutoff": boundary,
        "eligible_rows": len(clean),
        "training_start": train["scheduled_arrival"].min(),
        "training_end": train["scheduled_arrival"].max(),
        "query_start": query["scheduled_arrival"].min(),
        "query_end": query["scheduled_arrival"].max(),
        "changes": "Station/type filtering, cancellation/missing timestamp exclusion, stop-ID "
        "deduplication, destination and route-stop extraction, scheduled-hour/minute, weekday and day-of-month derivation, "
        "temporal split, deterministic "
        "sampling, query outcome masking. Truth is stored separately for evaluation.",
        "limitations": "Retrospective backtest, not live data. Changed timestamps are archived "
        "API observations, not independently verified final arrivals. One station, "
        "one month, selected observed noncancelled stops; not representative of "
        "all German trains. Cancellations are excluded, never labelled on time.",
    }
    (ROOT / "data/rail_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {len(train)} training and {len(query)} held-out arrivals in data/rail.csv")


if __name__ == "__main__":
    main()
