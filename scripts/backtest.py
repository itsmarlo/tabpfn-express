"""Repeated chronological rail backtest; each fold uses only earlier arrivals."""

import argparse
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from predictive_agent.agent import Plan
from predictive_agent.evaluation import evaluate_result
from predictive_agent.prediction import predict
from predictive_agent.rail_data import FEATURES, SCHEDULE, TARGET, add_history

ROOT = Path(__file__).resolve().parents[1]
FOLD_DATES = ("2024-12-08", "2024-12-15", "2024-12-22")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use original 800-row history")
    parser.add_argument("--all", action="store_true", help="Score every arrival on fold dates")
    parser.add_argument("--eve", action="store_true", help="Include the separate Dec 24 holdout")
    parser.add_argument("--schedule-only", action="store_true", help="Disable historical features")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env.local", override=False)
    source = pd.read_csv(ROOT / "data/rail.csv")
    recorded = source.loc[source[TARGET].notna()].copy()
    ids = pd.read_csv(ROOT / "data/original_sample_ids.csv")["stop_id"]
    if not set(ids).issubset(recorded["stop_id"]):
        raise ValueError("Missing original benchmark stops.")
    results = []
    for day in FOLD_DATES + (("2024-12-24",) if args.eve else ()):
        history = recorded.loc[recorded["travel_date"] < day]
        candidates = recorded.loc[recorded["travel_date"] == day]
        if args.sample:
            history = history.loc[history["stop_id"].isin(ids)]
        if day == "2024-12-24":
            candidates = source.loc[source[TARGET].isna()]
        elif not args.all:
            candidates = candidates.loc[candidates["stop_id"].isin(ids)]
        if len(history) < 10 or candidates.empty:
            raise ValueError(f"Not enough chronological data for {day}.")
        heldout = candidates.copy()
        truth = heldout[["stop_id", TARGET]].copy()
        if day == "2024-12-24":
            truth = pd.read_csv(ROOT / "data/rail_holdout_truth.csv")
        masked = heldout.copy()
        masked[TARGET] = float("nan")
        fold_data = pd.concat([history, masked], ignore_index=True)
        if not args.schedule_only:
            fold_data = add_history(fold_data)
        plan = Plan(
            route="prediction",
            reason="Chronological held-out evaluation",
            target=TARGET,
            features=SCHEDULE if args.schedule_only else FEATURES,
            task="regression",
        )
        prediction = predict(fold_data, plan)
        scores = evaluate_result(
            {"route": "prediction", "backend": "TabPFN", **prediction}, fold_data, truth
        )
        results.append({"date": day, "training_rows": len(history), **scores})
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
