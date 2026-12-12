"""Repeated chronological rail backtest; each fold uses only earlier arrivals."""

import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from predictive_agent.agent import Plan
from predictive_agent.evaluation import evaluate_result
from predictive_agent.prediction import predict
from predictive_agent.rail_data import FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
FOLD_DATES = ("2024-12-08", "2024-12-15", "2024-12-22")


def main() -> None:
    load_dotenv(ROOT / ".env.local", override=False)
    source = pd.read_csv(ROOT / "data/rail.csv")
    recorded = source.loc[source[TARGET].notna()].copy()
    results = []
    for day in FOLD_DATES:
        history = recorded.loc[recorded["travel_date"] < day]
        candidates = recorded.loc[recorded["travel_date"] == day]
        if len(history) < 10 or candidates.empty:
            raise ValueError(f"Not enough chronological data for {day}.")
        heldout = candidates.copy()
        truth = heldout[["stop_id", TARGET]].copy()
        masked = heldout.copy()
        masked[TARGET] = float("nan")
        fold_data = pd.concat([history, masked], ignore_index=True)
        plan = Plan(
            route="prediction",
            reason="Chronological held-out evaluation",
            target=TARGET,
            features=FEATURES,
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
