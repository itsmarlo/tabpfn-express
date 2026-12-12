"""Score the full masked sample; holdout truth never enters the agent context."""

import numpy as np
import pandas as pd

from predictive_agent.rail_data import TARGET


def evaluate_result(result: dict, data: pd.DataFrame, truth: pd.DataFrame) -> dict:
    if result.get("route") != "prediction" or result.get("backend") != "TabPFN":
        raise ValueError("Expected a TabPFN prediction result.")
    rows = result["rows"]
    ids = [row["input"]["stop_id"] for row in rows]
    expected = set(truth["stop_id"])
    if not ids or len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Predictions must cover exactly the holdout stop IDs once each.")
    if set(data.loc[data[TARGET].isna(), "stop_id"]) != expected:
        raise ValueError("Holdout truth does not match the CSV's unlabelled rows.")
    joined = truth.set_index("stop_id").loc[ids, TARGET].to_numpy(dtype=float)
    predictions = np.array([row["predicted_value"] for row in rows], dtype=float)
    train = data.loc[data[TARGET].notna()]
    query = data.set_index("stop_id").loc[ids]
    median = float(train[TARGET].median())
    if not np.isfinite(joined).all() or not np.isfinite(predictions).all():
        raise ValueError("Scoring requires finite predictions and labels.")
    intervals = np.array(
        [
            row.get("interval_80", [row.get("model_q10", np.nan), row.get("model_q90", np.nan)])
            for row in rows
        ],
        dtype=float,
    )
    covered = (intervals[:, 0] <= joined) & (joined <= intervals[:, 1])
    scores = {
        "interval_80_coverage": float(covered.mean()) if np.isfinite(intervals).all() else None,
        "n": len(ids),
        "tabpfn_mae_minutes": float(np.abs(predictions - joined).mean()),
        "baseline_mae_minutes": float(np.abs(median - joined).mean()),
        "training_median_minutes": median,
        "note": "Retrospective holdout, not a live forecast.",
    }
    for column in ("service", "scheduled_hour"):
        if column in data.columns:
            group_medians = train.groupby(column)[TARGET].median()
            estimates = query[column].map(group_medians).fillna(median).to_numpy(dtype=float)
            scores[f"{column}_median_mae_minutes"] = float(np.abs(estimates - joined).mean())
    scores["best_baseline_mae_minutes"] = min(
        value
        for key, value in scores.items()
        if key.endswith("_mae_minutes") and key != "tabpfn_mae_minutes"
    )
    scores["tabpfn_beats_best_baseline"] = (
        scores["tabpfn_mae_minutes"] < scores["best_baseline_mae_minutes"]
    )
    return scores
