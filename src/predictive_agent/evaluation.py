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
    scores = {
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
    scores["requested_model_path"] = result.get("requested_model_path")
    if all(row.get("model_q90") is not None for row in rows):
        upper = np.array([row["model_q90"] for row in rows], dtype=float)
        if not np.isfinite(upper).all():
            raise ValueError("Scoring requires finite q90 estimates.")
        buffers = np.maximum(10, np.ceil(upper))
        historical = float(np.ceil(train[TARGET].quantile(0.9)))
        scores["buffer"] = {
            "q90_covered": int((joined <= upper).sum()),
            "policy_covered": int((joined <= buffers).sum()),
            "policy_mean_minutes": float(buffers.mean()),
            "extra_buffer_count": int((buffers > 10).sum()),
            "flat_10_covered": int((joined <= 10).sum()),
            "historical_p90_minutes": historical,
            "historical_p90_covered": int((joined <= historical).sum()),
        }
    return scores
