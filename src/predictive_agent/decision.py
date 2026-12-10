"""Turn the retrospective rail prediction into an explicit buffer decision."""

import math

import pandas as pd


def rail_buffer_report(data: pd.DataFrame, prediction: dict, standard_buffer: int = 10) -> dict:
    history = data["arrival_delay_minutes"].dropna()
    if history.empty:
        raise ValueError("A rail buffer report needs recorded arrival delays.")
    decisions = []
    for row in prediction["rows"]:
        upper = row.get("model_q90")
        recommended = max(standard_buffer, math.ceil(upper)) if upper is not None else None
        decisions.append(
            {
                "stop_id": row["input"]["stop_id"],
                "service": row["input"]["service"],
                "scheduled_arrival": row["input"]["scheduled_arrival"],
                "predicted_delay_minutes": row["predicted_value"],
                "model_q10_minutes": row.get("model_q10"),
                "model_q90_minutes": upper,
                "recommended_buffer_minutes": recommended,
                "extra_buffer_minutes": recommended - standard_buffer
                if recommended is not None
                else None,
            }
        )
    decisions.sort(
        key=lambda item: (
            item["extra_buffer_minutes"] is None,
            -(item["extra_buffer_minutes"] or 0),
            item["scheduled_arrival"],
        )
    )
    return {
        "as_of": "Retrospective December 2024 backtest; not a live train forecast.",
        "historical_lookup": {
            "recorded_arrivals": len(history),
            "mean_delay_minutes": float(history.mean()),
            "median_delay_minutes": float(history.median()),
            "p90_delay_minutes": float(history.quantile(0.9)),
        },
        "standard_buffer_minutes": standard_buffer,
        "policy": "Where model quantiles are available, use the larger of the "
        "10-minute planning baseline and the rounded-up TabPFN q90 delay estimate. "
        "q90 is not a calibrated on-time probability.",
        "trains": decisions,
    }
