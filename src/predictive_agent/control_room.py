"""Plan and score historical rail buffers without giving outcomes to the agent."""

import numpy as np
import pandas as pd

from predictive_agent.rail_data import TARGET


def plan_buffers(result: dict, tolerance: int) -> pd.DataFrame:
    if not 0 <= tolerance <= 100:
        raise ValueError("Risk tolerance must be between 0 and 100.")
    if result["plan"]["target"] != TARGET or result.get("point_estimate") != "median":
        raise ValueError("Ask for Christmas Eve arrival delays in minutes.")
    entries = []
    for row in result["rows"]:
        source = row["input"]
        entries.append(
            {
                "stop_id": source["stop_id"],
                "Service": source["service"],
                "Arrival": source["scheduled_arrival"][-5:],
                "Q10": row.get("model_q10"),
                "Median": row["predicted_value"],
                "Q90": row.get("model_q90"),
            }
        )
    df = pd.DataFrame(entries)
    if df.empty or df.stop_id.duplicated().any():
        raise ValueError("Expected distinct Christmas Eve stops.")
    intervals = df[["Q10", "Median", "Q90"]].to_numpy(dtype=float)
    if not np.isfinite(intervals).all() or (np.diff(intervals, axis=1) < 0).any():
        raise ValueError("Valid q10, median and q90 estimates are required to plan buffers.")
    # Interpolate time allowances, never claim an interpolated probability.
    minutes = df.Q90 * ((100 - tolerance) / 100) + df.Median * (tolerance / 100)
    df["Buffer"] = np.maximum(10, np.ceil(minutes)).astype(int)
    return df.sort_values(["Buffer", "Arrival"], ascending=[False, True]).reset_index(drop=True)


def reveal(plan: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    scored = plan.merge(truth[["stop_id", TARGET]], on="stop_id", how="left", validate="1:1")
    if not np.isfinite(scored[TARGET]).all():
        raise ValueError("A recorded delay is missing for this selection.")
    scored = scored.rename(columns={TARGET: "Actual"})
    scored["Covered"] = scored.Actual <= scored.Buffer
    return scored
