"""Prepare one planned ICE arrival per stop, with only schedule-time features."""

import pandas as pd

FEATURES = ["service", "scheduled_hour", "scheduled_minute", "weekday", "day_of_month"]
TARGET = "arrival_delay_minutes"


def prepare_rail(raw: pd.DataFrame) -> pd.DataFrame:
    valid = raw.loc[
        raw["station_name"].isin(["Berlin Hbf", "Berlin Hauptbahnhof"])
        & raw["train_type"].eq("ICE")
        & raw["arrival_is_canceled"].eq(False)
    ].dropna(subset=["id", "train_number", "arrival_planned_time", "arrival_change_time"])
    valid = valid.drop_duplicates("id").copy()
    planned = pd.to_datetime(valid["arrival_planned_time"])
    changed = pd.to_datetime(valid["arrival_change_time"])
    result = pd.DataFrame(
        {
            "stop_id": valid["id"],
            "service": "ICE " + valid["train_number"].astype(str),
            "station": "Berlin Hbf",
            # Both come from the timetable, so they are known before the train arrives.
            "destination": valid["final_destination_station"].fillna("unknown"),
            "stop_number": valid["train_line_station_num"],
            "scheduled_arrival": planned.dt.strftime("%Y-%m-%d %H:%M"),
            "travel_date": planned.dt.strftime("%Y-%m-%d"),
            "scheduled_hour": planned.dt.hour,
            "scheduled_minute": planned.dt.minute,
            "weekday": planned.dt.dayofweek,
            "day_of_month": planned.dt.day,
            "month": planned.dt.month,
            TARGET: (changed - planned).dt.total_seconds() / 60,
        }
    )
    return result.sort_values(["scheduled_arrival", "stop_id"]).reset_index(drop=True)
