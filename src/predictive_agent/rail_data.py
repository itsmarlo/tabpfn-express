"""Prepare one planned ICE arrival per stop, with schedule and prior-week features."""

import pandas as pd

SCHEDULE = ["service", "scheduled_hour", "scheduled_minute", "weekday", "day_of_month"]
HISTORY = ["service_count_7d", "service_median_7d", "service_late_rate_7d", "hour_median_7d"]
FEATURES = SCHEDULE + HISTORY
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


def add_history(data: pd.DataFrame) -> pd.DataFrame:
    """Freeze each day's features at midnight, even for late trains crossing midnight."""
    result = data.copy()
    planned = pd.to_datetime(data["scheduled_arrival"])
    changed = planned + pd.to_timedelta(data[TARGET], unit="m")
    days = planned.dt.normalize()
    result[HISTORY] = float("nan")
    for day in days.drop_duplicates():
        current = days == day
        prior = data.loc[(days >= day - pd.DateOffset(days=7)) & (days < day) & (changed < day)]
        service = data.loc[current, "service"]
        groups = prior.groupby("service")[TARGET]
        rate = prior[TARGET].gt(10).groupby(prior["service"]).mean()
        result.loc[current, "service_count_7d"] = service.map(groups.size()).fillna(0)
        result.loc[current, "service_median_7d"] = service.map(groups.median())
        result.loc[current, "service_late_rate_7d"] = service.map(rate)
        result.loc[current, "hour_median_7d"] = data.loc[current, "scheduled_hour"].map(
            prior.groupby("scheduled_hour")[TARGET].median()
        )
    return result
