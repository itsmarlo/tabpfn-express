import pandas as pd

from predictive_agent.rail_data import prepare_rail


def test_preparation_deduplicates_stops_and_keeps_outcomes_out_of_features():
    raw = pd.DataFrame(
        {
            "id": ["a", "a", "b", "c", "d"],
            "station_name": ["Berlin Hauptbahnhof"] * 5,
            "train_type": ["ICE"] * 5,
            "train_number": ["101"] * 5,
            "arrival_planned_time": pd.to_datetime(
                ["2024-07-01 10:00"] * 2 + ["2024-07-02 10:00"] * 3
            ),
            "arrival_change_time": pd.to_datetime(
                ["2024-07-01 10:08"] * 2 + ["2024-07-02 10:05", "2024-07-02 10:15", None]
            ),
            "arrival_is_canceled": [False, False, False, True, False],
            "departure_is_canceled": [False] * 5,
            "departure_change_time": pd.to_datetime(["2024-07-01 10:20"] * 5),
        }
    )
    result = prepare_rail(raw)
    assert result["stop_id"].tolist() == ["a", "b"]
    assert result["arrival_delay_minutes"].tolist() == [8, 5]
    assert result["service"].tolist() == ["ICE 101", "ICE 101"]
    assert "arrival_change_time" not in result
    assert "departure_change_time" not in result
    assert result["scheduled_hour"].tolist() == [10, 10]
    assert result["scheduled_minute"].tolist() == [0, 0]
    assert result["day_of_month"].tolist() == [1, 2]
    assert result["travel_date"].tolist() == ["2024-07-01", "2024-07-02"]


def test_history_excludes_future_same_day_unobserved_and_expired_rows():
    from predictive_agent.rail_data import HISTORY, TARGET, add_history

    frame = pd.DataFrame(
        {
            "service": ["A"] * 8 + ["B"],
            "scheduled_arrival": [
                "2024-12-01 09:00",
                "2024-12-02 09:00",
                "2024-12-07 09:00",
                "2024-12-08 23:55",
                "2024-12-08 09:00",
                "2024-12-09 07:00",
                "2024-12-09 09:00",
                "2024-12-10 09:00",
                "2024-12-09 09:00",
            ],
            "scheduled_hour": [9, 9, 9, 23, 9, 7, 9, 9, 9],
            TARGET: [120, 10, 20, 15, None, 100, None, 200, None],
        }
    )
    result = add_history(frame)
    assert result.loc[6, HISTORY].tolist() == [2, 15, 0.5, 15]
    assert result.loc[8, "service_count_7d"] == 0
    assert pd.isna(result.loc[8, "service_median_7d"])
    frame.loc[5:, TARGET] = -1
    pd.testing.assert_frame_equal(
        result.loc[:6, HISTORY], add_history(frame.sample(frac=1)).sort_index().loc[:6, HISTORY]
    )


def test_shipped_features_match_recomputed_masked_folds():
    from pathlib import Path

    from predictive_agent.rail_data import HISTORY, TARGET, add_history

    data = pd.read_csv(Path(__file__).resolve().parents[1] / "data/rail.csv")
    for day in ("2024-12-08", "2024-12-15", "2024-12-22", "2024-12-24"):
        fold = data.loc[data.travel_date <= day].copy()
        fold.loc[fold.travel_date == day, TARGET] = float("nan")
        pd.testing.assert_frame_equal(fold[HISTORY], add_history(fold)[HISTORY])
        observed = pd.to_datetime(fold.scheduled_arrival) + pd.to_timedelta(fold[TARGET], unit="m")
        assert (observed.dropna() < pd.Timestamp(day)).all()
