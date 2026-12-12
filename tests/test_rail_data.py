import pandas as pd

from predictive_agent.rail_data import prepare_rail


def test_preparation_deduplicates_stops_and_keeps_outcomes_out_of_features():
    raw = pd.DataFrame(
        {
            "id": ["a", "a", "b", "c", "d"],
            "station_name": ["Berlin Hauptbahnhof"] * 5,
            "train_type": ["ICE"] * 5,
            "train_number": ["101"] * 5,
            "final_destination_station": ["München Hbf"] * 4 + [None],
            "train_line_station_num": [7] * 5,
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
    assert result["destination"].tolist() == ["München Hbf", "München Hbf"]
    assert result["stop_number"].tolist() == [7, 7]
    assert result["scheduled_hour"].tolist() == [10, 10]
    assert result["scheduled_minute"].tolist() == [0, 0]
    assert result["day_of_month"].tolist() == [1, 2]
    assert result["travel_date"].tolist() == ["2024-07-01", "2024-07-02"]
