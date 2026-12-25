import pandas as pd
import pytest

from predictive_agent.evaluation import evaluate_result


def test_evaluation_scores_by_stop_id_and_uses_only_training_labels_for_baseline():
    data = pd.DataFrame(
        {"stop_id": ["old1", "old2", "a", "b"], "arrival_delay_minutes": [2.0, 4.0, None, None]}
    )
    truth = pd.DataFrame({"stop_id": ["a", "b"], "arrival_delay_minutes": [5.0, 10.0]})
    result = {
        "route": "prediction",
        "backend": "TabPFN",
        "rows": [
            {"input": {"stop_id": "b"}, "predicted_value": 8.0},
            {"input": {"stop_id": "a"}, "predicted_value": 6.0},
        ],
    }
    scores = evaluate_result(result, data, truth)
    assert scores["n"] == 2
    assert scores["tabpfn_mae_minutes"] == 1.5
    assert scores["baseline_mae_minutes"] == 4.5
    assert scores["training_median_minutes"] == 3.0

    result["rows"][0]["model_q90"] = 10.2
    result["rows"][1]["model_q90"] = 4.0
    result["requested_model_path"] = "v4_default"
    scores = evaluate_result(result, data, truth)
    assert scores["requested_model_path"] == "v4_default"
    assert scores["buffer"] == {
        "q90_covered": 1,
        "policy_covered": 2,
        "policy_mean_minutes": 10.5,
        "extra_buffer_count": 1,
        "flat_10_covered": 2,
        "historical_p90_minutes": 4.0,
        "historical_p90_covered": 0,
    }


def test_evaluation_refuses_incomplete_prediction_sets():
    data = pd.DataFrame({"stop_id": ["old", "a"], "arrival_delay_minutes": [2.0, None]})
    truth = pd.DataFrame({"stop_id": ["a"], "arrival_delay_minutes": [5.0]})
    with pytest.raises(ValueError, match="exactly"):
        evaluate_result({"route": "prediction", "backend": "TabPFN", "rows": []}, data, truth)


def test_group_baselines_use_only_training_rows():
    data = pd.DataFrame(
        {
            "stop_id": ["old1", "old2", "eve"],
            "service": ["ICE 1", "ICE 2", "ICE 1"],
            "scheduled_hour": [9, 10, 9],
            "arrival_delay_minutes": [2.0, 20.0, None],
        }
    )
    truth = pd.DataFrame({"stop_id": ["eve"], "arrival_delay_minutes": [3.0]})
    result = {
        "route": "prediction",
        "backend": "TabPFN",
        "rows": [{"input": {"stop_id": "eve"}, "predicted_value": 3.0}],
    }
    scores = evaluate_result(result, data, truth)
    assert scores["service_median_mae_minutes"] == 1.0
    assert scores["scheduled_hour_median_mae_minutes"] == 1.0
    assert scores["best_baseline_mae_minutes"] == 1.0
