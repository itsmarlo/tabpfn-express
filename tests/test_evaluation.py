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
            {"input": {"stop_id": "b"}, "predicted_value": 8.0, "interval_80": [7.0, 9.0]},
            {"input": {"stop_id": "a"}, "predicted_value": 6.0, "interval_80": [4.0, 7.0]},
        ],
    }
    scores = evaluate_result(result, data, truth)
    assert scores["n"] == 2
    assert scores["tabpfn_mae_minutes"] == 1.5
    assert scores["baseline_mae_minutes"] == 4.5
    assert scores["training_median_minutes"] == 3.0
    assert scores["interval_80_coverage"] == 0.5


def test_evaluation_refuses_incomplete_prediction_sets():
    data = pd.DataFrame({"stop_id": ["old", "a"], "arrival_delay_minutes": [2.0, None]})
    truth = pd.DataFrame({"stop_id": ["a"], "arrival_delay_minutes": [5.0]})
    with pytest.raises(ValueError, match="exactly"):
        evaluate_result({"route": "prediction", "backend": "TabPFN", "rows": []}, data, truth)
