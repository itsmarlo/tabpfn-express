import numpy as np
import pandas as pd
import pytest

from predictive_agent.agent import Plan
from predictive_agent.prediction import predict


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "toy": ["train"] * 10 + ["train", "doll"],
            "year": [2025] * 10 + [2026, 2026],
            "stock": [20] * 10 + [15, 30],
            "recent": list(range(10)) + [8, 9],
            "demand": list(range(10, 20)) + [None, None],
        }
    )


class Regressor:
    def fit(self, x, y):
        assert len(x) == 10  # Query-year filter must not remove historical training data.
        assert "demand" not in x
        assert y.notna().all()

    def predict(self, x):
        assert len(x) == 2
        return np.array([18.0, 25.0])


def test_regression_returns_stock_risk_and_preserves_row_identity(data):
    plan = Plan(
        route="prediction",
        reason="Unknown future demand",
        target="demand",
        features=["toy", "recent"],
        compare_column="stock",
        filters=[{"column": "year", "op": "eq", "value": 2026}],
    )
    result = predict(data, plan, model_factory=lambda task: Regressor())
    assert result["training_rows"] == 10
    assert [r["row_index"] for r in result["rows"]] == [10, 11]
    assert [r["predicted_value"] for r in result["rows"]] == [18.0, 25.0]
    assert [r["predicted_at_or_above_stock"] for r in result["rows"]] == [True, False]
    assert "train" in result["answer"]


@pytest.mark.parametrize("features", [["demand"], ["recent", "recent"], []])
def test_rejects_leaky_duplicate_or_missing_features(data, features):
    plan = Plan(route="prediction", reason="predict", target="demand", features=features)
    with pytest.raises(ValueError, match="features|target"):
        predict(data, plan)


def test_refuses_to_guess_when_no_unlabelled_rows_exist(data):
    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    with pytest.raises(ValueError, match="missing target"):
        predict(data.dropna(), plan)


def test_classification_returns_probabilities_for_each_class(data):
    data.loc[:9, "demand"] = [0, 1] * 5

    class Classifier:
        classes_ = np.array([0, 1])

        def fit(self, x, y):
            assert len(y) == 10

        def predict(self, x):
            return np.array([1, 0])

        def predict_proba(self, x):
            return np.array([[0.2, 0.8], [0.9, 0.1]])

    plan = Plan(
        route="prediction",
        reason="predict",
        target="demand",
        features=["recent"],
        task="classification",
    )
    result = predict(data, plan, model_factory=lambda task: Classifier())
    assert result["rows"][0]["probabilities"] == {"0": 0.2, "1": 0.8}


def test_insufficient_training_data_is_rejected(data):
    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    with pytest.raises(ValueError, match="10 labelled"):
        predict(data.iloc[5:], plan)
