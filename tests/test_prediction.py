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

    def predict(self, x, *, output_type):
        assert output_type == "median"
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


def test_regression_reports_quantiles_and_missing_query_features(data):
    data.loc[10, "recent"] = None

    class QuantileRegressor(Regressor):
        def predict(self, x, *, output_type=None, quantiles=None):
            if output_type == "quantiles":
                assert quantiles == [0.1, 0.9]
                return [np.array([10.0, 15.0]), np.array([25.0, 35.0])]
            return super().predict(x, output_type=output_type)

    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    result = predict(data, plan, model_factory=lambda _: QuantileRegressor())
    assert result["preflight"]["query_missing_by_feature"] == {"recent": 1}
    assert result["rows"][0]["model_q90"] == 25.0


def test_missing_feature_for_all_query_rows_is_rejected(data):
    data.loc[10:, "recent"] = None
    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    with pytest.raises(ValueError, match="missing for every"):
        predict(data, plan, model_factory=lambda _: Regressor())


def test_prediction_rejects_filters_on_missing_target(data):
    plan = Plan(
        route="prediction",
        reason="predict",
        target="demand",
        features=["recent"],
        filters=[{"column": "demand", "op": "ne", "value": 0}],
    )
    with pytest.raises(ValueError, match="filters cannot use"):
        predict(data, plan, model_factory=lambda _: Regressor())


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabpfn_version(monkeypatch, task):
    from predictive_agent.prediction import tabpfn_model

    monkeypatch.setenv("TABPFN_TOKEN", "offline-test")
    assert tabpfn_model(task).model_path == "v4_default"
