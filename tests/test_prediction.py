from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from predictive_agent.agent import Plan
from predictive_agent.prediction import predict


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "row_id": [f"r{i}" for i in range(12)],
            "shop": ["north", "south"] * 5 + ["north", "south"],
            "region": ["eu"] * 12,
            "year": [2025] * 10 + [2026, 2026],
            "recent": list(range(10)) + [8, 9],
            "demand": list(range(10, 20)) + [None, None],
        }
    )


LIMITS = SimpleNamespace(
    train_set_max_rows=1000, test_set_max_rows=1000, max_cols=100, max_classes=10
)


def no_limits():
    return None


class Regressor:
    def fit(self, x, y):
        assert len(x) == 10  # Query-year filter must not remove historical training data.
        assert "demand" not in x
        assert y.notna().all()
        self.columns = list(x.columns)

    def predict(self, x, output_type="mean", quantiles=None):
        assert len(x) == 2
        assert output_type == "main" and quantiles == [0.1, 0.5, 0.9]
        return {
            "mean": np.array([18.5, 25.5]),
            "quantiles": [np.array([15.0, 20.0]), np.array([18.0, 25.0]), np.array([22.0, 31.0])],
        }


def shap(predict_fn, query, background):
    return np.tile([[3.0, -1.0]][0], (len(query), 1))


def run(data, plan, model, **kwargs):
    kwargs = {"limits_fn": no_limits, "explainer": None, **kwargs}
    return predict(data, plan, model_factory=lambda task: model, **kwargs)


def test_regression_returns_median_interval_and_preserves_row_identity(data):
    plan = Plan(
        route="prediction",
        reason="Unknown future demand",
        target="demand",
        features=["shop", "recent"],
        filters=[{"column": "year", "op": "eq", "value": 2026}],
    )
    result = run(data, plan, Regressor(), limits_fn=lambda: LIMITS, explainer=shap)
    assert result["training_rows"] == 10
    assert [r["row_index"] for r in result["rows"]] == [10, 11]
    assert [r["predicted_value"] for r in result["rows"]] == [18.0, 25.0]
    assert result["rows"][1]["interval_80"] == [20.0, 31.0]
    assert result["rows"][0]["predicted_mean"] == 18.5
    assert result["feature_importance"] == {"shop": 3.0, "recent": 1.0}
    assert result["rows"][0]["top_drivers"] == {"shop": 3.0, "recent": -1.0}
    assert any("Fits TabPFN limits" in c for c in result["checks"])
    assert "Least certain: row 11" in result["answer"]
    assert "Most influential: shop and recent" in result["answer"]


def test_preflight_drops_constant_and_identifier_features(data):
    plan = Plan(
        route="prediction",
        reason="predict",
        target="demand",
        features=["row_id", "region", "shop", "recent"],
    )
    model = Regressor()
    result = run(data, plan, model)
    assert model.columns == ["shop", "recent"]
    assert result["features_used"] == ["shop", "recent"]
    assert any("Dropped region" in c for c in result["checks"])
    assert any("Dropped row_id" in c for c in result["checks"])


def test_preflight_refuses_when_no_feature_is_informative(data):
    plan = Plan(route="prediction", reason="predict", target="demand", features=["region"])
    with pytest.raises(ValueError, match="None of the chosen features"):
        run(data, plan, Regressor())


def test_preflight_enforces_tabpfn_row_limits(data):
    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    small = SimpleNamespace(**{**vars(LIMITS), "train_set_max_rows": 5})
    with pytest.raises(ValueError, match="exceed TabPFN"):
        run(data, plan, Regressor(), limits_fn=lambda: small)


def test_classification_with_numeric_target_of_many_values_is_refused(data):
    data.loc[:9, "demand"] = np.arange(10) * 1.5
    plan = Plan(
        route="prediction",
        reason="predict",
        target="demand",
        features=["recent"],
        task="classification",
    )
    with pytest.raises(ValueError, match="too many classes"):
        run(
            data,
            plan,
            Regressor(),
            limits_fn=lambda: SimpleNamespace(**{**vars(LIMITS), "max_classes": 5}),
        )


@pytest.mark.parametrize("features", [["demand"], ["recent", "recent"], []])
def test_rejects_leaky_duplicate_or_missing_features(data, features):
    plan = Plan(route="prediction", reason="predict", target="demand", features=features)
    with pytest.raises(ValueError, match="features|target"):
        predict(data, plan)


def test_refuses_to_guess_when_no_unlabelled_rows_exist(data):
    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    with pytest.raises(ValueError, match="missing target"):
        predict(data.dropna(), plan)


def test_classification_returns_probabilities_and_confidence(data):
    data.loc[:9, "demand"] = [0, 1] * 5

    class Classifier:
        classes_ = np.array([0, 1])

        def fit(self, x, y):
            assert len(y) == 10

        def predict(self, x):
            return np.array([1, 0])

        def predict_proba(self, x):
            return np.array([[0.2, 0.8], [0.9, 0.1]])

    def class_shap(predict_fn, query, background):
        assert predict_fn.__name__ == "predict_proba"
        return np.array([[[0.1, -0.1], [0.3, -0.3]]] * len(query))

    plan = Plan(
        route="prediction",
        reason="predict",
        target="demand",
        features=["shop", "recent"],
        task="classification",
    )
    result = run(data, plan, Classifier(), explainer=class_shap)
    assert result["rows"][0]["probabilities"] == {"0": 0.2, "1": 0.8}
    assert result["rows"][1]["confidence"] == 0.9
    assert list(result["feature_importance"]) == ["recent", "shop"]
    assert "Average confidence 85%" in result["answer"]


def test_insufficient_training_data_is_rejected(data):
    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    with pytest.raises(ValueError, match="10 labelled"):
        predict(data.iloc[5:], plan)


def test_regression_reports_quantiles_and_missing_query_features(data):
    data.loc[10, "recent"] = None

    class QuantileRegressor(Regressor):
        def predict(self, x, *, output_type="main", quantiles=None):
            assert output_type == "main" and quantiles == [0.1, 0.5, 0.9]
            return {
                "mean": np.array([18.5, 25.5]),
                "quantiles": [
                    np.array([10.0, 15.0]),
                    np.array([18.0, 25.0]),
                    np.array([25.0, 35.0]),
                ],
            }

    plan = Plan(route="prediction", reason="predict", target="demand", features=["recent"])
    result = run(data, plan, QuantileRegressor())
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
