"""Exercise the prediction, buffer and chronological-scoring paths together."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predictive_agent.agent import Agent, Plan
from predictive_agent.evaluation import evaluate_result
from predictive_agent.prediction import predict
from predictive_agent.rail_data import FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]


class QuantileModel:
    def fit(self, x, y):
        self.median = float(y.median())

    def predict(self, x, output_type="main", quantiles=None):
        n = len(x)
        return {
            "mean": np.full(n, self.median + 1),
            "quantiles": [np.zeros(n), np.full(n, self.median), np.full(n, 17.4)],
        }


def local_prediction(data, plan):
    return predict(
        data,
        plan,
        model_factory=lambda _: QuantileModel(),
        limits_fn=lambda: None,
        explainer=lambda _, query, background: np.ones((len(query), len(query.columns))),
    )


def test_prediction_uncertainty_reaches_buffer_report_and_evaluator():
    data = pd.read_csv(ROOT / "data/rail.csv")
    truth = pd.read_csv(ROOT / "data/rail_holdout_truth.csv")
    plan = Plan(
        route="prediction",
        reason="Missing Christmas Eve outcomes",
        target=TARGET,
        features=FEATURES,
    )
    result = Agent(lambda *_: plan, predictor=local_prediction).answer(
        "Which Christmas Eve trains need extra delivery buffer?", data
    )
    assert result["query_rows"] == 20
    assert result["rows"][0]["model_q90"] == result["rows"][0]["interval_80"][1] == 17.4
    assert all(r["recommended_buffer_minutes"] == 18 for r in result["decision_report"]["trains"])
    assert "20 trains need more" in result["answer"]
    assert result["feature_importance"]
    scores = evaluate_result(result, data, truth)
    assert scores["interval_80_coverage"] is not None
    assert "service_median_mae_minutes" in scores
    assert "scheduled_hour_median_mae_minutes" in scores


def test_backtest_keeps_all_three_chronological_folds(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("rail_backtest", ROOT / "scripts/backtest.py")
    backtest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backtest)
    seen = []

    def checked_prediction(data, plan):
        train = data.loc[data[TARGET].notna()]
        query = data.loc[data[TARGET].isna()]
        assert train.travel_date.max() < query.travel_date.min()
        assert plan.features == FEATURES
        seen.append((len(train), len(query)))
        return local_prediction(data, plan)

    monkeypatch.setattr(backtest, "predict", checked_prediction)
    backtest.main()
    scores = json.loads(capsys.readouterr().out)
    assert [r["date"] for r in scores] == list(backtest.FOLD_DATES)
    assert seen == [(212, 40), (445, 41), (717, 37)]
    assert sum(r["n"] for r in scores) == 118
    assert all("best_baseline_mae_minutes" in r for r in scores)
    assert all(r["interval_80_coverage"] is not None for r in scores)


@pytest.mark.parametrize("bad", ["shape", "nonfinite", "reversed"])
def test_regression_rejects_malformed_quantiles(bad):
    data = pd.read_csv(ROOT / "data/rail.csv")

    class BrokenModel(QuantileModel):
        def predict(self, x, **kwargs):
            result = super().predict(x, **kwargs)
            if bad == "shape":
                result["quantiles"][0] = np.zeros(1)
            elif bad == "nonfinite":
                result["quantiles"][0][0] = np.nan
            else:
                result["quantiles"][0] = np.full(len(x), 50.0)
            return result

    plan = Plan(route="prediction", reason="Unknown arrivals", target=TARGET, features=FEATURES)
    with pytest.raises(ValueError, match="malformed|nonfinite|reversed"):
        predict(
            data,
            plan,
            model_factory=lambda _: BrokenModel(),
            limits_fn=lambda: None,
            explainer=None,
        )


def test_buffer_cli_keeps_decision_table_and_shap_summary(monkeypatch, capsys):
    from predictive_agent import cli

    plan = Plan(route="prediction", reason="Unknown arrivals", target=TARGET, features=FEATURES)
    real_agent = Agent(lambda *_: plan, predictor=local_prediction)
    monkeypatch.setattr(cli, "Agent", lambda _: real_agent)
    monkeypatch.setattr(
        "sys.argv",
        [
            "bahn-agent",
            str(ROOT / "data/rail.csv"),
            "Which Christmas Eve trains need extra delivery buffer?",
        ],
    )
    assert cli.main() == 0
    output = capsys.readouterr().out
    assert "Recorded history: 800 arrivals" in output
    assert "recommended_buffer_minutes" in output
    assert "Feature importance (mean |SHAP|)" in output
    assert "20 trains need more" in output
