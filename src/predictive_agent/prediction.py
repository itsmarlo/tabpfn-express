"""TabPFN is the only prediction backend; there is no silent substitute model."""

import os
from collections.abc import Callable

import numpy as np
import pandas as pd

from predictive_agent.agent import Plan, records, require_columns, select


def tabpfn_model(task: str):
    if not os.environ.get("TABPFN_TOKEN"):
        raise ValueError("Set TABPFN_TOKEN in .env.local before making predictions.")
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    return TabPFNClassifier() if task == "classification" else TabPFNRegressor()


def predict(data: pd.DataFrame, plan: Plan, model_factory: Callable = tabpfn_model) -> dict:
    if not plan.target:
        raise ValueError("Prediction requires a target column.")
    if not plan.features or len(set(plan.features)) != len(plan.features):
        raise ValueError("Choose a nonempty list of unique features.")
    if plan.target in plan.features:
        raise ValueError("The target cannot appear in the features (target leakage).")
    require_columns(data, [plan.target, *plan.features])
    labelled = data[plan.target].notna()
    train = data.loc[labelled]
    query = select(data.loc[~labelled], plan.filters)
    if query.empty:
        raise ValueError(
            "No matching rows with missing target values. Add query rows with a blank "
            "target; the agent does not invent future feature values."
        )
    if len(train) < 10:
        raise ValueError("Provide at least 10 labelled training rows for prediction.")
    if train[plan.features].isna().all().any():
        raise ValueError("Every feature needs at least one observed training value.")
    y = train[plan.target]
    if plan.task == "regression":
        if not pd.api.types.is_numeric_dtype(y) or not np.isfinite(y).all():
            raise ValueError("Regression requires finite numeric target values.")
    elif y.nunique() < 2:
        raise ValueError("Classification needs at least two observed classes.")
    if plan.compare_column:
        require_columns(data, [plan.compare_column])
        stock = query[plan.compare_column]
        if (
            plan.task != "regression"
            or not pd.api.types.is_numeric_dtype(stock)
            or not np.isfinite(stock).all()
        ):
            raise ValueError(
                "Stock comparisons require regression and finite numeric stock values."
            )
    model = model_factory(plan.task)
    model.fit(train[plan.features], y)
    predicted = np.asarray(model.predict(query[plan.features]))
    if len(predicted) != len(query):
        raise ValueError("Prediction backend returned an unexpected number of rows.")
    output = query.copy()
    # Prefix original columns so user columns cannot overwrite prediction evidence.
    rows = [
        {"row_index": idx, "input": row, "predicted_value": value}
        for idx, row, value in zip(query.index.tolist(), records(output), predicted.tolist())
    ]
    if plan.task == "classification":
        probabilities = model.predict_proba(query[plan.features])
        for row, probs in zip(rows, probabilities):
            row["probabilities"] = dict(zip(map(str, model.classes_), map(float, probs)))
    elif not np.isfinite(predicted.astype(float)).all():
        raise ValueError("Prediction backend returned nonfinite values.")
    answer = (
        f"TabPFN predicted {plan.target} for {len(query)} rows using {len(train)} labelled rows."
    )
    if plan.compare_column:
        for row, stock_value in zip(rows, query[plan.compare_column]):
            row["predicted_at_or_above_stock"] = bool(row["predicted_value"] >= stock_value)
            row["predicted_stock_remaining"] = float(stock_value - row["predicted_value"])
        at_risk = [
            str(r["input"].get("toy", r["row_index"]))
            for r in rows
            if r["predicted_at_or_above_stock"]
        ]
        answer += (
            " Predicted to run out: " + ", ".join(at_risk) + "."
            if at_risk
            else " No queried rows have predicted demand at or above stock."
        )
    return {
        "answer": answer,
        "backend": "TabPFN",
        "training_rows": len(train),
        "query_rows": len(query),
        "rows": rows,
        "caveat": "Model estimates, not guarantees. No held-out quality evaluation was run. "
        "Features must be known at prediction time and exclude outcome proxies.",
    }
