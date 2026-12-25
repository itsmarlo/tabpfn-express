"""TabPFN is the only prediction backend; there is no silent substitute model."""

import os
from collections.abc import Callable

import numpy as np
import pandas as pd

from predictive_agent.agent import Plan, records, require_columns, select

# Broad local guardrails for this application. The client checks the
# selected model against current server limits before sending prediction data.
MAX_TRAIN_ROWS = 1_000_000
MAX_FEATURES = 20_000


def tabpfn_model(task: str):
    if not os.environ.get("TABPFN_TOKEN"):
        raise ValueError("Set TABPFN_TOKEN in .env.local before making predictions.")
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    estimator = TabPFNClassifier if task == "classification" else TabPFNRegressor
    return estimator.create_default_for_version("v4")


def predict(data: pd.DataFrame, plan: Plan, model_factory: Callable = tabpfn_model) -> dict:
    if not plan.target:
        raise ValueError("Prediction requires a target column.")
    if not plan.features or len(set(plan.features)) != len(plan.features):
        raise ValueError("Choose a nonempty list of unique features.")
    if plan.target in plan.features:
        raise ValueError("The target cannot appear in the features (target leakage).")
    if any(item.column == plan.target for item in plan.filters):
        raise ValueError("Prediction filters cannot use the missing target column.")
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
    if len(train) > MAX_TRAIN_ROWS or len(plan.features) > MAX_FEATURES:
        raise ValueError(
            f"Local TabPFN budget exceeded: at most {MAX_TRAIN_ROWS} training rows "
            f"and {MAX_FEATURES} features. The hosted model may have stricter limits."
        )
    if train[plan.features].isna().all().any():
        raise ValueError("Every feature needs at least one observed training value.")
    missing_query = {name: int(query[name].isna().sum()) for name in plan.features}
    unavailable = [name for name, count in missing_query.items() if count == len(query)]
    if unavailable:
        raise ValueError(
            "Query feature values are missing for every requested row: " + ", ".join(unavailable)
        )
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
    options = {"output_type": "median"} if plan.task == "regression" else {}
    predicted = np.asarray(model.predict(query[plan.features], **options))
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
    else:
        try:
            quantiles = model.predict(
                query[plan.features], output_type="quantiles", quantiles=[0.1, 0.9]
            )
        except TypeError:
            quantiles = None  # Older compatible backends may lack quantile output.
        if quantiles is not None:
            lower, upper = [np.asarray(level, dtype=float) for level in quantiles]
            if lower.shape != predicted.shape or upper.shape != predicted.shape:
                raise ValueError("Prediction backend returned malformed quantiles.")
            if not np.isfinite(lower).all() or not np.isfinite(upper).all():
                raise ValueError("Prediction backend returned nonfinite quantiles.")
            if (lower > upper).any():
                raise ValueError("Prediction backend returned reversed quantiles.")
            for row, lo, hi in zip(rows, lower, upper):
                row["model_q10"] = float(lo)
                row["model_q90"] = float(hi)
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
        "point_estimate": options.get("output_type", "class"),
        "requested_model_path": getattr(model, "model_path", None),
        "training_rows": len(train),
        "query_rows": len(query),
        "preflight": {
            "task": plan.task,
            "training_rows": len(train),
            "query_rows": len(query),
            "feature_columns": len(plan.features),
            "query_missing_by_feature": missing_query,
            "local_max_training_rows": MAX_TRAIN_ROWS,
            "local_max_features": MAX_FEATURES,
            "server_limits": "Validated by tabpfn-client for the selected hosted model",
        },
        "rows": rows,
        "caveat": "Model estimates, not guarantees. q10/q90 are model quantiles, not "
        "calibrated coverage. No held-out quality evaluation was run in this request. "
        "Features must be known at prediction time and exclude outcome proxies.",
    }
