"""TabPFN is the only prediction backend; there is no silent substitute model."""

import os
from collections.abc import Callable

import numpy as np
import pandas as pd

from predictive_agent.agent import Plan, records, require_columns, select

QUANTILES = [0.1, 0.5, 0.9]  # 80% prediction interval around the median.
MAX_CLASSIFICATION_CLASSES = 20  # More classes than this usually means a numeric target.
MAX_TRAIN_ROWS = 1_000_000
MAX_FEATURES = 20_000


def tabpfn_model(task: str):
    if not os.environ.get("TABPFN_TOKEN"):
        raise ValueError("Set TABPFN_TOKEN in .env.local before making predictions.")
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    return TabPFNClassifier() if task == "classification" else TabPFNRegressor()


def tabpfn_limits():
    """Live API limits (rows, columns, classes); None when the service does not report them."""
    token = os.environ.get("TABPFN_TOKEN")
    if not token:
        return None
    try:
        import tabpfn_client
        from tabpfn_client.estimator import _limit_for_model_path

        tabpfn_client.set_access_token(token)  # Settings are only served to authenticated clients.
        return _limit_for_model_path(None)
    except Exception:  # noqa: BLE001 — limits are advisory; the API still enforces them.
        return None


def tabpfn_explainer(predict_fn, query: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
    """SHAP values from tabpfn-client's batched permutation explainer."""
    from tabpfn_client.explain import permutation_shap

    explanation = permutation_shap(
        predict_fn, query, background=background, n_background=50, random_state=0
    )
    return np.asarray(explanation.values)


def preflight(train: pd.DataFrame, query: pd.DataFrame, plan: Plan, limits) -> tuple[list, list]:
    """Check the data fits TabPFN and drop features that cannot carry information."""
    notes, features = [], []
    for name in plan.features:
        known = train[name].dropna()
        if known.nunique() < 2:
            notes.append(f"Dropped {name}: it has one value in the training rows.")
        elif not pd.api.types.is_numeric_dtype(known) and known.nunique() > 0.5 * len(known):
            notes.append(f"Dropped {name}: it is unique per row, like an identifier or timestamp.")
        elif not pd.api.types.is_numeric_dtype(known) and not query[name].isin(known).any():
            notes.append(f"Dropped {name}: no query value appears in the training rows.")
        else:
            features.append(name)
    if not features:
        raise ValueError("None of the chosen features can inform a prediction. " + " ".join(notes))
    y = train[plan.target]
    if plan.task == "regression":
        if not pd.api.types.is_numeric_dtype(y) or not np.isfinite(y).all():
            raise ValueError("Regression requires finite numeric target values.")
        if y.nunique() <= 2:
            notes.append(f"{plan.target} has only {y.nunique()} values; classification may fit.")
    else:
        if y.nunique() < 2:
            raise ValueError("Classification needs at least two observed classes.")
        max_classes = limits.max_classes if limits else MAX_CLASSIFICATION_CLASSES
        if y.nunique() > min(max_classes, MAX_CLASSIFICATION_CLASSES):
            raise ValueError(
                f"{plan.target} has {y.nunique()} distinct values: too many classes. "
                "Ask for a numeric estimate (regression) instead."
            )
    if limits:
        if len(train) > limits.train_set_max_rows:
            raise ValueError(
                f"{len(train)} training rows exceed TabPFN's {limits.train_set_max_rows}."
            )
        if len(query) > limits.test_set_max_rows:
            raise ValueError(f"{len(query)} query rows exceed TabPFN's {limits.test_set_max_rows}.")
        if len(features) > limits.max_cols:
            raise ValueError(f"{len(features)} features exceed TabPFN's {limits.max_cols}.")
        notes.append(
            f"Fits TabPFN limits: {len(train)} training rows, {len(query)} query rows, "
            f"{len(features)} features."
        )
    else:
        notes.append("TabPFN limits unavailable; the API will enforce them.")
    return features, notes


def predict(
    data: pd.DataFrame,
    plan: Plan,
    model_factory: Callable = tabpfn_model,
    limits_fn: Callable = tabpfn_limits,
    explainer: Callable | None = tabpfn_explainer,
) -> dict:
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
    features, checks = preflight(train, query, plan, limits_fn())
    y = train[plan.target]
    model = model_factory(plan.task)
    x_train, x_query = train[features], query[features]
    model.fit(x_train, y)
    rows = [
        {"row_index": idx, "input": row} for idx, row in zip(query.index.tolist(), records(query))
    ]
    if plan.task == "classification":
        predicted = np.asarray(model.predict(x_query))
        probabilities = np.asarray(model.predict_proba(x_query))
        for row, value, probs in zip(rows, predicted.tolist(), probabilities):
            row["predicted_value"] = value
            row["probabilities"] = dict(zip(map(str, model.classes_), map(float, probs)))
            row["confidence"] = float(probs.max())
        predict_fn = model.predict_proba
    else:
        output = model.predict(x_query, output_type="main", quantiles=QUANTILES)
        low, median, high = (np.asarray(q, dtype=float) for q in output["quantiles"])
        mean = np.asarray(output["mean"], dtype=float)
        if any(a.shape != (len(query),) for a in (low, median, high, mean)):
            raise ValueError("Prediction backend returned malformed quantiles or means.")
        if not all(np.isfinite(a).all() for a in (low, median, high, mean)):
            raise ValueError("Prediction backend returned nonfinite values.")
        if ((low > median) | (median > high)).any():
            raise ValueError("Prediction backend returned reversed quantiles.")
        # The median is the point estimate: delays are skewed, and the median minimises MAE.
        for row, values in zip(rows, zip(median, low, high, mean)):
            row.update(
                predicted_value=values[0],
                interval_80=[values[1], values[2]],
                model_q10=values[1],
                model_q90=values[2],
                predicted_mean=values[3],
            )
        predicted = median
        predict_fn = model.predict
    if len(predicted) != len(query):
        raise ValueError("Prediction backend returned an unexpected number of rows.")
    importance = explain(rows, features, explainer, predict_fn, x_query, x_train)
    return {
        "answer": summarize(plan, rows, len(train), importance),
        "backend": "TabPFN",
        "training_rows": len(train),
        "query_rows": len(query),
        "preflight": {
            "task": plan.task,
            "training_rows": len(train),
            "query_rows": len(query),
            "feature_columns": len(features),
            "query_missing_by_feature": {name: missing_query[name] for name in features},
            "local_max_training_rows": MAX_TRAIN_ROWS,
            "local_max_features": MAX_FEATURES,
            "server_limits": "Validated by tabpfn-client for the selected hosted model",
        },
        "features_used": features,
        "checks": checks,
        "feature_importance": importance,
        "rows": rows,
        "caveat": "Model estimates, not guarantees. The 80% interval is TabPFN's own "
        "uncertainty, not a validated coverage rate. Features must be known at "
        "prediction time and exclude outcome proxies.",
    }


def explain(rows, features, explainer, predict_fn, x_query, x_train) -> dict | None:
    """Global mean |SHAP| per feature, plus each row's strongest drivers."""
    if explainer is None:
        return None
    values = explainer(predict_fn, x_query, x_train)
    if values.ndim == 3:  # Classification: one attribution per class; use the largest.
        values = np.abs(values).max(axis=2)
    for row, contributions in zip(rows, values):
        order = np.argsort(-np.abs(contributions))[:2]
        row["top_drivers"] = {features[i]: round(float(contributions[i]), 2) for i in order}
    scores = np.abs(values).mean(axis=0)
    return {features[i]: round(float(scores[i]), 3) for i in np.argsort(-scores)}


def summarize(plan: Plan, rows: list[dict], n_train: int, importance: dict | None) -> str:
    """Plain-language answer rendered only from computed values."""
    n = len(rows)
    text = f"TabPFN learned from {n_train} labelled rows and estimated {plan.target} for {n} rows."
    if plan.task == "regression":
        values = np.array([r["predicted_value"] for r in rows])
        widths = np.array([r["interval_80"][1] - r["interval_80"][0] for r in rows])
        widest = rows[int(widths.argmax())]
        text += (
            f" Typical estimate {np.median(values):.1f} (range {values.min():.1f} to "
            f"{values.max():.1f}). Typical 80% interval width: {np.median(widths):.1f}."
            f" Least certain: row {widest['row_index']} "
            f"({widest['interval_80'][0]:.1f} to {widest['interval_80'][1]:.1f})."
        )
    else:
        counts = pd.Series([str(r["predicted_value"]) for r in rows]).value_counts()
        mean_conf = np.mean([r["confidence"] for r in rows])
        text += (
            " Predicted classes: "
            + ", ".join(f"{k} ({v})" for k, v in counts.items())
            + f". Average confidence {mean_conf:.0%}."
        )
    if importance:
        top = list(importance)[:2]
        text += " Most influential: " + " and ".join(top) + "."
    return text
