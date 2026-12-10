"""Validated plans and deterministic execution; LLM output is never executable code."""

from collections.abc import Callable
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    op: Literal["eq", "ne", "gt", "ge", "lt", "le"]
    value: str | int | float | bool


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: Literal["lookup", "prediction", "clarify"]
    reason: str
    filters: list[Filter] = Field(default_factory=list)
    operation: Literal["rows", "count", "sum", "mean", "min", "max"] = "rows"
    column: str | None = None
    target: str | None = None
    features: list[str] = Field(default_factory=list)
    task: Literal["regression", "classification"] = "regression"
    compare_column: str | None = None


def require_columns(data: pd.DataFrame, columns: list[str]) -> None:
    unknown = set(columns) - set(data.columns)
    if unknown:
        raise ValueError(f"Unknown column(s): {', '.join(sorted(unknown))}")


def select(data: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    require_columns(data, [f.column for f in filters])
    selected = data
    for f in filters:
        series = selected[f.column]
        try:
            mask = getattr(series, f.op)(f.value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Filter value is incompatible with {f.column}.") from exc
        selected = selected.loc[mask.fillna(False)]
    return selected


def records(data: pd.DataFrame) -> list[dict]:
    # pandas handles numpy scalars and missing values for portable JSON.
    import json

    return json.loads(data.to_json(orient="records"))


class Agent:
    def __init__(self, planner: Callable, predictor: Callable | None = None):
        self.planner = planner
        self.predictor = predictor

    def answer(self, question: str, data: pd.DataFrame) -> dict:
        if not question.strip():
            raise ValueError("Please provide a question.")
        if data.empty or not data.columns.is_unique or not data.index.is_unique:
            raise ValueError("Provide a nonempty table with unique column names and row indices.")
        if not all(isinstance(c, str) for c in data.columns):
            raise ValueError("Column names must be strings.")
        plan = self.planner(question, data)
        result = {"route": plan.route, "reason": plan.reason, "plan": plan.model_dump()}
        if plan.route == "clarify":
            return {**result, "answer": plan.reason}
        if plan.route == "prediction":
            if self.predictor is None:
                from predictive_agent.prediction import predict

                self.predictor = predict
            prediction = self.predictor(data, plan)
            if (
                plan.target == "arrival_delay_minutes"
                and "buffer" in question.lower()
                and {"stop_id", "service", "scheduled_arrival"}.issubset(data.columns)
            ):
                from predictive_agent.decision import rail_buffer_report

                prediction["decision_report"] = rail_buffer_report(data, prediction)
                decisions = prediction["decision_report"]["trains"]
                if all(row["extra_buffer_minutes"] is not None for row in decisions):
                    extra = sum(row["extra_buffer_minutes"] > 0 for row in decisions)
                    prediction["answer"] += (
                        f" {extra} trains need more than the standard 10-minute buffer "
                        "under the model q90 planning rule."
                    )
                else:
                    prediction["answer"] += (
                        " Buffer recommendations are unavailable because the backend "
                        "did not return regression quantiles."
                    )
            return {**result, **prediction}
        selected = select(data, plan.filters)
        result["matched_rows"] = len(selected)
        if plan.operation == "count":
            return {**result, "value": len(selected), "answer": f"{len(selected)} matching rows."}
        if plan.operation == "rows":
            return {
                **result,
                "rows": records(selected),
                "answer": f"{len(selected)} matching rows from recorded data.",
            }
        if not plan.column:
            raise ValueError("A lookup aggregation requires a column.")
        require_columns(data, [plan.column])
        values = selected[plan.column].dropna()
        if values.empty:
            return {**result, "value": None, "answer": "No rows with recorded values match."}
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError("Aggregations require a numeric column.")
        value = float(getattr(values, plan.operation)())
        return {
            **result,
            "value": value,
            "answer": f"{plan.operation}({plan.column}) = {value:g} from recorded data.",
        }
