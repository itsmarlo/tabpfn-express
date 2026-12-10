import pandas as pd
import pytest

from predictive_agent.agent import Agent, Plan


def test_lookup_uses_recorded_values_without_model_calls():
    data = pd.DataFrame(
        {"toy": ["train", "train", "doll"], "year": [2025, 2026, 2026], "made": [10, 42, 30]}
    )
    plan = Plan(
        route="lookup",
        reason="Recorded production",
        operation="sum",
        column="made",
        filters=[
            {"column": "toy", "op": "eq", "value": "train"},
            {"column": "year", "op": "eq", "value": 2026},
        ],
    )
    result = Agent(planner=lambda *_: plan).answer("How many trains did we make?", data)
    assert result["value"] == 42
    assert result["route"] == "lookup"
    assert result["matched_rows"] == 1


def test_unknown_columns_are_rejected():
    plan = Plan(route="lookup", reason="lookup", operation="sum", column="invented")
    with pytest.raises(ValueError, match="Unknown column"):
        Agent(planner=lambda *_: plan).answer("Total?", pd.DataFrame({"made": [10]}))


def test_empty_lookup_does_not_invent_zero():
    plan = Plan(
        route="lookup",
        reason="lookup",
        operation="sum",
        column="made",
        filters=[{"column": "made", "op": "gt", "value": 100}],
    )
    result = Agent(planner=lambda *_: plan).answer("Total?", pd.DataFrame({"made": [10]}))
    assert result["value"] is None
    assert "No rows" in result["answer"]


def test_clarification_does_not_execute_tools():
    plan = Plan(route="clarify", reason="Which column should be predicted?")
    result = Agent(planner=lambda *_: plan).answer("Predict it", pd.DataFrame({"x": [1]}))
    assert result["route"] == "clarify"
    assert result["answer"] == plan.reason
