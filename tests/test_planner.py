import json

import httpx
import pandas as pd
import pytest

from predictive_agent.planner import OllamaPlanner


def test_planner_sends_schema_and_validates_llm_response():
    def respond(request):
        body = json.loads(request.content)
        assert body["format"]["properties"]["route"]
        assert body["stream"] is False
        assert "recorded values" in body["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "route": "lookup",
                            "reason": "Recorded production",
                            "operation": "sum",
                            "column": "made",
                        }
                    )
                }
            },
        )

    planner = OllamaPlanner(client=httpx.Client(transport=httpx.MockTransport(respond)))
    plan = planner("How many were made?", pd.DataFrame({"made": [12, 30]}))
    assert plan.route == "lookup"
    assert plan.column == "made"


def test_planner_rejects_malformed_model_output():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"message": {"content": '{"route":"execute_shell"}'}}
            )
        )
    )
    with pytest.raises(ValueError, match="valid plan"):
        OllamaPlanner(client=client)("Anything", pd.DataFrame({"x": [1]}))


def test_connection_error_has_actionable_message():
    def fail(request):
        raise httpx.ConnectError("offline", request=request)

    client = httpx.Client(transport=httpx.MockTransport(fail))
    with pytest.raises(ValueError, match="ollama serve"):
        OllamaPlanner(client=client)("Anything", pd.DataFrame({"x": [1]}))


def test_prediction_plan_requires_feature_selection_in_second_stage():
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            content = {"route": "prediction", "reason": "Unknown outcome"}
        else:
            assert body["format"]["properties"]["features"]["minItems"] == 1
            assert "features" in body["format"]["required"]
            content = {
                "route": "prediction",
                "reason": "Estimate missing values",
                "target": "delay",
                "features": ["hour"],
            }
        return httpx.Response(200, json={"message": {"content": json.dumps(content)}})

    planner = OllamaPlanner(client=httpx.Client(transport=httpx.MockTransport(respond)))
    plan = planner("Predict delay", pd.DataFrame({"hour": [1, 2], "delay": [3, None]}))
    assert plan.features == ["hour"]
    assert len(calls) == 2


def test_rail_plan_removes_target_filter_and_uses_schedule_features():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            content = {"route": "prediction", "reason": "Unknown arrival"}
        else:
            content = {
                "route": "prediction",
                "reason": "Estimate missing arrival delay",
                "target": "arrival_delay_minutes",
                "features": ["station", "scheduled_hour"],
                "filters": [
                    {"column": "travel_date", "op": "eq", "value": "2024-12-24"},
                    {"column": "arrival_delay_minutes", "op": "ne", "value": 0},
                ],
            }
        return httpx.Response(200, json={"message": {"content": json.dumps(content)}})

    data = pd.DataFrame(
        {
            "service": ["ICE 1", "ICE 2"],
            "station": ["Berlin Hbf", "Berlin Hbf"],
            "scheduled_hour": [9, 10],
            "scheduled_minute": [0, 5],
            "weekday": [0, 1],
            "day_of_month": [23, 24],
            "travel_date": ["2024-12-23", "2024-12-24"],
            "arrival_delay_minutes": [2.0, None],
        }
    )
    plan = OllamaPlanner(client=httpx.Client(transport=httpx.MockTransport(respond)))(
        "Which Christmas Eve trains need extra buffer?", data
    )
    assert plan.features == [
        "service",
        "scheduled_hour",
        "scheduled_minute",
        "weekday",
        "day_of_month",
    ]
    assert [item.column for item in plan.filters] == ["travel_date"]
