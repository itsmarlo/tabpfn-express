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
