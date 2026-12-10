import pandas as pd

from predictive_agent.agent import Agent, Plan


def test_rail_buffer_question_returns_decision_and_historical_lookup():
    data = pd.DataFrame(
        {
            "stop_id": ["old", "eve"],
            "service": ["ICE 1", "ICE 2"],
            "scheduled_arrival": ["2024-12-23 09:00", "2024-12-24 09:00"],
            "arrival_delay_minutes": [4.0, None],
        }
    )
    plan = Plan(
        route="prediction",
        reason="Unknown arrival",
        target="arrival_delay_minutes",
        features=["service"],
    )
    prediction = {
        "answer": "TabPFN predicted one arrival.",
        "rows": [
            {
                "input": data.iloc[1].to_dict(),
                "predicted_value": 7.0,
                "model_q10": 1.0,
                "model_q90": 17.4,
            }
        ],
    }
    result = Agent(lambda *_: plan, predictor=lambda *_: prediction).answer(
        "Which Christmas Eve trains need extra delivery buffer?", data
    )
    report = result["decision_report"]
    assert report["historical_lookup"]["mean_delay_minutes"] == 4.0
    assert report["trains"][0]["recommended_buffer_minutes"] == 18
    assert report["trains"][0]["extra_buffer_minutes"] == 8
    assert "Retrospective" in report["as_of"]
