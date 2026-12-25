import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from predictive_agent.control_room import plan_buffers, reveal
from predictive_agent.rail_data import TARGET

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def replay():
    return json.loads((DATA / "control_room.json").read_text())["buffer"]


def test_replay_matches_benchmark_and_keeps_truth_separate():
    result = replay()
    assert result["requested_model_path"] == "v4_default"
    assert all(r["input"][TARGET] is None for r in result["rows"])
    truth = pd.read_csv(DATA / "rail_holdout_truth.csv")
    start = plan_buffers(result, 0)
    assert "Actual" not in start and "Covered" not in start
    scored = reveal(start, truth.iloc[::-1])
    assert scored.Covered.sum() == 20
    assert scored.Buffer.mean() == 20.4
    assert round((scored.Actual - scored.Median).abs().mean(), 2) == 6.11
    prev = start.set_index("stop_id").Buffer.sort_index()
    for risk in range(5, 101, 5):
        current = plan_buffers(result, risk).set_index("stop_id").Buffer.sort_index()
        assert (current <= prev).all() and (current >= 10).all()
        prev = current
    assert reveal(plan_buffers(result, 100), truth).Covered.sum() == 17
    with pytest.raises(ValueError, match="missing"):
        reveal(start, truth.iloc[1:])


def test_missing_quantiles_cannot_silently_change_the_policy():
    result = replay()
    del result["rows"][0]["model_q90"]
    with pytest.raises(ValueError, match="q90"):
        plan_buffers(result, 0)


def test_reveal_slider_hide_and_reset_on_routing_change():
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["20", "12", "20.4 min", "Hidden"]
    app.button[0].click().run()
    assert app.metric[-1].value == "20 / 20"
    app.slider[0].set_value(100).run()
    assert app.metric[-1].value == "17 / 20"
    app.button[0].click().run()
    assert app.metric[-1].value == "Hidden" and not app.success
    app.button[0].click().run()
    choices = app.selectbox[0].options
    app.selectbox[0].select(choices[1]).run()
    assert not app.slider and not app.metric and not app.exception
    app.selectbox[0].select(choices[0]).run()
    assert app.slider[0].value == 0 and app.metric[-1].value == "Hidden"


def test_live_mode_only_calls_agent_on_submit(monkeypatch):
    calls = []

    def answer(self, question, data):
        assert data[TARGET].isna().sum() == 20
        calls.append(question)
        return replay()

    monkeypatch.setattr("predictive_agent.agent.Agent.answer", answer)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.selectbox[0].select(app.selectbox[0].options[-1]).run()
    app.text_input[0].input("Predict delays")
    app.button[0].click().run()
    app.slider[0].set_value(50).run()
    app.button[1].click().run()
    assert not app.exception and calls == ["Predict delays"]
    assert app.metric[-1].value != "Hidden"
