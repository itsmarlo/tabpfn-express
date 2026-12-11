import json

from predictive_agent import cli
from predictive_agent.agent import Plan


def test_cli_saves_the_plan_and_exact_lookup_result(tmp_path, monkeypatch, capsys):
    source = tmp_path / "trains.csv"
    source.write_text("delay\n2\n4\n")
    output = tmp_path / "answer.json"
    monkeypatch.setattr(
        "sys.argv", ["bahn-agent", str(source), "Average delay?", "--output", str(output)]
    )
    plan = Plan(route="lookup", reason="Recorded outcomes", operation="mean", column="delay")
    monkeypatch.setattr(cli, "OllamaPlanner", lambda **_: lambda *_: plan)
    assert cli.main() == 0
    assert json.loads(output.read_text())["value"] == 3
    assert "Route: lookup" in capsys.readouterr().out


def test_cli_rejects_duplicate_headers_before_planning(tmp_path, monkeypatch, capsys):
    source = tmp_path / "trains.csv"
    source.write_text("delay,delay\n2,4\n")
    monkeypatch.setattr("sys.argv", ["bahn-agent", str(source), "Average?"])
    assert cli.main() == 1
    assert "unique" in capsys.readouterr().err


def test_cli_redacts_credentials_from_provider_errors(tmp_path, monkeypatch, capsys):
    source = tmp_path / "trains.csv"
    source.write_text("delay\n2\n")
    monkeypatch.setattr("sys.argv", ["bahn-agent", str(source), "Predict?"])
    monkeypatch.setenv("TABPFN_TOKEN", "test-secret-sentinel")

    def fail(*_):
        raise ValueError("Invalid token test-secret-sentinel")

    monkeypatch.setattr(cli, "OllamaPlanner", lambda **_: fail)
    assert cli.main() == 1
    error = capsys.readouterr().err
    assert "test-secret-sentinel" not in error
    assert "[redacted]" in error


def test_prediction_table_shows_inputs_interval_and_drivers():
    result = {
        "features_used": ["hour"],
        "rows": [
            {
                "row_index": 7,
                "input": {"hour": 9, "id": "x"},
                "predicted_value": 4.04,
                "interval_80": [1.0, 12.5],
                "top_drivers": {"hour": 1.5},
            }
        ],
    }
    table = cli.prediction_table(result)
    assert table.to_dict("records") == [
        {
            "row": 7,
            "hour": 9,
            "prediction": 4.0,
            "80% interval": "1.0 to 12.5",
            "drivers": "hour +1.5",
        }
    ]
