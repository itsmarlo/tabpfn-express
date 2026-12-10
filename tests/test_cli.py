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
