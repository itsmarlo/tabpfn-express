"""Command-line entry point; secrets are read only from the environment or .env.local."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from predictive_agent.agent import Agent
from predictive_agent.planner import OllamaPlanner


def prediction_table(result: dict) -> pd.DataFrame:
    """Model inputs next to each estimate, its interval and its strongest drivers."""
    table = []
    for row in result["rows"]:
        line = {"row": row["row_index"]}
        line.update({name: row["input"].get(name) for name in result["features_used"]})
        line["prediction"] = row["predicted_value"]
        if "interval_80" in row:
            low, high = row["interval_80"]
            line["prediction"] = round(row["predicted_value"], 1)
            line["80% interval"] = f"{low:.1f} to {high:.1f}"
        if "confidence" in row:
            line["confidence"] = f"{row['confidence']:.0%}"
        if "top_drivers" in row:
            # Regression drivers are signed minutes; classification ones are unsigned strengths.
            fmt = "{:g}" if "confidence" in row else "{:+g}"
            line["drivers"] = ", ".join(
                f"{k} {fmt.format(v)}" for k, v in row["top_drivers"].items()
            )
        table.append(line)
    return pd.DataFrame(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a CSV a lookup or prediction question.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("question")
    parser.add_argument("--model", help="Ollama model; defaults to OLLAMA_MODEL or qwen3.5:latest")
    parser.add_argument("--output", type=Path, help="Save the full plan and result as JSON")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env.local", override=False)
    try:
        # Inspect the raw header: pandas otherwise silently renames duplicate columns.
        import csv

        with args.csv.open(newline="", encoding="utf-8-sig") as handle:
            header = next(csv.reader(handle), [])
        if (
            not header
            or any(not name.strip() for name in header)
            or len(set(header)) != len(header)
        ):
            raise ValueError("CSV needs a nonempty header with unique, nonblank column names.")
        data = pd.read_csv(args.csv, encoding="utf-8-sig")
        result = Agent(OllamaPlanner(model=args.model)).answer(args.question, data)
        serialized = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n")
        print(f"Route: {result['route']} — {result['reason']}")
        print(result["answer"])
        for check in result.get("checks", []):
            print(f"  check: {check}")
        if result.get("feature_importance"):
            ranked = ", ".join(f"{k} {v:g}" for k, v in result["feature_importance"].items())
            print(f"Feature importance (mean |SHAP|): {ranked}")
        if "decision_report" in result:
            report = result["decision_report"]
            lookup = report["historical_lookup"]
            print(report["as_of"])
            print(
                f"Recorded history: {lookup['recorded_arrivals']} arrivals, "
                f"mean {lookup['mean_delay_minutes']:.1f} min, "
                f"median {lookup['median_delay_minutes']:.1f} min, "
                f"p90 {lookup['p90_delay_minutes']:.1f} min."
            )
            print(report["policy"])
            print(pd.DataFrame(report["trains"]).drop(columns=["stop_id"]).to_string(index=False))
        elif result.get("route") == "prediction":
            print(prediction_table(result).to_string(index=False))
        elif "rows" in result:
            print(pd.json_normalize(result["rows"]).to_string(index=False))
        if "caveat" in result:
            print(result["caveat"])
        return 0
    except Exception as exc:  # noqa: BLE001 — CLI boundary sanitizes provider exceptions.
        # Provider exception text can include request details; never dump it or credentials.
        if isinstance(exc, (ValueError, OSError)):
            message = str(exc)
        else:
            message = (
                f"Provider failure ({type(exc).__name__}). Check your TabPFN token, "
                "account quota, and network connection."
            )
        import os

        token = os.getenv("TABPFN_TOKEN")
        if token:
            message = message.replace(token, "[redacted]")
        print(f"Error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
