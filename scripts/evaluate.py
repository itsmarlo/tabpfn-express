import argparse
import json
from pathlib import Path

import pandas as pd

from predictive_agent.evaluation import evaluate_result

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Score Santa's historical Christmas Eve backtest")
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    scores = evaluate_result(
        result,
        pd.read_csv(ROOT / "data/rail.csv"),
        pd.read_csv(ROOT / "data/rail_holdout_truth.csv"),
    )
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
