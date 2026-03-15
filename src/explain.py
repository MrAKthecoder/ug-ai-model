from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Export simple explanation artifacts")
    parser.add_argument("--predictions", default="checkpoints/baseline/test_metrics.json")
    parser.add_argument("--sample-csv", default="data/splits/test.csv")
    parser.add_argument("--out", default="logs/explanations_summary.json")
    args = parser.parse_args()

    sample_df = pd.read_csv(args.sample_csv)
    out = {
        "num_samples": int(len(sample_df)),
        "explanation_note": "Use span weights from optional span-graph head during advanced runs.",
        "artifacts": {
            "metrics": args.predictions,
            "sample_source": args.sample_csv,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved explanation summary to {out_path}")


if __name__ == "__main__":
    main()
