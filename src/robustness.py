from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def obfuscate_text(s: str) -> str:
    return (
        s.replace("a", "@")
        .replace("i", "1")
        .replace("o", "0")
        .replace("s", "$")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create lightweight adversarial text variants")
    parser.add_argument("--input", default="data/splits/test.csv")
    parser.add_argument("--out", default="data/processed/test_adversarial.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["text_adv"] = df["text"].astype(str).map(obfuscate_text)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(json.dumps({"rows": len(df), "out": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
