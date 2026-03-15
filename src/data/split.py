from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import load_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Create random and temporal splits")
    parser.add_argument("--input", type=str, default="data/processed/dataset_10k.csv")
    parser.add_argument("--out-dir", type=str, default="data/splits")
    parser.add_argument("--config", type=str, default="config/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    df = pd.read_csv(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ratio = float(cfg.get("train_ratio", 0.8))
    val_ratio = float(cfg.get("val_ratio", 0.1))

    train_df, temp_df = train_test_split(df, train_size=train_ratio, stratify=df["label"], random_state=seed)
    val_size_adjusted = val_ratio / (1.0 - train_ratio)
    val_df, test_df = train_test_split(temp_df, train_size=val_size_adjusted, stratify=temp_df["label"], random_state=seed)

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    # Temporal holdout proxy: keep last 10% from deterministic ordering as newest.
    ordered_df = df.reset_index(drop=True).copy()
    holdout_n = max(1, int(len(ordered_df) * float(cfg.get("temporal_holdout_ratio", 0.1))))
    temporal_train = ordered_df.iloc[:-holdout_n]
    temporal_holdout = ordered_df.iloc[-holdout_n:]

    temporal_train.to_csv(out_dir / "temporal_train.csv", index=False)
    temporal_holdout.to_csv(out_dir / "temporal_holdout.csv", index=False)

    print(f"Random split saved to {out_dir}")
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print(f"Temporal split: train={len(temporal_train)} holdout={len(temporal_holdout)}")


if __name__ == "__main__":
    main()
