from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import load_yaml, set_seed


OBFUSCATION_MAP = str.maketrans(
    {
        "@": "a",
        "$": "s",
        "0": "o",
        "1": "i",
        "3": "e",
        "5": "s",
        "7": "t",
        "!": "i",
    }
)


def clean_text(s: str) -> str:
    s = str(s).lower().translate(OBFUSCATION_MAP)
    s = " ".join(s.split())
    return s.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a balanced 10k dataset")
    parser.add_argument("--input", type=str, default="data/raw/all_sources_merged.csv")
    parser.add_argument("--out", type=str, default="data/processed/dataset_10k.csv")
    parser.add_argument("--config", type=str, default="config/data.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(int(cfg.get("seed", 42)))
    max_samples = int(cfg.get("max_samples", 10000))

    df = pd.read_csv(args.input)
    df = df[["text", "label", "source"]].copy()
    df["text"] = df["text"].astype(str).map(clean_text)
    df = df[df["text"].str.len() > 4]
    df = df.drop_duplicates(subset=["text"], keep="first")

    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df["label"] = (df["label"] > 0).astype(int)

    per_class = max_samples // 2
    hate_df = df[df["label"] == 1]
    non_df = df[df["label"] == 0]

    if len(hate_df) < per_class or len(non_df) < per_class:
        # If class balance not feasible, fallback to stratified max_samples.
        sampled, _ = train_test_split(
            df,
            train_size=min(max_samples, len(df)),
            stratify=df["label"],
            random_state=int(cfg.get("seed", 42)),
        )
    else:
        hate_s = hate_df.sample(n=per_class, random_state=int(cfg.get("seed", 42)))
        non_s = non_df.sample(n=per_class, random_state=int(cfg.get("seed", 42)))
        sampled = pd.concat([hate_s, non_s], ignore_index=True).sample(frac=1.0, random_state=int(cfg.get("seed", 42)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(out_path, index=False)

    stats = sampled["label"].value_counts().to_dict()
    print(f"Saved {len(sampled)} rows to {out_path}")
    print(f"Class counts: {stats}")


if __name__ == "__main__":
    main()
