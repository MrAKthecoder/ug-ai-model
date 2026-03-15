from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from datasets import DatasetDict, load_dataset


def _normalize_columns(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    text_col = None
    for cand in ["text", "tweet", "comment", "content"]:
        if cand in df.columns:
            text_col = cand
            break
    if text_col is None:
        raise ValueError(f"No text column found for source {source_name}: {list(df.columns)}")

    if "label" not in df.columns:
        for cand in ["class", "target", "hate", "is_hate"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "label"})
                break

    if "label" not in df.columns:
        raise ValueError(f"No label column found for source {source_name}: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "text": df[text_col].astype(str),
            "label_raw": df["label"],
            "source": source_name,
        }
    )
    return out


def _binary_map(series: pd.Series, source_name: str) -> pd.Series:
    if source_name == "tweet_eval_hate":
        # tweet_eval/hate uses 0=non-hate, 1=hate
        return series.astype(int)

    # Generic fallback: try numeric parse, map >0 to hate.
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return (numeric.fillna(0) > 0).astype(int)

    lowered = series.astype(str).str.lower().str.strip()
    hate_tokens = {"hate", "hateful", "offensive", "toxic", "abusive", "1", "true", "yes"}
    return lowered.isin(hate_tokens).astype(int)


def download_tweet_eval_hate() -> pd.DataFrame:
    ds: DatasetDict = load_dataset("tweet_eval", "hate")
    parts = []
    for split_name in ["train", "validation", "test"]:
        frame = ds[split_name].to_pandas()
        frame = _normalize_columns(frame, "tweet_eval_hate")
        frame["label"] = _binary_map(frame["label_raw"], "tweet_eval_hate")
        frame["split_original"] = split_name
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def download_hate_speech18_optional() -> pd.DataFrame:
    # Optional secondary source. If unavailable in an environment, we skip safely.
    ds = load_dataset("hate_speech18")
    split = next(iter(ds.keys()))
    frame = ds[split].to_pandas()
    frame = _normalize_columns(frame, "hate_speech18")
    frame["label"] = _binary_map(frame["label_raw"], "hate_speech18")
    frame["split_original"] = split
    return frame


def download_tweet_eval_offensive() -> pd.DataFrame:
    """tweet_eval/offensive: 0=not-offensive, 1=offensive (threats, insults, toxic)."""
    ds: DatasetDict = load_dataset("tweet_eval", "offensive")
    parts = []
    for split_name in ["train", "validation", "test"]:
        frame = ds[split_name].to_pandas()
        # Rename 'label' col preserved by _normalize_columns via label_raw path
        frame = frame.rename(columns={"label": "label_raw_orig"})
        frame["text"] = frame["text"].astype(str)
        frame["label_raw"] = frame["label_raw_orig"]
        frame["source"] = "tweet_eval_offensive"
        frame["split_original"] = split_name
        # label: 1=offensive → treat as harmful (label=1), 0=not-offensive → label=0
        frame["label"] = (frame["label_raw"] > 0).astype(int)
        parts.append(frame[["text", "label_raw", "label", "source", "split_original"]])
    return pd.concat(parts, ignore_index=True)


def download_civil_comments_optional() -> pd.DataFrame:
    """civil_comments: toxicity >= 0.5 → label=1, otherwise label=0. Cap at 6k rows."""
    ds = load_dataset("civil_comments", trust_remote_code=True)
    split = "train"
    frame = ds[split].to_pandas()
    frame = frame[["text", "toxicity"]].copy()
    frame["label"] = (frame["toxicity"] >= 0.5).astype(int)
    frame["label_raw"] = frame["label"]
    frame["source"] = "civil_comments"
    frame["split_original"] = split
    # Cap at 3k toxic + 3k non-toxic to avoid dominating the corpus
    toxic = frame[frame["label"] == 1].sample(n=min(3000, (frame["label"] == 1).sum()), random_state=42)
    safe = frame[frame["label"] == 0].sample(n=min(3000, (frame["label"] == 0).sum()), random_state=42)
    return pd.concat([toxic, safe], ignore_index=True)[["text", "label_raw", "label", "source", "split_original"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public hate-speech datasets into data/raw")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_frames = []

    tweet_eval_df = download_tweet_eval_hate()
    tweet_eval_path = raw_dir / "tweet_eval_hate.csv"
    tweet_eval_df.to_csv(tweet_eval_path, index=False)
    all_frames.append(tweet_eval_df)
    print(f"Saved {len(tweet_eval_df)} rows to {tweet_eval_path}")

    try:
        hs18_df = download_hate_speech18_optional()
        hs18_path = raw_dir / "hate_speech18.csv"
        hs18_df.to_csv(hs18_path, index=False)
        all_frames.append(hs18_df)
        print(f"Saved {len(hs18_df)} rows to {hs18_path}")
    except Exception as exc:
        print(f"Optional source hate_speech18 unavailable, skipping. Reason: {exc}")

    try:
        offensive_df = download_tweet_eval_offensive()
        offensive_path = raw_dir / "tweet_eval_offensive.csv"
        offensive_df.to_csv(offensive_path, index=False)
        all_frames.append(offensive_df)
        print(f"Saved {len(offensive_df)} rows to {offensive_path}")
    except Exception as exc:
        print(f"Optional source tweet_eval_offensive unavailable, skipping. Reason: {exc}")

    try:
        civil_df = download_civil_comments_optional()
        civil_path = raw_dir / "civil_comments.csv"
        civil_df.to_csv(civil_path, index=False)
        all_frames.append(civil_df)
        print(f"Saved {len(civil_df)} rows to {civil_path}")
    except Exception as exc:
        print(f"Optional source civil_comments unavailable, skipping. Reason: {exc}")

    merged = pd.concat(all_frames, ignore_index=True)
    merged_path = raw_dir / "all_sources_merged.csv"
    merged.to_csv(merged_path, index=False)
    print(f"Saved merged dataset with {len(merged)} rows to {merged_path}")


if __name__ == "__main__":
    main()
