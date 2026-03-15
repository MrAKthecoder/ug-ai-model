from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.metrics import compute_metrics_np
from src.models.model import AdaptiveHateModel


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: PreTrainedTokenizerBase, max_length: int):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        enc = self.tokenizer(
            str(row["text"]),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(row["label"]), dtype=torch.long)
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--model-dir", default="checkpoints/baseline/best_model")
    parser.add_argument("--test-csv", default="data/splits/test.csv")
    parser.add_argument("--out", default="checkpoints/baseline/test_metrics.json")
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    with open(Path(args.model_dir) / "model_config.json", "r", encoding="utf-8") as f:
        model_cfg = json.load(f)
    model = AdaptiveHateModel(model_cfg).to(device)
    state_dict = torch.load(Path(args.model_dir) / "pytorch_model.bin", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    df = pd.read_csv(args.test_csv)
    ds = EvalDataset(df, tokenizer, args.max_length)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in dl:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits.detach().cpu().numpy()
            all_logits.append(logits)
            all_labels.append(labels)

    preds = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    metrics = compute_metrics_np(preds, labels)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Saved test metrics to {out_path}")


if __name__ == "__main__":
    main()
