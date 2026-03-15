# pyright: reportCallIssue=false, reportArgumentType=false

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.metrics import compute_metrics_np
from src.models.model import AdaptiveHateModel
from src.utils import ensure_dir, load_yaml, set_seed


class HateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_length: int):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


@dataclass
class TrainPaths:
    train_csv: Path
    val_csv: Path
    test_csv: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train adaptive hate-speech model")
    parser.add_argument("--data-config", default="config/data.yaml")
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--train-config", default="config/train.yaml")
    parser.add_argument("--splits-dir", default="data/splits")
    return parser.parse_args()


def load_paths(splits_dir: str) -> TrainPaths:
    root = Path(splits_dir)
    return TrainPaths(
        train_csv=root / "train.csv",
        val_csv=root / "val.csv",
        test_csv=root / "test.csv",
    )


def main() -> None:
    args = parse_args()
    data_cfg = load_yaml(args.data_config)
    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)

    set_seed(int(data_cfg.get("seed", 42)))

    paths = load_paths(args.splits_dir)
    train_df = pd.read_csv(paths.train_csv)
    val_df = pd.read_csv(paths.val_csv)

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.get("backbone_model", "distilbert-base-uncased"))
    max_length = int(model_cfg.get("max_length", 192))

    train_ds = HateDataset(train_df, tokenizer, max_length)
    val_ds = HateDataset(val_df, tokenizer, max_length)

    model = AdaptiveHateModel(model_cfg)

    output_dir = ensure_dir(train_cfg.get("output_dir", "checkpoints/baseline"))
    logging_dir = ensure_dir(train_cfg.get("logging_dir", "logs"))

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        logging_dir=str(logging_dir),
        learning_rate=float(train_cfg.get("learning_rate", 2e-5)),
        per_device_train_batch_size=int(train_cfg.get("train_batch_size", 16)),
        per_device_eval_batch_size=int(train_cfg.get("eval_batch_size", 16)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 2)),
        num_train_epochs=int(train_cfg.get("num_train_epochs", 3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(train_cfg.get("warmup_ratio", 0.1)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        fp16=bool(train_cfg.get("fp16", True)),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "f1_macro")),
        greater_is_better=True,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=lambda p: compute_metrics_np(
            p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions,
            p.label_ids[0] if isinstance(p.label_ids, tuple) else p.label_ids,
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=int(train_cfg.get("early_stopping_patience", 2)))],
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    metrics_path = output_dir / "val_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=2)
    print(f"Validation metrics saved to {metrics_path}")

    best_dir = output_dir / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), best_dir / "pytorch_model.bin")
    with open(best_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)
    tokenizer.save_pretrained(str(best_dir))


if __name__ == "__main__":
    main()
