# Adaptive Hate Speech Detection (Laptop-Scale)

This project implements a staged version of your proposed architecture:

1. Dynamic Contextual Prototype Embeddings (DCPE)
2. Span-level Dual Contrastive Graph-Augmented head
3. Cross-Modal Implicit Trigger head
4. Temporal-User drift regularization
5. Trust-calibrated ensemble

The default run is a stable binary hate/non-hate baseline on a 10k sample cap, optimized for laptop GPUs.

## Hardware Safety (RTX 4070 Laptop, 8GB VRAM)

Default settings are conservative:

- `distilbert-base-uncased`
- batch size 16 with gradient accumulation 2
- mixed precision (`fp16: true`)
- 3 epochs with early stopping

These settings are designed to avoid overheating and memory spikes on a laptop.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## One-Command Baseline Run

```powershell
./scripts/run_baseline.ps1
```

This will:

1. Download public dataset(s) directly
2. Build a cleaned 10k dataset
3. Create train/val/test and temporal holdout splits
4. Train model
5. Run test evaluation

## Manual Commands

```powershell
python -m src.data.download_public_data --raw-dir data/raw
python -m src.data.prepare_10k --input data/raw/all_sources_merged.csv --out data/processed/dataset_10k.csv --config config/data.yaml
python -m src.data.split --input data/processed/dataset_10k.csv --out-dir data/splits --config config/data.yaml
python -m src.train --data-config config/data.yaml --model-config config/model.yaml --train-config config/train.yaml --splits-dir data/splits
python -m src.eval --model-dir checkpoints/baseline/best_model --test-csv data/splits/test.csv --out checkpoints/baseline/test_metrics.json
```

## Toggle Advanced Modules

Edit `config/model.yaml`:

- `use_dcpe: true`
- `use_span_graph: true`
- `use_implicit_trigger: true`
- `use_temporal_user: true`
- `use_ensemble: true`

Then retrain.

## Expected Runtime

For 10k samples on RTX 4070 laptop GPU (8GB):

- Data download + prepare + split: ~3 to 8 minutes (network dependent)
- Training (3 epochs): ~12 to 25 minutes
- Test eval: ~1 to 3 minutes
- Total typical: ~16 to 36 minutes

If optional extra dataset is unavailable, the run still proceeds using `tweet_eval/hate`.

## Notes

- This is research code and a strong baseline scaffold.
- Keep user identifiers anonymized before enabling temporal-user regularization in real deployments.
