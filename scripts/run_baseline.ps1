$ErrorActionPreference = 'Stop'

python -m src.data.download_public_data --raw-dir data/raw
python -m src.data.prepare_10k --input data/raw/all_sources_merged.csv --out data/processed/dataset_10k.csv --config config/data.yaml
python -m src.data.split --input data/processed/dataset_10k.csv --out-dir data/splits --config config/data.yaml
python -m src.train --data-config config/data.yaml --model-config config/model.yaml --train-config config/train.yaml --splits-dir data/splits
python -m src.eval --model-dir checkpoints/baseline/best_model --test-csv data/splits/test.csv --out checkpoints/baseline/test_metrics.json
