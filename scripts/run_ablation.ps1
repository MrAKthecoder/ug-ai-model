$ErrorActionPreference = 'Stop'

# Baseline
python -m src.train --data-config config/data.yaml --model-config config/model.yaml --train-config config/train.yaml --splits-dir data/splits

# Example ablation: enable DCPE
Copy-Item config/model.yaml config/model_dcpe.yaml -Force
(Get-Content config/model_dcpe.yaml) -replace 'use_dcpe: false', 'use_dcpe: true' | Set-Content config/model_dcpe.yaml
python -m src.train --data-config config/data.yaml --model-config config/model_dcpe.yaml --train-config config/train.yaml --splits-dir data/splits
