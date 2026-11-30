# MLP: Multilayer perceptron

Standalone prediction of activity for peptide–pathogen pairs using mean-pooled
peptide and genome embeddings, concatenated in that order.

## Setup

Follow the main README's [installation instructions](../../README.md#installation)
to create the environment, then run the examples below from the repository root.

## Optimized defaults

The selected inductive variant uses **divisor 2**, ReLU, AdamW,
learning rate **0.0001**, and batch size **32**. Training defaults to **50 epochs**
and saves the checkpoint with the highest validation MacroF1. The supplied
`data/weights/MLP.pth` is epoch **45** (zero-based), validation MacroF1 **75.15%**.

## Inputs and outputs

CSV files need `ID` (peptide identifier) and `Pathogens` (pathogen name).
Training and testing also need `Link` (`Positive`/`Negative`) or `Label` (`1`/`0`).
`Sequences` and other metadata columns are optional and are preserved in predictions.
Identifiers must exactly match embedding filenames, including decimal suffixes such as `3178.0`.

Each embedding is a NumPy `.npy` file: `<ID>.npy` or `<Pathogens>.npy`.
Vectors and arrays whose last dimension is the feature size are accepted;
all preceding dimensions are mean-pooled. Defaults are **1280 peptide features**
and **512 pathogen features**. Missing or invalid embeddings produce an error;
input rows are never silently discarded.

Predictions retain input order and duplicates, adding `Prediction Score` (probability
of activity) and `Prediction` (default threshold **0.5**, configurable with `--threshold`).
Testing also writes a sibling `.metrics.json` file. Metrics use the 0–1 scale;
`MacroF1` is the unweighted mean of positive-class F1 across pathogens.
Undefined AUROC/average precision values are written as JSON `null`.

All default data and weight paths resolve from this repository, independently of the
working directory. Explicit relative paths resolve from your working directory.
Run examples below from the repository root; use an absolute script path from elsewhere.
Both `python src/MLP/train.py` and `python -m src.MLP.train` are supported.
Use `--help` for all options.

## Train, test, and predict

```bash
python src/MLP/train.py --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --output-dir results/MLP --epochs 50

# Evaluate the supplied model on labeled pairs.
python src/MLP/test.py --input data/csvs/supervision_edges/test.csv \
  --output results/MLP/test_predictions.csv

# queries.csv needs only ID and Pathogens.
python src/MLP/predict.py --input queries.csv \
  --output results/MLP/predictions.csv

# Use your newly trained model.
python src/MLP/predict.py --input queries.csv \
  --weights results/MLP/MLP.pth --output results/MLP/new_predictions.csv
```

Custom embedding directories: `--protein-emb-dir PATH --genomic-emb-dir PATH`.
Custom dimensions for training or a raw checkpoint: `--prot-emb-size N --gen-emb-size N`.
Training writes `MLP.pth`, `model_config.json`, and validation predictions/metrics.
Neural training also writes `validation_metrics.csv`. A saved `model_config.json`
beside the weights is read automatically during test/predict; its feature dimensions
and architecture take precedence over command-line architecture defaults.
Use `--config PATH` if the configuration is stored elsewhere. Keep each model's
weights and configuration together when moving them.

`--divisor` changes network width; it must be at least 2. `--batch-size` must
be at least 2 for training. A final singleton batch is merged into the previous
batch so no training pairs are dropped. `--device cpu` forces CPU execution.

## Files

- `train.py`, `test.py`, `predict.py`: command entry points.
- `cli.py`, `model.py`, `dataset.py`: MLP implementation.
- `../utils.py`: CSV loading, embeddings, paths, and metrics.
