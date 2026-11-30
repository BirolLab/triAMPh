# XGBoost: Gradient boosted trees

Standalone prediction of activity for peptide–pathogen pairs using mean-pooled
peptide and genome embeddings, concatenated in that order.

## Setup

Follow the main README's [installation instructions](../../README.md#installation)
to create the environment, then run the examples below from the repository root.

## Optimized defaults

The selected inductive variant uses **1600 estimators**, maximum depth **12**,
learning rate **0.01**, binary logistic objective, and seed **42**.
The supplied `data/weights/XGBoost.json` has validation MacroF1 **75.41%**.
Training fits one configured model and reports its validation metrics.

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
Both `python src/XGBoost/train.py` and `python -m src.XGBoost.train` are supported.
Use `--help` for all options.

## Train, test, and predict

```bash
python src/XGBoost/train.py --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --output-dir results/XGBoost --n-estimators 1600 --max-depth 12

# Evaluate the supplied model on labeled pairs.
python src/XGBoost/test.py --input data/csvs/supervision_edges/test.csv \
  --output results/XGBoost/test_predictions.csv

# queries.csv needs only ID and Pathogens.
python src/XGBoost/predict.py --input queries.csv \
  --output results/XGBoost/predictions.csv

# Use your newly trained model.
python src/XGBoost/predict.py --input queries.csv \
  --weights results/XGBoost/XGBoost.json --output results/XGBoost/new_predictions.csv
```

Custom embedding directories: `--protein-emb-dir PATH --genomic-emb-dir PATH`.
Custom dimensions for training or a raw checkpoint: `--prot-emb-size N --gen-emb-size N`.
Training writes `XGBoost.json`, `model_config.json`, and validation predictions/metrics.
A saved `model_config.json`
beside the weights is read automatically during test/predict; its feature dimensions
and architecture take precedence over command-line architecture defaults.
Use `--config PATH` if the configuration is stored elsewhere. Keep each model's
weights and configuration together when moving them.

Use `--n-estimators`, `--max-depth`, `--learning-rate`, and `--n-jobs`
to change training settings. The old `train_XGBoost.py` and `test_XGBoost.py`
filenames remain aliases for the standalone commands.

## Files

- `train.py`, `test.py`, `predict.py`: command entry points.
- `../classical.py`: shared classical-model command implementation.
- `../utils.py`: CSV loading, embeddings, paths, and metrics.
