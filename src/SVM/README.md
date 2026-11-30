# SVM: Support vector machine

Standalone prediction of activity for peptide–pathogen pairs using mean-pooled
peptide and genome embeddings, concatenated in that order.

## Setup

Follow the main README's [installation instructions](../../README.md#installation)
to create the environment, then run the examples below from the repository root.

## Optimized defaults

The selected inductive variant uses an **RBF kernel**, **C=1**, **gamma=scale**,
probability estimates enabled, and seed **42**. Embeddings are concatenated without
additional scaling, matching the selected model. The supplied `data/weights/SVM.pkl`
has validation MacroF1 **67.96%**. Training fits one configured model.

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
Both `python src/SVM/train.py` and `python -m src.SVM.train` are supported.
Use `--help` for all options.

## Train, test, and predict

```bash
python src/SVM/train.py --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --output-dir results/SVM --kernel rbf --C 1 --gamma scale

# Evaluate the supplied model on labeled pairs.
python src/SVM/test.py --input data/csvs/supervision_edges/test.csv \
  --output results/SVM/test_predictions.csv

# queries.csv needs only ID and Pathogens.
python src/SVM/predict.py --input queries.csv \
  --output results/SVM/predictions.csv

# Use your newly trained model.
python src/SVM/predict.py --input queries.csv \
  --weights results/SVM/SVM.pkl --output results/SVM/new_predictions.csv
```

Custom embedding directories: `--protein-emb-dir PATH --genomic-emb-dir PATH`.
Custom dimensions for training or a raw checkpoint: `--prot-emb-size N --gen-emb-size N`.
Training writes `SVM.pkl`, `model_config.json`, and validation predictions/metrics.
A saved `model_config.json`
beside the weights is read automatically during test/predict; its feature dimensions
and architecture take precedence over command-line architecture defaults.
Use `--config PATH` if the configuration is stored elsewhere. Keep each model's
weights and configuration together when moving them.

Use `--kernel`, `--C`, and `--gamma` to change training settings. Classification
uses the positive-class probability at the requested threshold, rather than
`SVC.predict`, matching the original evaluation. Load only trusted pickle files.
The supplied SVM was serialized with scikit-learn **1.6.0**.

## Files

- `train.py`, `test.py`, `predict.py`: command entry points.
- `../classical.py`: shared classical-model command implementation.
- `../utils.py`: CSV loading, embeddings, paths, and metrics.
