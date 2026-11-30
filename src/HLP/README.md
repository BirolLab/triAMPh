# HLP: heterogeneous graph link predictor

HLP predicts activity for peptide–pathogen pairs using a heterogeneous graph attention
network. Peptides and pathogens have separate input projections and six ordered
metapaths. This implementation retains the architecture of the released weights.

## Setup

Follow the main README's [installation instructions](../../README.md#installation),
including PyTorch and DGL, then run the examples below from the repository root.

See the [triAMPh architecture](../../README.md#architecture) for the HLP graph and ensemble overview.

## Optimized defaults

The best inductive run (`2025-11-28_18-47-50`, epoch **778**, zero-based) achieved
validation MacroF1 **74.40%**. Defaults match that run:

| Parameter | Default |
|---|---:|
| Peptide / genome feature size | 1280 / 512 |
| Projected input / hidden size | 256 / 64 |
| Attention heads / semantic attention size | 4 / 128 |
| Dropout fraction | 0.5 |
| Peptide / genome distance percentile | 15 / 30 |
| Self embeddings / self loops | disabled / enabled |
| Adam learning rate / seed | 0.0001 / 123 |
| Training epochs / early-stopping patience | 2000 / 2000 |

Training saves the model and projector together at the highest **validation MacroF1**,
including epoch zero. Early stopping monitors validation loss with epsilon 0.0001.
The released files are `data/weights/HLP.pth` and
`data/weights/HLP_projection_matrices.pth`; both are required.

## Inputs

Supervision CSVs need `ID`, `Pathogens`, and either `Link` (`Positive`/`Negative`)
or `Label` (`1`/`0`). Prediction queries need only `ID` and `Pathogens`.
Identifiers must exactly match embedding filenames, including decimal suffixes.
Sequences are optional. One `.npy` file per peptide/pathogen is required under the
embedding directories. Vectors and arrays ending in the feature dimension are
accepted; the other dimensions are mean-pooled. Missing embeddings are errors.

HLP additionally needs a **message-passing CSV** of known graph context. Only its
positive pairs become active graph edges; negative pairs can supply nodes. An
unlabeled message-passing CSV is treated as all positive. Query/supervision pairs
must not also be positive message-passing edges; overlap raises an error to prevent
label leakage. Similarity edges are recomputed from the projected embeddings.

Training uses explicit train and validation CSVs and a separate message-passing
CSV for each. The supplied splits already partition message-passing and supervision
pairs (the optimized split used 50% message passing); the command does not split
or resample them again. By default, **all training and validation peptide IDs,
including context nodes, must be disjoint**. Use `--no-inductive` for transductive
pair-disjoint splits. Keep test labels out of both training and validation context.
For a custom dataset, prepare these splits before running training.

## Train, test, and predict

Run from the repository root:

```bash
python src/HLP/train.py --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --message-passing data/csvs/message_passing_edges/mp_train.csv \
  --validation-message-passing data/csvs/message_passing_edges/mp_validation.csv \
  --output-dir results/HLP

# Evaluate the released model; both weight paths have repository-relative defaults.
python src/HLP/test.py --input data/csvs/supervision_edges/test.csv \
  --message-passing data/csvs/message_passing_edges/mp_test.csv \
  --output results/HLP/test_predictions.csv

# Unlabeled queries, with appropriate known graph context.
python src/HLP/predict.py --input queries.csv --message-passing context.csv \
  --output results/HLP/predictions.csv

# Your newly trained model and its saved configuration.
python src/HLP/predict.py --input queries.csv --message-passing context.csv \
  --weights results/HLP/HLP.pth \
  --projector-weights results/HLP/HLP_projection_matrices.pth \
  --output results/HLP/new_predictions.csv
```

`python -m src.HLP.train` also works. From another directory, use the absolute
script path. Default paths resolve from the repository; explicit relative paths
resolve from the working directory. Use `--help` for all options.

Override embeddings with `--protein-emb-dir PATH --genomic-emb-dir PATH` and dimensions
with `--prot-emb-size N --gen-emb-size N`. Use `--device cpu` to force CPU execution.
For custom architecture settings, training writes `model_config.json`; test/predict
automatically read it beside the weights. Its dimensions and model parameters take
precedence over command-line architecture defaults. Use `--config PATH` to load it
from elsewhere. The projector defaults to `HLP_projection_matrices.pth` beside the
model. Keep both weights and their configuration together when moving a trained model.

Predictions preserve input rows, order, and duplicates, adding `Prediction Score`
(probability of activity) and `Prediction` (threshold 0.5; change with `--threshold`).
Testing also writes `.metrics.json` with metrics on the 0–1 scale. `MacroF1` is the
mean of positive-class F1 across pathogens; undefined metrics are JSON `null`.
Training also writes validation history and predictions from its best checkpoint.

HLP scores depend on the full supplied graph and node set: evaluate queries together
with the same context when comparing results. Graph similarity computation uses
pairwise distance matrices, so memory grows quadratically with node count.

## Files

- `train.py`, `test.py`, `predict.py`: standalone commands.
- `cli.py`: training, checkpoint selection, and inference.
- `dataset.py`: graph construction and ordered query edges.
- `model.py`: projector, heterogeneous attention, and link prediction.
- `utils.py`, `constants.py`: model defaults, metapaths, and edge types.
- `../utils.py`: shared CSV, embedding, and evaluation helpers.
