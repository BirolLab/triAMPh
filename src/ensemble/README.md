# Ensemble: XGBoost + MLP + HLP

The ensemble combines the three predictors' positive-class probabilities using a
logistic-regression meta-learner. Its input columns are always ordered
**XGBoost, MLP, HLP**, matching the released `metalearner.pickle`.

## Setup and released weights

Follow the main README's [installation instructions](../../README.md#installation)
to create the environment, then run the examples below from the repository root.

Inference defaults to these files in `data/weights/`:

| Component | File |
|---|---|
| XGBoost | `XGBoost.json` |
| MLP | `MLP.pth` |
| HLP | `HLP.pth` |
| HLP projector | `HLP_projection_matrices.pth` |
| Meta-learner | `metalearner.pickle` |

The released meta-learner uses logistic regression with `C=0.01`, L2 penalty,
`lbfgs`, `max_iter=100`, and seed `0`. These are also the training defaults.
Load only trusted pickle files; the released meta-learner was saved with
scikit-learn 1.6.0.

The released ensemble was verified on all **6,171 bundled test pairs** across
18 pathogens: test MacroF1 **75.97624%** (75.98% rounded).

## Inputs and predictions

Query CSVs need `ID` and `Pathogens`; labeled CSVs additionally need `Link`
(`Positive`/`Negative`) or `Label` (`1`/`0`). Identifiers must match the embedding
filenames exactly. Embeddings default to `data/peptide_embeddings/<ID>.npy` and
`data/genome_embeddings/<Pathogens>.npy`, with 1280 peptide and 512 pathogen
features. Vectors or arrays ending in the feature dimension are accepted; the
preceding dimensions are mean-pooled. Missing embeddings produce an error.

HLP also needs `--message-passing`, a CSV of known graph context. Positive context
pairs become active graph edges; negative pairs only contribute nodes. An
unlabeled context CSV is treated as all positive. Query pairs must not also be
positive context edges. HLP scores depend on the complete supplied graph and node
set; use the same context and query set when comparing results.

Output CSVs retain every input row, its order, duplicates, and metadata, adding
`XGBoost Score`, `MLP Score`, `HLP Score`, `Prediction Score`, and `Prediction`.
The final class threshold defaults to 0.5 (`--threshold` changes it).
Testing also writes a sibling `.metrics.json`. Metrics use the 0–1 scale;
`MacroF1` is the mean of positive-class F1 across pathogens.

## Test and predict

Run examples from the repository root:

```bash
# Test the released ensemble on the bundled labeled test split.
python src/ensemble/test.py \
  --input data/csvs/supervision_edges/test.csv \
  --message-passing data/csvs/message_passing_edges/mp_test.csv \
  --output results/ensemble/test_predictions.csv

# Score your unlabeled query pairs using appropriate graph context.
python src/ensemble/predict.py --input queries.csv \
  --message-passing context.csv \
  --metalearner data/weights/metalearner.pickle \
  --output results/ensemble/predictions.csv
```

`python -m src.ensemble.test` and `python -m src.ensemble.predict` also work.
Default paths resolve from the repository; explicit relative paths resolve from
the working directory. From another directory, use the absolute script path.
Use `--device cpu` to force CPU execution and `--help` for all options.

## Train the meta-learner

`train.py` freezes the chosen base models and fits a new meta-learner on their
predictions. By default it uses the bundled **validation** pairs and validation
message-passing context, following the original ensemble procedure. These pairs
were held out from fitting the base models, but were also used to select their
variants; they are not an independently reserved calibration set.

```bash
python src/ensemble/train.py \
  --train data/csvs/supervision_edges/validation.csv \
  --message-passing data/csvs/message_passing_edges/mp_validation.csv \
  --output-dir results/ensemble --C 0.01 --max-iter 100 --seed 0

# Reload the trained meta-learner and its recorded base-model configuration.
python src/ensemble/predict.py --input queries.csv \
  --message-passing context.csv \
  --metalearner results/ensemble/metalearner.pickle \
  --output results/ensemble/new_predictions.csv
```

Training writes `metalearner.pickle`, `ensemble_config.json`, and
`train_predictions.csv` with its metrics. Training metrics are **in-sample for the
meta-learner**, not an unbiased estimate of ensemble performance. To evaluate a
separate labeled holdout during training, also provide
`--validation holdout.csv --validation-message-passing holdout_context.csv`.
This writes `validation_predictions.csv` and `validation_predictions.metrics.json`.
Keep its pairs disjoint from the meta-learner fitting data.

To retrain the whole ensemble, first train [XGBoost](../XGBoost/README.md),
[MLP](../MLP/README.md), and [HLP](../HLP/README.md) with their standalone commands.
Then use a separate calibration split to fit the meta-learner; do not use the base
models' training pairs. This command computes predictions from fixed checkpoints.
It does not retrain the base models or generate/read out-of-fold prediction files.

```bash
python src/ensemble/train.py --train calibration.csv \
  --message-passing calibration_context.csv \
  --xgboost-weights results/XGBoost/XGBoost.json \
  --mlp-weights results/MLP/MLP.pth \
  --hlp-weights results/HLP/HLP.pth \
  --projector-weights results/HLP/HLP_projection_matrices.pth \
  --output-dir results/custom_ensemble
```

## Custom configurations

Use `--protein-emb-dir` and `--genomic-emb-dir` for custom embeddings.
When selecting base checkpoints directly, their `model_config.json` files are read
beside them. Use `--xgboost-config`, `--mlp-config`, or `--hlp-config` when stored
elsewhere.
For raw checkpoints without those files, `--prot-emb-size`, `--gen-emb-size`, and
`--mlp-divisor` specify the dimensions and MLP width. Raw HLP checkpoints use the
selected architecture by default; provide its saved configuration for other
architectures. All three models must use compatible embedding dimensions.

Test/predict automatically load `ensemble_config.json` beside the meta-learner;
`--ensemble-config` selects another file. It records relative base-checkpoint
paths, resolved configuration snapshots, and checkpoint hashes. In this mode the
saved snapshots supply each model's architecture, and changed checkpoint files
are rejected. Explicit base-weight overrides instead use the configuration beside
the replacement weights; explicit `--*-config` flags select another configuration.
Preserve the recorded relative layout when moving the ensemble, or supply the
base-weight overrides above. Keep the meta-learner paired with the same base
models used to fit it.

## Files

- `train.py`, `test.py`, `predict.py`: command entry points.
- `cli.py`: fitting, evaluation, configuration, and output handling.
- `model.py`: frozen base predictors and ordered ensemble features.
