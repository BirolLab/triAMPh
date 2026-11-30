# triAMPh

Pathogen-specific antimicrobial activity prediction with biological large language model-based methods.

Train, test, and predict activity for peptide–pathogen pairs with **MLP**, **XGBoost**,
**SVM**, **HLP** (heterogeneous graph link predictor), or the **XGBoost + MLP + HLP
ensemble**. The ensemble combines the three models' probabilities using a saved
logistic-regression meta-learner.

## Architecture

<!-- GitHub theme selectors: https://github.blog/changelog/2021-11-24-specify-theme-context-for-images-in-markdown/ -->
![triAMPh architecture: peptide and genome embeddings feed HLP, MLP, and XGBoost, whose probabilities are combined by logistic regression.](data/images/triAMPh_architecture_light.png#gh-light-mode-only)
![triAMPh architecture: peptide and genome embeddings feed HLP, MLP, and XGBoost, whose probabilities are combined by logistic regression.](data/images/triAMPh_architecture_dark.png#gh-dark-mode-only)

SVM is available as an additional standalone predictor and is not part of the ensemble.

## Installation

The following setup targets **Linux with Python 3.10 and CPU execution**. It installs
the dependencies needed by all five predictors with precomputed embeddings.
Install Conda or Miniconda first, then run:

```bash
git clone https://github.com/bcgsc/triAMPh.git
cd triAMPh

conda create -n triAMPh python=3.10 pip -y
conda activate triAMPh

python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.2.6 pandas==2.2.2 scipy==1.14.0 \
  scikit-learn==1.6.0 xgboost==2.1.4 dgl==1.1.3 packaging==24.2

export DGLBACKEND=pytorch
python -c "import numpy, pandas, scipy, sklearn, torch, xgboost, dgl; print('Predictor dependencies imported successfully')"
```

The PyTorch command uses the [official CPU wheel index](https://pytorch.org/get-started/previous-versions/#v260).
Scikit-learn 1.6.0 matches the supplied SVM and meta-learner pickle files. DGL is
needed for HLP and the ensemble. This setup runs inference and trains the predictors;
install the optional dependencies below to [generate embeddings](#generate-embeddings)
from raw sequences.

The original [research environment export](triAMPh_env.yml) is also retained. It
contains additional embedding-generation tools and platform-specific package builds;
the compact setup above is intended for the scripts under `src/`.

Run all commands below from the repository root. Default data paths resolve from
the repository; explicitly supplied relative paths resolve from your working
directory. Use `--help` on any script to see all options.

## Data and selected weights

The examples expect the dataset, precomputed embeddings, and selected weights in
the following layout. If these assets are absent from your checkout, place them
here before running the examples. Training needs CSVs and embeddings; testing and
prediction also need model weights.

```text
data/
├── csvs/
│   ├── supervision_edges/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   └── test.csv
│   └── message_passing_edges/
│       ├── mp_train.csv
│       ├── mp_validation.csv
│       └── mp_test.csv
├── peptide_embeddings/<ID>.npy
├── genome_embeddings/<Pathogens>.npy
└── weights/
    ├── MLP.pth
    ├── XGBoost.json
    ├── SVM.pkl
    ├── HLP.pth
    ├── HLP_projection_matrices.pth
    └── metalearner.pickle
```

CSV inputs require `ID` (peptide identifier) and `Pathogens` (pathogen name).
Training and testing additionally require `Link` (`Positive`/`Negative`) or
`Label` (`1`/`0`). A prediction file such as `queries.csv` can contain:

```csv
ID,Pathogens
dbAMP_20867,Escherichia coli
dbAMP_15860,Staphylococcus epidermidis
```

Identifiers must match embedding filenames exactly, including spaces in pathogen
names and decimal suffixes such as `3178.0`. The selected weights expect **1280
peptide features** and **512 pathogen features**. Each `.npy` file can contain a
vector or an array ending in that feature dimension; preceding dimensions are
mean-pooled. Raw peptide sequences alone are not sufficient input.

For custom embeddings, add `--protein-emb-dir PATH --genomic-emb-dir PATH` to any
command. For training with different embedding dimensions, also set
`--prot-emb-size N --gen-emb-size N`.

**HLP and the ensemble also require graph context.** Supply a message-passing CSV
with the same identifier columns. Positive pairs become activity edges; negative
pairs contribute nodes. A context file without labels is treated as all positive.
Query pairs must not appear as positive context edges. Use the appropriate context
for each split and keep test labels out of training and validation context. Scores
depend on the full graph and node set, so use the same query set and context when
comparing results.

## Generate embeddings

Embedding scripts live in [`src/embedder`](src/embedder/README.md). They write the
NumPy files used by all five predictors; no machine-specific script paths are needed.

### Peptides: ESM2

Install the optional ESM package in the predictor environment, then generate
embeddings directly from your peptide FASTA:

```bash
python -m pip install fair-esm==2.0.0
python src/embedder/ESM2_embedding_generation.py \
  --input peptide.fasta --output-dir data/peptide_embeddings --device cpu
```

This replaces running ESM's `extract.py` followed by a separate `.pt` conversion.
It uses **esm2_t33_650M_UR50D, layer 33**, and saves per-residue arrays with **1280
features**, excluding BOS, EOS, and padding. The predictors perform mean pooling
when they load these arrays. Each complete FASTA header becomes `<ID>.npy`, so use
headers that exactly match the `ID` column in your pair CSVs.

The first run downloads the pretrained ESM model unless it is already cached.
Defaults match the original extraction: a 4096-token batch budget and truncation
to 1022 residues. Existing outputs require `--overwrite` to replace them.

To convert existing layer-33 `.pt` files without rerunning the model:

```bash
python src/embedder/ESM2_embedding_generation.py \
  --input-dir output --output-dir data/peptide_embeddings
```

### Pathogen genomes: NTv2

Install the optional JAX/NTv2 dependencies, then process a directory of FASTA assemblies:

```bash
python -m pip install -r src/embedder/requirements-ntv2.txt
JAX_PLATFORMS=cpu python src/embedder/NTv2_embedding_generation.py \
  --input-dir genomes --output-dir data/genome_embeddings --batch-size 4
```

The script uses **50M_multi_species_v2, layer 12**, retaining the original
windowing and masked pooling. Outputs have **512 features per genome window**;
the predictors average the window vectors. Each FASTA filename stem must match
the CSV's `Pathogens` value: `Escherichia coli.fasta` produces
`Escherichia coli.npy`. Model files are downloaded on first use if uncached.

See the [embedding guide](src/embedder/README.md) for input examples, caching,
device options, and output details.

## Train

The standalone commands use the optimized hyperparameters by default. MLP and HLP
save the checkpoint with the highest validation MacroF1. XGBoost and SVM fit one
configured model and report its validation metrics.

```bash
python src/MLP/train.py \
  --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --output-dir results/MLP --device cpu

python src/XGBoost/train.py \
  --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --output-dir results/XGBoost

python src/SVM/train.py \
  --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --output-dir results/SVM

python src/HLP/train.py \
  --train data/csvs/supervision_edges/train.csv \
  --validation data/csvs/supervision_edges/validation.csv \
  --message-passing data/csvs/message_passing_edges/mp_train.csv \
  --validation-message-passing data/csvs/message_passing_edges/mp_validation.csv \
  --output-dir results/HLP --device cpu
```

HLP training defaults to inductive splits: training and validation peptide IDs,
including context nodes, must be disjoint. See the [HLP guide](src/HLP/README.md)
for custom splits and architecture settings.

**Ensemble training fits only the meta-learner**, using frozen base-model weights.
This command uses the selected weights in `data/weights/` and the supplied validation
pairs, following the original ensemble procedure:

```bash
python src/ensemble/train.py \
  --train data/csvs/supervision_edges/validation.csv \
  --message-passing data/csvs/message_passing_edges/mp_validation.csv \
  --output-dir results/ensemble --device cpu
```

Those validation pairs were held out from base-model fitting but also used to
select the base variants. For a new dataset, reserve calibration pairs outside the
base models' training data. To fit the meta-learner with your newly trained bases:

```bash
python src/ensemble/train.py --train calibration.csv \
  --message-passing calibration_context.csv \
  --xgboost-weights results/XGBoost/XGBoost.json \
  --mlp-weights results/MLP/MLP.pth \
  --hlp-weights results/HLP/HLP.pth \
  --projector-weights results/HLP/HLP_projection_matrices.pth \
  --output-dir results/custom_ensemble --device cpu
```

Create `calibration.csv` and its graph context for your own split. Meta-training
metrics are in-sample; use a separate test set to assess performance. Ensemble
training writes `metalearner.pickle` and `ensemble_config.json`, which records the
base-model paths, configurations, and hashes.

## Test the selected models

These commands evaluate the supplied labeled test split using the selected weights
in `data/weights/`. They do not automatically use checkpoints from the training
commands above. Test CSVs must contain labels.

```bash
python src/MLP/test.py --input data/csvs/supervision_edges/test.csv \
  --output results/MLP/test_predictions.csv --device cpu

python src/XGBoost/test.py --input data/csvs/supervision_edges/test.csv \
  --output results/XGBoost/test_predictions.csv

python src/SVM/test.py --input data/csvs/supervision_edges/test.csv \
  --output results/SVM/test_predictions.csv

python src/HLP/test.py --input data/csvs/supervision_edges/test.csv \
  --message-passing data/csvs/message_passing_edges/mp_test.csv \
  --output results/HLP/test_predictions.csv --device cpu

python src/ensemble/test.py --input data/csvs/supervision_edges/test.csv \
  --message-passing data/csvs/message_passing_edges/mp_test.csv \
  --metalearner data/weights/metalearner.pickle \
  --output results/ensemble/test_predictions.csv --device cpu
```

Testing writes predictions and a sibling `.metrics.json` file. Metrics use the 0–1
scale; **MacroF1 is the unweighted mean of positive-class F1 across pathogens**.
The selected ensemble was verified on 6,171 test pairs across 18 pathogens with
MacroF1 **0.7597624 (75.97624%)**.

## Predict peptide–pathogen pairs

Prepare `queries.csv` with `ID` and `Pathogens`, plus the matching embeddings.
For HLP and the ensemble, prepare `context.csv` with known graph context as described
above. The commands below use the selected weights:

```bash
python src/MLP/predict.py --input queries.csv \
  --output results/MLP/predictions.csv --device cpu

python src/XGBoost/predict.py --input queries.csv \
  --output results/XGBoost/predictions.csv

python src/SVM/predict.py --input queries.csv \
  --output results/SVM/predictions.csv

python src/HLP/predict.py --input queries.csv --message-passing context.csv \
  --output results/HLP/predictions.csv --device cpu

python src/ensemble/predict.py --input queries.csv --message-passing context.csv \
  --metalearner data/weights/metalearner.pickle \
  --output results/ensemble/predictions.csv --device cpu
```

Outputs preserve input order, duplicate pairs, and metadata, adding `Prediction Score`
(probability of activity) and `Prediction` (0 or 1). The classification threshold is
0.5; change it with `--threshold`. Ensemble output also includes `XGBoost Score`,
`MLP Score`, and `HLP Score`; these probabilities enter the meta-learner in that order.

### Use newly trained weights

Add the following options to the corresponding **test or predict** command:

| Predictor | Options for the training outputs above |
|---|---|
| MLP | `--weights results/MLP/MLP.pth` |
| XGBoost | `--weights results/XGBoost/XGBoost.json` |
| SVM | `--weights results/SVM/SVM.pkl` |
| HLP | `--weights results/HLP/HLP.pth --projector-weights results/HLP/HLP_projection_matrices.pth` |
| Ensemble with selected bases | `--metalearner results/ensemble/metalearner.pickle` |
| Ensemble with your trained bases | `--metalearner results/custom_ensemble/metalearner.pickle` |

Standalone inference automatically reads `model_config.json` beside the weights;
ensemble inference reads `ensemble_config.json` beside the meta-learner. Keep these
configuration files with their checkpoints. Preserve the ensemble's recorded
relative base-model layout when moving it, and use the same base weights that were
used to fit its meta-learner.

## Model guides and checks

Detailed hyperparameters and additional options are documented in the model guides:

| Predictor | Guide |
|---|---|
| MLP | [MLP README](src/MLP/README.md) |
| XGBoost | [XGBoost README](src/XGBoost/README.md) |
| SVM | [SVM README](src/SVM/README.md) |
| HLP | [HLP README](src/HLP/README.md) |
| XGBoost + MLP + HLP ensemble | [Ensemble README](src/ensemble/README.md) |

Run the small training, inference, and input-validation checks with:

```bash
python -m unittest discover -s tests -v
```

Model-specific checks require their corresponding dependencies; unavailable
dependencies are reported as skipped.

## Contact

For queries about triAMPh, please contact the corresponding author at
[bucar@bccrc.ca](mailto:bucar@bccrc.ca).
