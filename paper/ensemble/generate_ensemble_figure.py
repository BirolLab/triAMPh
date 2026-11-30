#!/usr/bin/env python3
"""Compare base models and ensembles using arrays in triAMPh/data/predictions.

Metrics, bootstrap results and figures are saved beside this script in
intermediates. A cached dataframe for the same split, bootstrap count,
significance threshold and seed goes straight to plotting. Pass --force to
recompute after changing predictions. The original inductive bootstrap CSV
can also be reused, with metrics calculated once from the prediction arrays.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
PRED = HERE.parents[1] / "data" / "predictions"
OUT = HERE / "intermediates"

PREFIX = "inductive"
NUM_BOOTSTRAP = 100_000
THRESHOLD = 0.01
BASE_SEED = 42

DATASETS = {"Test": "test", "Peptaid": "inhouse"}
SET_NAME = {"Test": "Mined Test", "Peptaid": "In-house"}
BASE_MODELS = ("xgboost", "svm", "mlp", "han")
MODELS = ["+".join(group) for size in range(1, len(BASE_MODELS) + 1)
          for group in combinations(BASE_MODELS, size)]
MODEL_NAME = {"han": "HLP", "mlp": "MLP", "svm": "SVM", "xgboost": "XGBoost"}
METRICS = ["Accuracy", "Precision", "Recall", "Micro F1-Score",
           "Macro F1-Score", "MCC", "AUROC", "Average Precision"]
METRIC_FUNCTIONS = {
    "Accuracy": accuracy_score, "Precision": precision_score, "Recall": recall_score,
    "Micro F1-Score": f1_score, "MCC": matthews_corrcoef,
    "AUROC": roc_auc_score, "Average Precision": average_precision_score,
}
KEYS = ["Dataset", "Metric", "Model"]

# Match the competitor figure's typography, categorical colours and significance cue.
INK, INK_SOFT = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FADED = 0.3


def model_name(model):
    return "+".join(MODEL_NAME[part] for part in model.split("+"))


def load_arrays(dataset, models):
    """Load aligned labels, species and scores for one evaluation set."""
    stem = PRED / f"{PREFIX}_{DATASETS[dataset]}"
    labels = np.load(f"{stem}_labels.npy")
    # The repository's trusted pathogen arrays use NumPy object storage.
    pathogens = np.load(f"{stem}_pathogens.npy", allow_pickle=True)
    predictions = {model: np.load(f"{stem}_{model}.npy") for model in models}
    arrays = [labels, pathogens, *predictions.values()]
    if not len(labels) or any(a.ndim != 1 or len(a) != len(labels) for a in arrays):
        raise ValueError(f"{dataset}: arrays must be nonempty, one-dimensional and aligned")
    return labels, pathogens, predictions


def metric_value(labels, scores, pathogens, metric, pool):
    """Keep the original metric definitions, including F1 averaged over species."""
    if metric in ("AUROC", "Average Precision"):
        return METRIC_FUNCTIONS[metric](labels, scores)
    predicted = scores >= 0.5
    if metric == "Macro F1-Score":
        return np.mean([f1_score(labels[mask], predicted[mask], zero_division=0)
                        for pathogen in pool if np.any(mask := pathogens == pathogen)])
    kwargs = {"zero_division": 0} if metric in ("Precision", "Recall", "Micro F1-Score") else {}
    return METRIC_FUNCTIONS[metric](labels, predicted, **kwargs)


def metric_table():
    """One score per dataset, metric and model; no external Excel tables needed."""
    rows = []
    for dataset in DATASETS:
        labels, pathogens, predictions = load_arrays(dataset, MODELS)
        pool = np.unique(pathogens)
        for metric in METRICS:
            for model, scores in predictions.items():
                value = 100 * round(metric_value(labels, scores, pathogens, metric, pool), 4)
                rows.append({"Dataset": dataset, "Metric": metric, "Model": model,
                             "Value": value})
    return pd.DataFrame(rows)


def bootstrap_tasks(metrics):
    """Compare every other model with the best model for each dataset and metric."""
    tasks = []
    for (dataset, metric), group in metrics.groupby(["Dataset", "Metric"], sort=False):
        ranked = group.sort_values("Value", ascending=False, kind="stable")
        best = ranked.iloc[0]["Model"]
        tasks.extend((dataset, metric, best, model, NUM_BOOTSTRAP, BASE_SEED)
                     for model in ranked.iloc[1:]["Model"])
    return tasks


def worker_bootstrap(args):
    """Paired, one-sided bootstrap with bounded memory per worker."""
    dataset, metric, best, second, count, seed = args
    labels, pathogens, predictions = load_arrays(dataset, (best, second))
    pool = np.unique(pathogens)
    best_scores, second_scores = predictions[best], predictions[second]
    observed = (metric_value(labels, best_scores, pathogens, metric, pool)
                - metric_value(labels, second_scores, pathogens, metric, pool))
    failed = 0
    if observed > 0:
        rng = np.random.default_rng(seed)
        # Draw one resample at a time instead of allocating count × len(labels).
        for _ in range(count):
            idx = rng.integers(0, len(labels), len(labels))
            first = metric_value(labels[idx], best_scores[idx], pathogens[idx], metric, pool)
            other = metric_value(labels[idx], second_scores[idx], pathogens[idx], metric, pool)
            failed += first <= other
    else:
        failed = count
    return {"Dataset": dataset, "Metric": metric, "Model": second,
            "p_raw": max(failed / count, 1 / count)}


def saved_bootstrap(tasks):
    """Reuse the original CSV only for its known split/seed and matching comparisons."""
    path = OUT / f"ensemble_bootstrapping_{NUM_BOOTSTRAP}_threshold_{THRESHOLD}_parallel.csv"
    if PREFIX != "inductive" or BASE_SEED != 42 or not path.exists():
        return None
    saved = pd.read_csv(path).rename(columns={"Test Set": "Dataset"})
    saved["Model"] = saved["Model"].str.lower().str.replace("hlp", "han", regex=False)
    expected = {(dataset, metric, second) for dataset, metric, _, second, _, _ in tasks}
    if len(saved) != len(expected) or set(saved[KEYS].itertuples(index=False, name=None)) != expected:
        print(f"Saved comparisons in {path.name} do not match; recomputing")
        return None
    print(f"Reusing bootstrap results from {path}")
    return saved[KEYS + ["p_raw"]]


def cache_path():
    return OUT / (f"ensemble_{PREFIX}_bootstrapping_{NUM_BOOTSTRAP}"
                  f"_threshold_{THRESHOLD}_seed_{BASE_SEED}.csv")


def load_or_compute(force=False):
    """Check the complete cache before loading predictions or starting any workers."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = cache_path()
    if not force and path.exists():
        print(f"Reusing {path} (pass --force to recompute)")
        return pd.read_csv(path)

    metrics = metric_table()
    tasks = bootstrap_tasks(metrics)
    p_values = None if force else saved_bootstrap(tasks)
    if p_values is None:
        print(f"Starting {len(tasks)} parallel bootstrap tasks across CPU cores...", flush=True)
        with ProcessPoolExecutor() as executor:
            p_values = pd.DataFrame(executor.map(worker_bootstrap, tasks))
    p_values["p_raw"] = p_values["p_raw"].replace(0, 1 / NUM_BOOTSTRAP)
    reject, corrected, _, _ = multipletests(p_values["p_raw"], alpha=THRESHOLD, method="holm")
    p_values["p_corrected"] = corrected
    p_values["is_significant"] = reject
    result = metrics.merge(p_values, on=KEYS, how="left", validate="one_to_one")
    # The best model in each comparison has no p-value and is never faded.
    result["is_significant"] = result["is_significant"].eq(True)
    result.to_csv(path, index=False)
    print(f"Wrote metrics and p-values to {path}")
    return result


def plot_performance_presentation_ensemble(data, threshold):
    """Eight metric panels with consistent model colours and faded inferior models."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 14, "axes.edgecolor": AXIS, "text.color": INK})
    models = sorted(data["Model"].unique(), key=lambda m: (m.count("+"), model_name(m)))
    datasets = list(DATASETS)
    # Reserve triAMPh's blue for the ensemble used in the competitor figure.
    colour_order = ["xgboost+mlp+han"] + [m for m in models if m != "xgboost+mlp+han"]
    styles = {model: (PALETTE[i % len(PALETTE)], "//" if i >= len(PALETTE) else "")
              for i, model in enumerate(colour_order)}
    fig, axes = plt.subplots(4, 2, figsize=(14, 13), sharey=True)
    width = 0.86 / len(models)

    for ax, metric in zip(axes.flat, METRICS):
        scored = data[data["Metric"] == metric].set_index(["Model", "Dataset"])
        for i, model in enumerate(models):
            colour, hatch = styles[model]
            values = scored.loc[model].reindex(datasets)
            x = np.arange(len(datasets)) + (i - (len(models) - 1) / 2) * width
            bars = ax.bar(x, values["Value"], width=width, color=colour,
                          hatch=hatch, edgecolor="white", linewidth=0.4, zorder=2)
            for bar, value, significant in zip(bars, values["Value"], values["is_significant"]):
                bar.set_alpha(FADED if significant else 1.0)
                ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", rotation=90, fontsize=10.5, color=INK_SOFT)
        ax.set_title(metric, fontsize=16, fontweight="bold", color=INK, pad=10)
        ax.set_xticks(range(len(datasets)), [SET_NAME[d] for d in datasets])
        ax.tick_params(axis="both", colors=INK_SOFT, labelsize=13, length=0)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(min(0, data["Value"].min() - 10), 114)
        ax.set_yticks(range(0, 101, 25))
    for ax in axes[:, 0]:
        ax.set_ylabel("Score (%)", fontsize=13, color=INK_SOFT)

    handles = [Patch(facecolor=styles[m][0], hatch=styles[m][1], edgecolor="white",
                     label=model_name(m)) for m in models]
    handles.append(Patch(facecolor=INK_SOFT, edgecolor="white", alpha=FADED,
                         label=f"p<{threshold:g} after correction"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025),
               ncol=4, frameon=False, fontsize=13)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.17,
                        hspace=0.40, wspace=0.15)
    return fig


def main():
    data = load_or_compute(force="--force" in sys.argv)
    fig = plot_performance_presentation_ensemble(data, THRESHOLD)
    # Avoid with_suffix(): the significance threshold contains a decimal point.
    for suffix in ("pdf", "png"):
        path = OUT / f"{cache_path().stem}.{suffix}"
        fig.savefig(path, dpi=300)
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()

