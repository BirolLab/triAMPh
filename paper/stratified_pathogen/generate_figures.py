#!/usr/bin/env python3
"""Generate the two paper figures directly from xgboost+mlp+han predictions.

Standalone: requires numpy, pandas, scipy, matplotlib and scikit-learn,
with no project imports.
Figures/captions go to --output-dir; all supporting tables and the run manifest
are written to its intermediates/ subdirectory. See README.txt for methods.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

# Small bootstrap matrix products are faster without many BLAS worker threads.
# Respect an explicit setting supplied by the caller.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata
from sklearn import metrics as sk_metrics

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
PRIMARY = DATASETS = ("Test", "In-house")
PREDICTORS = ("Ensemble", "Training frequency", "Validation frequency")
METRICS = ("auroc", "observed_positive_rate", "predicted_positive_rate")
HEATMAP_METRICS = ("accuracy", "precision", "recall", "f1", "mcc", "auroc", "average_precision")
HEATMAP_LABELS = ("Acc.", "Prec.", "Recall", "F1", "MCC", "AUROC", "AP")
DISPLAY = {"Test": "Mined test", "In-house": "In-house"}
# Match ../competitor/generate_competitor_figure.py without a project import.
COLORS = {"Test": "#257de0", "In-house": "#f47230"}
MARKERS = {"Test": "o", "In-house": "D"}
INK, MUTED = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
RATE_COLORS = {"observed_positive_rate": "#00b894", "predicted_positive_rate": "#6a4ce2"}



def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_edges(path):
    d = pd.read_csv(path, dtype={"ID": str})
    require({"ID", "Pathogens", "Link"}.issubset(d.columns), f"Missing columns: {path}")
    require(not d[["ID", "Pathogens", "Link"]].isna().any().any(), f"Missing keys: {path}")
    require(d.Link.isin(["Positive", "Negative"]).all(), f"Invalid labels: {path}")
    require(not d.duplicated(["ID", "Pathogens"]).any(), f"Duplicate pairs: {path}")
    return d.rename(columns={"Pathogens": "species"}).assign(y=d.Link.eq("Positive").astype(int))


def load_inputs(data_dir):
    """Restore peptide IDs from the audited prediction producer's row order."""
    paths = []
    supervised = {}
    for stage in ("train", "validation", "test"):
        path = data_dir / "csvs" / "supervision_edges" / f"{stage}.csv"
        paths.append(path)
        supervised[stage] = read_edges(path)
    for a, b in itertools.combinations(supervised, 2):
        require(not set(supervised[a].ID) & set(supervised[b].ID), f"Supervised ID overlap: {a}, {b}")
    raw = []
    for name, label in (("positive_inhouse", 1), ("negative_inhouse", 0)):
        path = data_dir / "csvs" / f"{name}.csv"
        paths.append(path)
        raw.append(pd.read_csv(path, dtype={"ID": str}).rename(columns={"Pathogens": "species"}).assign(y=label))
    inhouse = pd.concat(raw, ignore_index=True)
    # The supervision files contain IDs only; validate the sequence-to-ID
    # mapping used for cluster resampling against the two mined source files.
    sequence_sources = [inhouse[["ID", "Sequence"]]]
    for name in ("positive", "negative"):
        path = data_dir / "csvs" / f"{name}.csv"
        paths.append(path)
        sequence_sources.append(pd.read_csv(path, usecols=["ID", "Sequence"], dtype={"ID": str}))
    sequences = pd.concat(sequence_sources, ignore_index=True)
    require(not sequences.isna().any().any(), "Missing peptide IDs or sequences")
    require(sequences.groupby("ID").Sequence.nunique().eq(1).all(), "One ID maps to multiple sequences")
    require(sequences.groupby("Sequence").ID.nunique().eq(1).all(), "Sequence has multiple IDs; revise clustering")
    require(set(supervised["test"].ID) <= set(sequences.ID), "Test peptide ID missing from sequence sources")
    evaluations = {}
    for dataset, stem, source in (("Test", "test", supervised["test"]), ("In-house", "inhouse", inhouse)):
        arrays = {}
        for kind in ("labels", "pathogens", "xgboost+mlp+han"):
            path = data_dir / "predictions" / f"inductive_{stem}_{kind}.npy"
            paths.append(path)
            arrays[kind] = np.load(path, allow_pickle=kind == "pathogens")
        require(all(a.ndim == 1 and len(a) == len(source) for a in arrays.values()), f"Array lengths: {dataset}")
        require(np.array_equal(arrays["labels"], source.y), f"Label ordering mismatch: {dataset}")
        require(np.array_equal(arrays["pathogens"], source.species), f"Species ordering mismatch: {dataset}")
        scores = arrays["xgboost+mlp+han"]
        require(np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), f"Invalid scores: {dataset}")
        require(not source[["ID", "species"]].isna().any().any(), f"Missing evaluation keys: {dataset}")
        require(not source.duplicated(["ID", "species"]).any(), f"Duplicate evaluation pairs: {dataset}")
        evaluations[dataset] = source[["ID", "species", "y"]].assign(score=scores).reset_index(drop=True)
    learning = pd.concat([
        supervised[stage].groupby("species").y.agg(n="size", positive_rate="mean").reset_index().assign(stage=stage)
        for stage in ("train", "validation")], ignore_index=True)
    for dataset, frame in evaluations.items():
        for stage in ("train", "validation"):
            require(set(frame.species) <= set(learning.loc[learning.stage.eq(stage), "species"]),
                    f"Missing {stage} species frequencies: {dataset}")
    return evaluations, learning, paths


def weighted_metrics(y, score, weights, threshold):
    """Only the species metrics used by the plots; tied-score AUROC is exact."""
    y, score, w = np.asarray(y, dtype=float), np.asarray(score, dtype=float), np.atleast_2d(weights)
    n = w.sum(axis=1)
    positive = w @ y
    negative = n - positive
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    pw = np.add.reduceat(w[:, order] * y[order], starts, axis=1)
    nw = np.add.reduceat(w[:, order] * (1 - y[order]), starts, axis=1)
    wins = (pw * (np.cumsum(nw, axis=1) - 0.5 * nw)).sum(axis=1)
    return {"auroc": divide(wins, positive * negative),
            "observed_positive_rate": divide(positive, n),
            "predicted_positive_rate": divide(w @ (score > threshold), n)}


def heatmap_metric_table(evaluations, threshold):
    """Point estimates only: one positive-class F1 for each species/dataset."""
    names = sorted({name for frame in evaluations.values() for name in frame.species})
    numbers = {name: index + 1 for index, name in enumerate(names)}
    rows = []
    for dataset, frame in evaluations.items():
        for species, sub in frame.groupby("species", sort=True):
            y, score = sub.y.to_numpy(), sub.score.to_numpy()
            predicted = score > threshold
            rows.append({
                "dataset": dataset, "species": species, "species_number": numbers[species],
                "accuracy": sk_metrics.accuracy_score(y, predicted),
                "precision": sk_metrics.precision_score(y, predicted, zero_division=0),
                "recall": sk_metrics.recall_score(y, predicted, zero_division=0),
                "f1": sk_metrics.f1_score(y, predicted, zero_division=0),
                "mcc": sk_metrics.matthews_corrcoef(y, predicted),
                "auroc": sk_metrics.roc_auc_score(y, score) if np.unique(y).size == 2 else np.nan,
                "average_precision": sk_metrics.average_precision_score(y, score),
            })
    return pd.DataFrame(rows)



def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b != 0)


def loss_metrics(y, score, w):
    p = np.clip(score, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return {"brier": divide(w @ ((score - y) ** 2), w.sum(axis=1)),
            "log_loss": divide(w @ (-(y * np.log(p) + (1 - y) * np.log1p(-p))), w.sum(axis=1))}


def cluster_structure(evaluations):
    sets = [set(evaluations[d].ID) for d in PRIMARY]
    ids = sorted(sets[0] | sets[1])
    index = {v: i for i, v in enumerate(ids)}
    strata = []
    for membership in ((True, False), (False, True), (True, True)):
        strata.append(np.array([i for i, v in enumerate(ids) if tuple(v in s for s in sets) == membership], dtype=int))
    codes = {d: f.ID.map(index).to_numpy(dtype=int) for d, f in evaluations.items()}
    return ids, [s for s in strata if len(s)], codes


def draw_cluster_weights(rng, n_draws, n_clusters, strata):
    w = np.zeros((n_draws, n_clusters), dtype=np.int32)
    for indices in strata:
        w[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=n_draws)
    return w


def calculate_bootstraps(evaluations, learning, n_bootstrap, seed, threshold, batch_size=200):
    """Joint peptide resampling for species metrics and six pooled loss estimates."""
    ids, strata, codes = cluster_structure(evaluations)
    priors = {s: learning[learning.stage.eq(s)].set_index("species").positive_rate for s in ("train", "validation")}
    groups, pools, points, draws, loss_points, loss_draws = {}, {}, {}, {}, {}, {}
    for dataset, frame in evaluations.items():
        for species in sorted(frame.species.unique()):
            idx = np.flatnonzero(frame.species.eq(species))
            sub = frame.iloc[idx]
            key = (dataset, species)
            y, score = sub.y.to_numpy(), sub.score.to_numpy()
            groups[key] = (idx, y, score)
            points[key] = {m: float(v[0]) for m, v in weighted_metrics(y, score, np.ones((1, len(idx))), threshold).items()}
            draws[key] = {m: np.full(n_bootstrap, np.nan) for m in METRICS}
        y = frame.y.to_numpy()
        for model, stage in zip(PREDICTORS, (None, "train", "validation")):
            score = frame.score.to_numpy() if stage is None else frame.species.map(priors[stage]).to_numpy()
            key = (dataset, model)
            pools[key] = (y, score)
            loss_points[key] = {m: float(v[0]) for m, v in loss_metrics(y, score, np.ones((1, len(y)))).items()}
            loss_draws[key] = {m: np.full(n_bootstrap, np.nan) for m in ("brier", "log_loss")}
    rng = np.random.default_rng(seed)
    for start in range(0, n_bootstrap, batch_size):
        stop = min(start + batch_size, n_bootstrap)
        weights = draw_cluster_weights(rng, stop - start, len(ids), strata)
        row_weights = {dataset: weights[:, code] for dataset, code in codes.items()}
        for key, (idx, y, score) in groups.items():
            for metric, values in weighted_metrics(y, score, row_weights[key[0]][:, idx], threshold).items():
                draws[key][metric][start:stop] = values
        for key, (y, score) in pools.items():
            for metric, values in loss_metrics(y, score, row_weights[key[0]]).items():
                loss_draws[key][metric][start:stop] = values
    for collection in (draws, loss_draws):
        for key, metrics in collection.items():
            for metric, values in metrics.items():
                require(np.isfinite(values).mean() >= 0.99, f"Unstable bootstrap: {key}, {metric}")
    info = {"union_peptides": len(ids), "membership_strata": [
        {"n_peptides": len(s), "membership": [d for d in PRIMARY if ids[s[0]] in set(evaluations[d].ID)]}
        for s in strata]}
    return points, draws, loss_points, loss_draws, info


def result_tables(learning, points, draws, loss_points, loss_draws):
    species = pd.DataFrame([{"dataset": d, "species": sp, **metrics} for (d, sp), metrics in points.items()])
    # One AUROC family, reused in both representation panels.
    keys = list(zip(species.dataset, species.species))
    reps = np.stack([draws[key]["auroc"] for key in keys], axis=1)
    low, high, auroc_critical = simultaneous_intervals(species.auroc, reps)
    species["auroc_simultaneous_low"], species["auroc_simultaneous_high"] = np.maximum(0, low), np.minimum(1, high)
    wide = learning.pivot(index="species", columns="stage", values=["n", "positive_rate"])
    wide.columns = [f"{stage}_{metric}" for metric, stage in wide.columns]
    species = species.merge(wide, left_on="species", right_index=True, validate="many_to_one")
    losses = []
    for key, metrics in loss_points.items():
        row = {"dataset": key[0], "predictor": key[1], **metrics}
        for metric in ("brier", "log_loss"):
            row[f"{metric}_low"], row[f"{metric}_high"] = interval(loss_draws[key][metric])
        losses.append(row)
    shifts, shift_replicates = [], []
    shared = sorted(set(species.loc[species.dataset.eq("Test"), "species"]) &
                    set(species.loc[species.dataset.eq("In-house"), "species"]))
    for sp in shared:
        tk, ik = ("Test", sp), ("In-house", sp)
        for rate in ("observed_positive_rate", "predicted_positive_rate"):
            shifts.append({"species": sp, "rate": rate, "difference": points[ik][rate] - points[tk][rate]})
            shift_replicates.append(draws[ik][rate] - draws[tk][rate])
    require(bool(shifts), "No shared species for the rate-shift panel")
    shifts = pd.DataFrame(shifts)
    low, high, shift_critical = simultaneous_intervals(shifts.difference, np.stack(shift_replicates, axis=1))
    shifts["simultaneous_low"], shifts["simultaneous_high"] = np.maximum(-1, low), np.minimum(1, high)
    families = {"species_auroc": {"size": len(species), "critical_value": auroc_critical},
                "observed_and_predicted_rate_shifts": {"size": len(shifts), "critical_value": shift_critical}}
    return {"species_metrics": species, "baseline_metrics": pd.DataFrame(losses), "rate_shifts": shifts}, families



def interval(values, level=0.95):
    finite = np.asarray(values)[np.isfinite(values)]
    # Conditioning on the few draws that contain both classes can be misleading.
    # Sparse sensitivity cohorts retain the point estimate but no unstable CI.
    if not len(finite) or len(finite) < 0.99 * np.size(values):
        return np.nan, np.nan
    return tuple(np.quantile(finite, [(1 - level) / 2, (1 + level) / 2]))


def simultaneous_intervals(estimates, replicates):
    """Approximate 95% simultaneous max-standardized-deviation bootstrap band."""
    estimates = np.asarray(estimates)
    reps = np.asarray(replicates)
    require(reps.ndim == 2 and reps.shape[1] == len(estimates), "Simultaneous CI dimensions")
    se = np.nanstd(reps, axis=0, ddof=1)
    require(np.all(se > 0), "Degenerate simultaneous CI standard error")
    valid = np.isfinite(reps).all(axis=1)
    require(valid.sum() >= 0.99 * len(reps), "Too many invalid joint bootstrap draws")
    maxima = np.max(np.abs((reps[valid] - estimates) / se), axis=1)
    critical = float(np.quantile(maxima, 0.95))
    return estimates - critical * se, estimates + critical * se, critical


def spearman_permutation(x, y, n_permutations=199999, seed=0):
    """Two-sided absolute-rho test under exchangeable species pairings."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 3 or not np.isfinite([x, y]).all():
        raise ValueError("Permutation test needs at least three aligned finite species")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    xr, yr = rankdata(x), rankdata(y)
    xr -= xr.mean()
    yr -= yr.mean()
    scale = np.sqrt(np.sum(xr ** 2) * np.sum(yr ** 2))
    if scale == 0:
        raise ValueError("Correlation is undefined for a constant variable")
    observed = float(np.dot(xr, yr) / scale)
    exact = len(x) <= 8
    extreme = 0
    tolerance = 100 * np.finfo(float).eps
    if exact:
        permutations = np.asarray(list(itertools.permutations(range(len(x)))), dtype=int)
        values = yr[permutations] @ xr / scale
        extreme = int(np.count_nonzero(np.abs(values) >= abs(observed) - tolerance))
        count = math.factorial(len(x))
        p = extreme / count
    else:
        count = n_permutations
        rng = np.random.default_rng(seed)
        for start in range(0, count, 10000):
            size = min(10000, count - start)
            permutations = rng.permuted(np.broadcast_to(np.arange(len(x)), (size, len(x))), axis=1)
            values = yr[permutations] @ xr / scale
            extreme += int(np.count_nonzero(np.abs(values) >= abs(observed) - tolerance))
        p = (extreme + 1) / (count + 1)
    return {"spearman_rho": observed, "p_permutation": float(p),
            "permutation_method": "exact" if exact else "Monte Carlo",
            "n_permutations": count, "extreme_permutations": extreme,
            "p_resolution": 1 / count if exact else 1 / (count + 1),
            "monte_carlo_standard_error": np.nan if exact else float(np.sqrt(p * (1 - p) / (count + 1)))}


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Holm adjustment requires a vector of probabilities")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adjusted


def regression_band(x, y, samples, log_x=False, grid_size=100):
    """OLS mean-fit band from paired species bootstrap, on the original y scale."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 3 or not np.isfinite([x, y]).all():
        raise ValueError("Regression needs at least three aligned finite species")
    if log_x and np.any(x <= 0):
        raise ValueError("Log-count regression requires positive counts")
    z = np.log2(x) if log_x else x
    if np.ptp(z) == 0:
        raise ValueError("Regression predictor must vary")
    xc, yc = z - z.mean(), y - y.mean()
    slope = np.dot(xc, yc) / np.dot(xc, xc)
    intercept = y.mean() - slope * z.mean()
    bx, by = z[samples], y[samples]
    bxc, byc = bx - bx.mean(axis=1, keepdims=True), by - by.mean(axis=1, keepdims=True)
    denominator = np.sum(bxc ** 2, axis=1)
    valid = (np.ptp(bx, axis=1) > 0) & (denominator > 0)
    if valid.mean() < 0.99:
        raise ValueError("Too many degenerate species resamples for a regression band")
    slopes = np.sum(bxc[valid] * byc[valid], axis=1) / denominator[valid]
    intercepts = by[valid].mean(axis=1) - slopes * bx[valid].mean(axis=1)
    grid_z = np.linspace(z.min(), z.max(), grid_size)
    predicted = intercepts[:, None] + slopes[:, None] * grid_z
    low, high = np.quantile(predicted, [0.025, 0.975], axis=0)
    return pd.DataFrame({"x": np.exp2(grid_z) if log_x else grid_z,
                         "fitted": intercept + slope * grid_z, "ci_low": low, "ci_high": high,
                         "intercept": intercept, "slope": slope,
                         "x_transform": "log2" if log_x else "identity",
                         "n_bootstrap": len(samples), "valid_bootstrap_draws": int(valid.sum()),
                         "interval_method": "pointwise species-pairs bootstrap mean-fit"})


def figure_statistics(species, n_bootstrap=5000, seed=20261131, n_permutations=199999):
    tests, bands = [], []
    for dataset_index, dataset in enumerate(PRIMARY):
        frame = species.loc[species.dataset.eq(dataset)].sort_values("species")
        rng = np.random.default_rng(seed + dataset_index)
        samples = rng.integers(0, len(frame), size=(n_bootstrap, len(frame)))
        for stage_index, stage in enumerate(("train", "validation")):
            for predictor_index, (predictor, column, outcome) in enumerate((
                ("supervised_count", f"{stage}_n", "auroc"),
                ("positive_rate", f"{stage}_positive_rate", "predicted_positive_rate"),
            )):
                x, y = frame[column].to_numpy(), frame[outcome].to_numpy()
                identifiers = {"dataset": dataset, "stage": stage, "predictor": predictor, "outcome": outcome}
                result = spearman_permutation(x, y, n_permutations=n_permutations,
                                              seed=seed + 100 + 4 * dataset_index + 2 * stage_index + predictor_index)
                tests.append({**identifiers, "n_species": len(frame), **result})
                band = regression_band(x, y, samples, log_x=predictor == "supervised_count")
                bands.append(band.assign(**identifiers))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm_adjust(tests.p_permutation)
    tests["family"] = "eight_correlations_main_and_supplementary"
    tests["family_size"] = len(tests)
    tests["interpretation"] = "Exploratory; assumes exchangeable species; estimated outcomes held fixed"
    return {"correlation_tests": tests, "regression_bands": pd.concat(bands, ignore_index=True)}


def _theme():
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 22,
        "axes.titlesize": 29,
        "axes.titleweight": "semibold",
        "axes.labelsize": 25,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }


def _style(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=12)
    ax.tick_params(length=4, width=0.8, labelsize=22)
    ax.grid(axis="y", color=GRID, linewidth=0.7)


def _finite_errors(values, low, high):
    """Matplotlib error magnitudes; a percentile interval may miss its estimate."""
    values, low, high = map(lambda v: np.asarray(v, dtype=float), (values, low, high))
    return np.vstack((np.maximum(0, values - low), np.maximum(0, high - values)))


def _correlation_rows(tables, stage, predictor, outcome):
    tests = tables["correlation_tests"]
    return tests[tests.stage.eq(stage) & tests.predictor.eq(predictor) & tests.outcome.eq(outcome)]


def _p_label(p):
    if p < 0.001:
        return r"$p < 0.001$"
    return r"$p = " + f"{p:.3f}" + "$"


def _annotate_correlations(ax, rows):
    for i, dataset in enumerate(DATASETS):
        selected = rows.loc[rows.dataset.eq(dataset)]
        if len(selected) != 1:
            raise ValueError(f"Expected one correlation test for {dataset}")
        row = selected.iloc[0]
        label = f"{DISPLAY[dataset]}: ρ = {row.spearman_rho:.2f}, " + _p_label(row.p_holm)
        ax.text(0.98, 0.13 - i * 0.078, label, transform=ax.transAxes,
                ha="right", va="bottom", color=COLORS[dataset], fontsize=20,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 2})


def _regression_lines(ax, tables, stage, predictor, outcome):
    bands = tables["regression_bands"]
    selected = bands[bands.stage.eq(stage) & bands.predictor.eq(predictor) & bands.outcome.eq(outcome)]
    x_scale = 100 if predictor == "positive_rate" else 1
    for dataset in DATASETS:
        line = selected.loc[selected.dataset.eq(dataset)].sort_values("x")
        if line.empty:
            raise ValueError(f"Missing regression band: {dataset}, {stage}, {predictor}")
        ax.fill_between(x_scale * line.x, 100 * line.ci_low, 100 * line.ci_high,
                        color=COLORS[dataset], alpha=0.15, linewidth=0, zorder=1)
        ax.plot(x_scale * line.x, 100 * line.fitted, color=COLORS[dataset],
                linewidth=2.4, zorder=2)


def _dataset_legend(ax, **kwargs):
    handles = [Line2D([], [], marker=MARKERS[d], color=COLORS[d],
                      markersize=10, linestyle="none", label=DISPLAY[d]) for d in DATASETS]
    return ax.legend(handles=handles, frameon=False, fontsize=21,
                     handletextpad=0.5, columnspacing=1.2, **kwargs)


def _count_panel(ax, species, stage, letter, tables, label_specs):
    stage_name = "Training" if stage == "train" else "Validation"
    _style(ax, letter, f"{stage_name} representation")
    x_column = f"{stage}_n"
    _regression_lines(ax, tables, stage, "supervised_count", "auroc")
    for dataset in DATASETS:
        group = species.loc[species.dataset.eq(dataset)].sort_values("species")
        x, y = group[x_column].to_numpy(), 100 * group.auroc.to_numpy()
        ax.errorbar(x, y,
                    yerr=100 * _finite_errors(group.auroc, group.auroc_simultaneous_low, group.auroc_simultaneous_high),
                    fmt=MARKERS[dataset], ms=10.0 if dataset == "Test" else 9.2,
                    color=COLORS[dataset], ecolor=COLORS[dataset], elinewidth=1.1,
                    capsize=2.5, alpha=1.0, markeredgecolor="white", markeredgewidth=0.6,
                    zorder=3, label=DISPLAY[dataset])
        for (_, row), px, py in zip(group.iterrows(), x, y):
            label_specs.append((ax, px, py, str(int(row.species_number)), COLORS[dataset], dataset))
    ax.set_xscale("log")
    lo = species[x_column].min()
    hi = species[x_column].max()
    ax.set_xlim(lo / 1.5, hi * 1.6)
    # These datasets span fewer than three decades: label actual readable counts.
    candidates = np.asarray([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    ticks = candidates[(candidates >= lo / 1.5) & (candidates <= hi * 1.6)]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    bands = tables["regression_bands"]
    count_bands = bands[bands.predictor.eq("supervised_count") & bands.dataset.isin(DATASETS)]
    lower = max(0, np.floor(100 * min(0.5, species.auroc_simultaneous_low.min(), count_bands.ci_low.min()) / 5) * 5 - 2)
    upper = max(97, np.ceil(100 * max(species.auroc_simultaneous_high.max(), count_bands.ci_high.max()) / 5) * 5 + 1)
    ax.set_ylim(lower, upper)
    ax.axhline(50, color=MUTED, linestyle=":", linewidth=1.1, zorder=1)
    ax.set_xlabel(f"{stage_name} pairs (log scale)")
    ax.set_ylabel("AUROC (%)")
    _annotate_correlations(ax, _correlation_rows(tables, stage, "supervised_count", "auroc"))


def _rate_panel(ax, species, stage, letter, tables, label_specs):
    stage_name = "Training" if stage == "train" else "Validation"
    _style(ax, letter, f"{stage_name} label frequencies")
    # Shared limits across the main/supplementary rate panels include all bands.
    # The interval can extend beyond the observed point/learning-rate range.
    bands = tables["regression_bands"]
    rate_bands = bands[bands.predictor.eq("positive_rate") & bands.dataset.isin(DATASETS)]
    limit_values = np.r_[species.train_positive_rate, species.validation_positive_rate,
                         species.predicted_positive_rate, rate_bands.ci_low, rate_bands.ci_high]
    lo = np.floor(100 * limit_values.min() / 5) * 5
    hi = np.ceil(100 * limit_values.max() / 5) * 5
    ax.plot([lo, hi], [lo, hi], color=AXIS, ls=(0, (4, 3)), linewidth=1.3, zorder=0)
    _regression_lines(ax, tables, stage, "positive_rate", "predicted_positive_rate")
    for dataset in DATASETS:
        group = species.loc[species.dataset.eq(dataset)].sort_values("species")
        x, y = 100 * group[f"{stage}_positive_rate"], 100 * group.predicted_positive_rate
        ax.scatter(x, y, s=120, marker=MARKERS[dataset], color=COLORS[dataset],
                   edgecolors="white", linewidths=0.7, zorder=3)
        for (_, row), px, py in zip(group.iterrows(), x, y):
            label_specs.append((ax, px, py, str(int(row.species_number)), COLORS[dataset], dataset))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"{stage_name} positive labels (%)")
    ax.set_ylabel("Predicted positive pairs (%)")
    _annotate_correlations(ax, _correlation_rows(tables, stage, "positive_rate", "predicted_positive_rate"))


def _loss_panel(axes, baseline):
    """Adjacent metric axes share predictor rows and retain their own scales."""
    selected = baseline.loc[baseline.dataset.isin(DATASETS)]
    predictor_labels = ["triAMPh", "Training frequency", "Validation frequency"]
    for ax, metric, label in zip(axes, ("brier", "log_loss"), ("Brier score", "Log loss (natural log)")):
        ax.set_title(label, loc="left", pad=10, fontsize=25)
        ax.tick_params(length=4, width=0.8, labelsize=22)
        for dataset, offset in (("Test", -0.19), ("In-house", 0.19)):
            group = selected.loc[selected.dataset.eq(dataset)].copy()
            y = group.predictor.map({name: i for i, name in enumerate(PREDICTORS)}).to_numpy() + offset
            ax.errorbar(group[metric], y,
                        xerr=_finite_errors(group[metric], group[f"{metric}_low"], group[f"{metric}_high"]),
                        fmt=MARKERS[dataset], color=COLORS[dataset], ms=10, capsize=3,
                        elinewidth=1.6, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            for (_, row), py in zip(group.iterrows(), y):
                ax.annotate(f"{row[metric]:.3f}", (row[f"{metric}_high"], py),
                            xytext=(8, 0), textcoords="offset points", va="center",
                            color=COLORS[dataset], fontsize=20)
        ax.set_yticks([0, 1, 2], predictor_labels, fontsize=22)
        ax.set_ylim(2.55, -0.55)
        low, high = selected[f"{metric}_low"].min(), selected[f"{metric}_high"].max()
        span = high - low
        ax.set_xlim(max(0, low - 0.12 * span), high + 0.30 * span)
        ax.set_xlabel("Loss (lower is better)", fontsize=24)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="both", color=GRID, linewidth=0.7)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", labelleft=False)


def _species_label(name, number=None):
    """Italicize the scientific name while keeping its numeric identifier upright."""
    label = r"$\mathit{" + name.replace(" ", r"\ ") + "}$"
    return f"{number:02d}  {label}" if number is not None else label


def _shift_panel(ax, shifts, letter="C"):
    names = sorted(shifts.species.unique())
    _style(ax, letter, "Changes in positive proportions")
    ymap = {name: i for i, name in enumerate(names)}
    rate_labels = {"observed_positive_rate": "Observed labels", "predicted_positive_rate": "Predictions"}
    for rate, offset in (("observed_positive_rate", -0.16), ("predicted_positive_rate", 0.16)):
        group = shifts.loc[shifts.rate.eq(rate)].copy()
        y = group.species.map(ymap).to_numpy() + offset
        ax.errorbar(100 * group.difference, y,
                    xerr=100 * _finite_errors(group.difference, group.simultaneous_low, group.simultaneous_high),
                    fmt="o" if rate == "observed_positive_rate" else "s", ms=10,
                    color=RATE_COLORS[rate], elinewidth=1.5, capsize=3,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3, label=rate_labels[rate])
    ax.axvline(0, color=MUTED, ls=(0, (4, 3)), linewidth=1)
    ax.set_yticks(np.arange(len(names)), [_species_label(name) for name in names], fontsize=21)
    ax.set_ylim(len(names) - 0.25, -1.05)
    ax.set_xlabel("In-house − Mined test (percentage points)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.04), borderaxespad=0,
              ncol=2, frameon=False,
              fontsize=21, handletextpad=0.5, columnspacing=1.5)


def _place_numbers(fig, specifications):
    """Place compact species numbers with a deterministic collision-aware layout.

    Labels are placed in display coordinates after the panel layout is final.
    Candidate positions avoid existing text and nearby points. Leader lines are
    used when the number needs to move farther than the first few positions.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    offsets = [(7, 8), (7, -16), (-20, 8), (-20, -16), (13, 0), (-27, 0),
               (4, 19), (4, -26), (-16, 20), (-16, -26), (23, 11), (23, -14),
               (-35, 11), (-35, -14), (6, 30), (6, -38), (36, 0), (-47, 0)]
    # Larger numbers need more room around densely clustered species. Prefer
    # nearby positions, then allow farther labels connected by leader lines.
    extra_offsets = [(dx, dy) for dx in range(-60, 61, 15) for dy in range(-55, 51, 15)
                     if (dx, dy) not in offsets]
    extra_offsets.sort(key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
    occupied = {}
    point_boxes = {}
    from matplotlib.transforms import Bbox
    point_radius = fig.dpi * 6 / 72
    for ax, x, y, *_ in specifications:
        px, py = ax.transData.transform((x, y))
        point_boxes.setdefault(ax, []).append(Bbox.from_extents(
            px - point_radius, py - point_radius, px + point_radius, py + point_radius))
    for ax, x, y, number, color, dataset in specifications:
        if ax not in occupied:
            occupied[ax] = [text.get_window_extent(renderer).expanded(1.04, 1.1)
                            for text in ax.texts if text.get_text()]
            if ax.get_legend() is not None:
                occupied[ax].append(ax.get_legend().get_window_extent(renderer).expanded(1.02, 1.05))
        candidates = offsets if dataset == "Test" else [offsets[i] for i in
            (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16)]
        candidates = [*candidates, *extra_offsets]
        best, best_score = None, float("inf")
        for index, (dx, dy) in enumerate(candidates):
            artist = ax.annotate(number, (x, y), xytext=(dx, dy), textcoords="offset points",
                                 ha="left", va="bottom", color=color, fontsize=17,
                                 fontweight="medium", zorder=5)
            box = artist.get_window_extent(renderer).expanded(1.12, 1.15)
            overlaps = sum(box.overlaps(other) for other in occupied[ax])
            point_overlaps = sum(box.overlaps(other) for other in point_boxes[ax])
            outside = not (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1))
            score = 1000 * outside + 100 * overlaps + 15 * point_overlaps + index * 0.1
            artist.remove()
            if score < best_score:
                best, best_score = (dx, dy, box, index), score
            if score < 1:
                break
        dx, dy, box, index = best
        ax.annotate(number, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left", va="bottom", color=color, fontsize=17, fontweight="medium", zorder=5,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.45,
                                "alpha": 0.6, "shrinkA": 1.5, "shrinkB": 4}
                    if index >= 6 else None)
        occupied[ax].append(box)


def _species_key(fig, names):
    """Identify the main figure's numbered points without repeating the heatmap."""
    fig.text(0.025, 0.175, "Species key for panels A–B", fontsize=21,
             fontweight="semibold", color=INK, va="top")
    rows = (len(names) + 3) // 4
    for i, name in enumerate(names):
        column, row = divmod(i, rows)
        fig.text(0.025 + column * 0.245, 0.147 - row * 0.0245,
                 _species_label(name, i + 1), fontsize=18.5, color=MUTED, va="top")


def _performance_heatmap(fig, performance, names):
    """One named-species layer with adjacent test and in-house metric blocks."""
    require(not performance.duplicated(["dataset", "species"]).any(), "Duplicate heatmap metric rows")
    values = performance.set_index(["dataset", "species"])
    matrix = np.full((len(names), len(DATASETS) * len(HEATMAP_METRICS)), np.nan)
    for row, species in enumerate(names):
        for block, dataset in enumerate(DATASETS):
            if (dataset, species) in values.index:
                start = block * len(HEATMAP_METRICS)
                matrix[row, start:start + len(HEATMAP_METRICS)] = (
                    100 * values.loc[(dataset, species), list(HEATMAP_METRICS)].to_numpy(dtype=float))
    # Keep the positive blue scale and use orange for negative MCC values.
    cmap = LinearSegmentedColormap.from_list(
        "paper_performance", [(0.0, COLORS["In-house"]), (0.5, "#ffffff"),
                              (0.75, "#c7dcf8"), (1.0, COLORS["Test"])])
    cmap.set_bad(GRID)
    # All metrics are displayed as percentages; MCC spans -100% to 100%.
    lower = -100
    ax = fig.add_axes([0.225, 0.565, 0.71, 0.325])
    mesh = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=lower, vmax=100,
                     aspect="auto", interpolation="none")
    ax.set_yticks(range(len(names)), [_species_label(name, i + 1) for i, name in enumerate(names)], fontsize=19.5)
    ax.set_xticks(range(matrix.shape[1]), list(HEATMAP_LABELS) * len(DATASETS), fontsize=18)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", which="both", length=0, pad=8)
    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.axvline(len(HEATMAP_METRICS) - 0.5, color="white", linewidth=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(len(names)):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if np.isfinite(value):
                r, g, b, _ = cmap(mesh.norm(value))
                color = "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.53 else INK
                label = f"{value:.1f}"
            else:
                color, label = MUTED, "—"
            ax.text(column, row, label, ha="center", va="center", fontsize=18,
                    color=color, fontweight="medium")
    fig.text(0.07, 0.965, "A   Species-specific performance", fontsize=29,
             fontweight="semibold", va="bottom")
    for block, dataset in enumerate(DATASETS):
        fig.text(0.225 + 0.71 * (block + 0.5) / len(DATASETS), 0.9375,
                 DISPLAY[dataset], ha="center", va="bottom", fontsize=23,
                 fontweight="semibold", color=COLORS[dataset])
    colorbar_ax = fig.add_axes([0.955, 0.565, 0.012, 0.325])
    colorbar = fig.colorbar(mesh, cax=colorbar_ax, ticks=np.linspace(lower, 100, 5))
    colorbar.ax.set_title("Metric\n(%)", fontsize=18, pad=12)
    colorbar.ax.tick_params(labelsize=18, length=3)
    colorbar.outline.set_visible(False)


def make_figures(tables: dict[str, pd.DataFrame], output_dir: Path) -> list[Path]:
    """Create the three-panel main and four-panel supplementary figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    species = tables["species_metrics"].loc[
        tables["species_metrics"].dataset.isin(DATASETS)
    ].copy()
    names = sorted(species.species.unique())
    species["species_number"] = species.species.map({name: i + 1 for i, name in enumerate(names)})
    required = ["dataset", "species", "auroc", "auroc_simultaneous_low", "auroc_simultaneous_high",
                "train_n", "validation_n", "train_positive_rate", "validation_positive_rate",
                "predicted_positive_rate"]
    missing = set(required) - set(species)
    if missing:
        raise ValueError(f"Species metrics missing plot columns: {sorted(missing)}")
    if species.duplicated(["dataset", "species"]).any():
        raise ValueError("Species metrics must contain one row per dataset and species")
    paths = []
    with plt.rc_context(_theme()):
        for stage, stem in (("train", "species_performance_multipanel"),
                            ("validation", "species_performance_supplementary")):
            main_figure = stage == "train"
            fig = plt.figure(figsize=(20, 14 if main_figure else 20))
            if main_figure:
                count_letter, rate_letter, bottom_letter = "A", "B", "C"
                top_bounds = {"top": 0.95, "bottom": 0.615}
            else:
                _performance_heatmap(fig, tables["heatmap_metrics"], names)
                count_letter, rate_letter, bottom_letter = "B", "C", "D"
                top_bounds = {"top": 0.515, "bottom": 0.285}
            top = fig.add_gridspec(1, 2, left=0.07, right=0.985, wspace=0.20, **top_bounds)
            axes = [fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])]
            label_specs = []
            _count_panel(axes[0], species, stage, count_letter, tables, label_specs)
            _rate_panel(axes[1], species, stage, rate_letter, tables, label_specs)
            if main_figure:
                bottom = fig.add_axes([0.215, 0.255, 0.77, 0.235])
                _shift_panel(bottom, tables["rate_shifts"], letter=bottom_letter)
                bottom.set_title("", loc="left")
                title = "Changes in positive proportions"
                _species_key(fig, names)
            else:
                bottom = fig.add_gridspec(1, 2, left=0.20, right=0.985, top=0.18,
                                          bottom=0.035, wspace=0.23)
                loss_axes = [fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1])]
                _loss_panel(loss_axes, tables["baseline_metrics"])
                title = "Probability prediction errors"
            fig.text(0.07, 0.515 if main_figure else 0.215, f"{bottom_letter}   {title}",
                     fontsize=29, fontweight="semibold", va="bottom")
            _dataset_legend(axes[0], loc="upper right", ncol=2,
                            bbox_to_anchor=(1, 1.05 if main_figure else 1))
            _place_numbers(fig, label_specs)
            for suffix in ("png", "pdf", "svg"):
                path = output_dir / f"{stem}.{suffix}"
                fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.10)
                paths.append(path)
            plt.close(fig)
    return paths


def write_figure_captions(output, run):
    """Keep each panel's description and statistical methods together."""
    threshold, bootstrap = run["threshold"], run["bootstrap"]
    permutations = run["correlation_monte_carlo_permutations"]
    test, inhouse = run["datasets"]["Test"], run["datasets"]["In-house"]
    auroc_family = run["simultaneous_families"]["species_auroc"]["size"]
    shift_family = run["simultaneous_families"]["observed_and_predicted_rate_shifts"]["size"]
    cohorts = (
        f"triAMPh (xgboost+mlp+han) was evaluated on mined test ({test['pairs']:,} peptide–species pairs; "
        f"{test['peptides']:,} peptides; {test['species']} species) and in-house data "
        f"({inhouse['pairs']:,} pairs; {inhouse['peptides']:,} peptides; {inhouse['species']} species). "
        f"Scores > {threshold:g} were classified as positive."
    )
    species_symbols = "Species are blue circles (mined test) or orange diamonds (in-house). "

    def regression(predictor):
        return (
            f"Lines are dataset-specific, unweighted ordinary least-squares fits using {predictor}; shading shows "
            f"unadjusted, pointwise 95% percentile bands for the fitted mean from {bootstrap:,} bootstrap "
            "resamples of species-level predictor/outcome pairs. "
        )
    permutation_methods = []
    for name, cohort in (("mined test", test), ("in-house", inhouse)):
        n_species = cohort["species"]
        if n_species <= 8:
            count = math.factorial(n_species)
            permutation_methods.append(
                f"all {count:,} permutations for {name} (raw p = b/{count:,})")
        else:
            permutation_methods.append(
                f"{permutations:,} random permutations for {name} (raw p = (b + 1)/{permutations + 1:,})")
    correlations = (
        "Spearman ρ uses average ranks for ties; two-sided p-values permute outcomes among species within "
        "datasets: " + "; ".join(permutation_methods) +
        ", where b counts |ρ_permuted| ≥ |ρ_observed|. Displayed p-values are Holm-adjusted across eight "
        "correlations (two relationships × training/validation × two datasets). These species-level analyses "
        "assume exchangeability and condition on estimated outcomes."
    )
    peptide_bootstrap = (
        f"Intervals use {bootstrap:,} peptide-ID bootstrap resamples within fixed-size test-only, in-house-only, "
        "and shared-ID strata, retaining each peptide's observations jointly across species/datasets; "
        "the fitted model, learning frequencies, and species are held fixed. "
    )

    def simultaneous(family, limits):
        return (
            f"Error bars are approximate 95% simultaneous intervals across {family}: estimate ± c × bootstrap "
            "standard deviation, where c is the 95th percentile of the largest absolute standardized bootstrap "
            f"deviation across that family; bounds are clipped to {limits}. "
        )

    def count_panel(letter, stage, repeated_panel):
        return (
            f"({letter}) Species AUROC versus {stage} peptide–species pair count (log scale); the dotted line "
            "marks AUROC = 50%. " + species_symbols +
            simultaneous(f"{auroc_family} species–dataset AUROCs", "0–100%") + peptide_bootstrap +
            f"The repeated intervals in {repeated_panel} belong to this same correction family. " +
            regression("log2(count)") + correlations
        )

    def label_panel(letter, stage):
        return (
            f"({letter}) Predicted positive proportions versus {stage} positive-label fractions; the dashed "
            "diagonal indicates equality. " + species_symbols + regression("the label fraction") + correlations
        )

    main = [
        "Main figure. Species performance in relation to training representation and label frequencies.",
        cohorts,
        count_panel("A", "training", "supplementary B"),
        label_panel("B", "training"),
        f"(C) Observed (green circles) and predicted (purple squares) positive-rate differences, in-house minus "
        f"mined test, for {shift_family // 2} shared species (percentage points); the dashed line marks no change. " +
        simultaneous(f"{shift_family} observed/predicted differences", "−100 to 100 percentage points") +
        peptide_bootstrap + "This correction family is separate from the AUROC family in A.",
    ]
    supplementary = [
        "Supplementary figure. Species-level performance, validation representation, and frequency-baseline prediction errors.",
        cohorts,
        "(A) Species-level accuracy (Acc.), precision (Prec.), recall, positive-class F1, Matthews correlation "
        "coefficient (MCC), AUROC, and average precision (AP). Cells show point estimates as percentages without "
        "% symbols; MCC ranges from −100% to 100%, other metrics from 0% to 100%. Gray dashes indicate absent "
        "species. AUROC/AP use continuous scores; other metrics use thresholded predictions. No intervals or "
        "hypothesis tests are attached to heatmap cells.",
        count_panel("B", "validation", "main A"),
        label_panel("C", "validation"),
        "(D) Brier score and natural-log loss, pooled over peptide–species pairs, for triAMPh and baselines "
        "assigning each pair its species' training or validation positive-label fraction; lower is better. "
        "Blue circles denote mined test and orange diamonds in-house. Error bars are unadjusted, pointwise "
        "95% intervals (2.5th–97.5th bootstrap percentiles). " + peptide_bootstrap +
        "These intervals do not test differences between predictors.",
    ]
    (output / "figure_caption.txt").write_text("\n\n".join(main) + "\n")
    (output / "supplementary_figure_caption.txt").write_text("\n\n".join(supplementary) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=199999)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    require(args.bootstrap >= 1000, "Use at least 1,000 bootstrap draws")
    require(args.permutations >= 1000, "Use at least 1,000 Monte Carlo permutations")
    require(0 < args.threshold < 1, "Threshold must be in (0, 1)")
    evaluations, learning, paths = load_inputs(args.data_dir)
    print("Validated prediction ordering and peptide IDs.", flush=True)
    points, draws, lp, ld, cluster_info = calculate_bootstraps(
        evaluations, learning, args.bootstrap, args.seed, args.threshold)
    tables, families = result_tables(learning, points, draws, lp, ld)
    tables["heatmap_metrics"] = heatmap_metric_table(evaluations, args.threshold)
    tables.update(figure_statistics(tables["species_metrics"], args.bootstrap, args.seed + 2, args.permutations))
    intermediate_dir = args.output_dir / "intermediates"
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(intermediate_dir / f"{name}.csv", index=False, float_format="%.10g")
    figures = make_figures(tables, args.output_dir)
    import sklearn
    manifest = {
        "model": "xgboost+mlp+han", "threshold": args.threshold, "bootstrap": args.bootstrap,
        "decision_rule": "score > threshold",
        "seed": args.seed, "correlation_monte_carlo_permutations": args.permutations,
        "regression_species_bootstrap_seed": args.seed + 2,
        "bootstrap_scheme": "peptide ID, joint dataset-membership strata; batch size 200",
        "simultaneous_interval_method": "95% max-absolute-standardized-deviation bootstrap; bounded to parameter space",
        "simultaneous_families": families,
        "correlation_adjustment": "Holm across 8 correlations in the main and supplementary figures",
        "regression_bands": "pointwise 95% species-pairs bootstrap mean-fit intervals",
        "loss_intervals": "pointwise 95% peptide-cluster bootstrap percentile intervals",
        "heatmap": {"figure": "supplementary panel A",
                    "metrics": list(HEATMAP_METRICS), "estimates": "per-species point estimates",
                    "f1_definition": "positive-class binary F1",
                    "display_units": "percent for all metrics; MCC ranges from -100% to 100%",
                    "color_scale_percent": [-100, 100],
                    "cell_labels": "one decimal place, without percent signs",
                    "missing_species": "gray cells with dashes; not zero scores"},
        "models_and_learning_frequencies": "fixed; intervals quantify evaluation-sample uncertainty",
        **cluster_info,
        "data_checks": {"labels_and_species_order_verified": True, "unique_peptide_species_pairs": True,
                        "one_to_one_sequence_ID_mapping": True, "disjoint_supervised_split_IDs": True},
        "datasets": {name: {"pairs": len(frame), "peptides": frame.ID.nunique(), "species": frame.species.nunique()}
                     for name, frame in evaluations.items()},
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__, "scikit-learn": sklearn.__version__},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
        "tables": {name: len(frame) for name, frame in tables.items()},
        "figures": [p.name for p in figures]}
    write_figure_captions(args.output_dir, manifest)
    (intermediate_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved two figures (PNG/PDF/SVG) to {args.output_dir}; {len(tables)} supporting tables to {intermediate_dir}.")


if __name__ == "__main__":
    main()

