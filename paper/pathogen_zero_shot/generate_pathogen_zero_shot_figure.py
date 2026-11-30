#!/usr/bin/env python3
"""Plot pathogen-centric zero-shot performance from saved prediction arrays.

Run from any directory (requires numpy, pandas, matplotlib, scikit-learn)::

    python /path/to/triAMPh/paper/pathogen_zero_shot/generate_pathogen_zero_shot_figure.py

Defaults to the xgboost+mlp+han ensemble in triAMPh/data/predictions. Labels
come from inductive_extra_pathogens_labels.npy; the file ending in the model
name contains scores, NOT labels. --name selects a different saved model.
Positive predictions require scores strictly greater than the threshold,
fixed at 0.5 by default; it is never fitted to this test set.

Panels A–C share a count-descending species order: (A) positive/negative pair
counts and each species' share of evaluation pairs, (B) threshold metrics,
(C) AUROC and average precision with positive fraction as an AP reference,
and (D) pooled versus unweighted species-average metrics. AP is sklearn's
average_precision_score, not trapezoidal PR AUC. F1 is positive-class F1;
species-average F1 is the mean of these F1 scores, not a class-macro F1.

Writes PNG/PDF/SVG, per_species_metrics.csv, overall_metrics.csv, and
analysis_notes.txt to results/ beside this script (override --output-dir).
Figure and CSV metrics are percentages (100 times their native value),
including MCC on a [-100, 100] scale. Input scores, the threshold, and CSV
columns named *_fraction retain their [0, 1] units. The heatmap colour range
spans the observed threshold metrics. Undefined
metrics are NaN (NA in CSV/plots); macro means use only defined species,
whose counts are recorded in the overall table. These are point estimates.

Inputs must already be aligned row-for-row. Length checks cannot establish
alignment without example IDs. Counts describe pairs, not unique peptides.
Pathogen arrays are trusted local NumPy object arrays (allow_pickle=True).
The zero-shot designation comes from the supplied evaluation split; these
three arrays alone cannot verify exclusion from model development.
"""

import argparse
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "triamph-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
PREDICTION_DIR = HERE.parents[1] / "data" / "predictions"
PREFIX = "inductive_extra_pathogens"
METRICS = ["Accuracy", "Precision", "Recall", "F1", "MCC", "AUROC", "AP"]
THRESHOLD_METRICS = METRICS[:5]
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00a782"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def load_arrays(predictions_dir, name):
    """Validate labels, probabilities, species names, and common vector length."""
    paths = {
        "labels": predictions_dir / f"{PREFIX}_labels.npy",
        "scores": predictions_dir / f"{PREFIX}_{name}.npy",
        "pathogens": predictions_dir / f"{PREFIX}_pathogens.npy",
    }
    arrays = {key: np.load(path, allow_pickle=(key == "pathogens"))
              for key, path in paths.items()}
    labels, scores, pathogens = (arrays[key] for key in paths)
    if any(array.ndim != 1 for array in arrays.values()):
        raise ValueError("Labels, scores, and pathogens must be one-dimensional arrays.")
    if not len(labels) or any(len(array) != len(labels) for array in arrays.values()):
        raise ValueError("Labels, scores, and pathogens must be nonempty and equally long.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1; do not use predictions as labels.")
    if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite real numbers.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Prediction scores must be probabilities in [0, 1].")
    if any(not isinstance(p, str) or not p.strip() for p in pathogens):
        raise ValueError("Pathogen names must be nonempty strings.")
    return labels.astype(int), scores.astype(float), pathogens, paths


def calculate_metrics(labels, scores, threshold):
    """Keep undefined quantities explicit, including zero-denominator MCC."""
    predicted = scores > threshold
    positive = labels == 1
    tp = int(np.sum(positive & predicted))
    tn = int(np.sum(~positive & ~predicted))
    fp = int(np.sum(~positive & predicted))
    fn = int(np.sum(positive & ~predicted))
    n_positive, n_negative = tp + fn, tn + fp
    mcc_denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {
        "n_pairs": len(labels), "n_positive": n_positive, "n_negative": n_negative,
        "positive_fraction": n_positive / len(labels),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": (tp + tn) / len(labels),
        "Precision": tp / (tp + fp) if tp + fp else np.nan,
        "Recall": tp / n_positive if n_positive else np.nan,
        "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "MCC": (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else np.nan,
        "AUROC": roc_auc_score(labels, scores) if n_positive and n_negative else np.nan,
        "AP": average_precision_score(labels, scores) if n_positive else np.nan,
    }


def summarize(labels, scores, pathogens, threshold, name):
    rows = []
    for pathogen in np.unique(pathogens):
        selected = pathogens == pathogen
        rows.append({"pathogen": pathogen, "model": name, "threshold": threshold,
                     "dataset_fraction": float(np.mean(selected)),
                     **calculate_metrics(labels[selected], scores[selected], threshold)})
    species = pd.DataFrame(rows).sort_values(
        ["n_pairs", "pathogen"], ascending=[False, True], ignore_index=True
    )
    pooled = calculate_metrics(labels, scores, threshold)
    # Convert once, before plotting/export; counts, fractions, and threshold
    # retain their original units. MCC is also scaled by 100 for consistency.
    species[METRICS] *= 100
    pooled.update({metric: 100 * pooled[metric] for metric in METRICS})
    overall = pd.DataFrame([
        {"model": name, "threshold": threshold, "metric": metric,
         "pooled": pooled[metric], "species_macro": species[metric].mean(),
         "n_species_defined": int(species[metric].notna().sum()),
         "n_species": len(species), "n_pairs": len(labels)}
        for metric in METRICS
    ])
    return species, overall, pooled


def format_species_axis(ax, species, show_names=True):
    ax.set_yticks(np.arange(len(species)))
    ax.set_yticklabels(species.pathogen if show_names else [""] * len(species),
                       fontstyle="italic")
    ax.set_ylim(len(species) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.7)


def padded_limits(values):
    """Observed range with 5% padding per side (at least one percentage point)."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0, 100
    low, high = float(finite.min()), float(finite.max())
    margin = max(1.0, 0.05 * (high - low))
    return low - margin, high + margin


def draw_figure(species, overall, pooled, threshold, name):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 7.5,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": INK,
        "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    height = max(4.6, 2.2 + 0.40 * len(species))
    fig, axes = plt.subplots(2, 2, figsize=(7.8, height),
                             gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.225, right=0.93, top=0.89, bottom=0.10,
                        wspace=0.34, hspace=0.72)
    y = np.arange(len(species))

    # A: one denominator for every contribution: all evaluation pairs.
    ax = axes[0, 0]
    format_species_axis(ax, species)
    ax.barh(y, species.n_positive, height=0.58, color=BLUE,
            label=f"Positive (n={pooled['n_positive']:,})", zorder=3)
    ax.barh(y, species.n_negative, left=species.n_positive, height=0.58,
            color=ORANGE, label=f"Negative (n={pooled['n_negative']:,})", zorder=3)
    maximum = species.n_pairs.max()
    for yi, row in zip(y, species.itertuples(index=False)):
        for count, left, color in [(row.n_positive, 0, "white"),
                                    (row.n_negative, row.n_positive, INK)]:
            if count >= maximum * 0.065:
                ax.text(left + count / 2, yi, f"{count:,}", ha="center", va="center",
                        color=color, fontsize=6.5)
        ax.text(row.n_pairs + maximum * 0.025, yi,
                f"{row.n_pairs:,} ({row.dataset_fraction:.1%})", va="center", fontsize=6.5)
    ax.set_xlim(0, maximum * 1.52)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.set_xlabel("Peptide–pathogen pairs")
    ax.set_title("A  Dataset contribution", loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2,
              frameon=False, fontsize=6.3, borderaxespad=0, columnspacing=0.9,
              handlelength=1.3)

    # C: class balance supplies the relevant reference for average precision.
    ax = axes[1, 0]
    format_species_axis(ax, species)
    # Include prevalence ticks and the chance reference in the visible range.
    limits = padded_limits(np.r_[species[["AUROC", "AP"]].to_numpy().ravel(),
                                 100 * species.positive_fraction, 50])
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axvline(50, color="#aaaaaa", linestyle="--", linewidth=0.9)
    for metric, offset, color, marker, label in [
        ("AUROC", -0.17, BLUE, "o", "AUROC"),
        ("AP", 0.17, GREEN, "D", "AP"),
    ]:
        ax.scatter(species[metric], y + offset, s=18, color=color, marker=marker,
                   zorder=4, label=label)
        for yi, value in zip(y + offset, species[metric]):
            if np.isfinite(value):
                # Labels may extend into the panel gutter, keeping the data
                # limits tight without covering the prevalence ticks.
                ax.annotate(f"{value:.1f}", (value, yi),
                            xytext=(4, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=6.1, color=color)
            else:
                ax.text(0.98, yi, "NA", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=6.1, color=color)
    ax.scatter(100 * species.positive_fraction, y + 0.17, color=MUTED, marker="|", s=48,
               linewidths=1.1, label="Positive %", zorder=3)
    ax.set_xlabel("Score / positive pairs (%)")
    ax.set_title("C  Per-species discrimination", loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=3,
              frameon=False, fontsize=6.5, handletextpad=0.2, columnspacing=0.6,
              borderaxespad=0)

    # B: use the full colour scale only across observed threshold metrics.
    ax = axes[0, 1]
    cmap = LinearSegmentedColormap.from_list("metric_values", ["#edf4fc", BLUE])
    cmap.set_bad("#eeeeee")
    values = species[THRESHOLD_METRICS].to_numpy(float)
    finite_values = values[np.isfinite(values)]
    vmin, vmax = (float(finite_values.min()), float(finite_values.max())) if finite_values.size else (0, 100)
    # A constant/undefined matrix has no observed span; keep plotting usable.
    if vmin == vmax:
        vmin, vmax = max(-100, vmin - 0.5), min(100, vmax + 0.5)
    heat = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax,
                     aspect="auto", interpolation="nearest")
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(species))
    ax.set_xticks(np.arange(len(THRESHOLD_METRICS)))
    ax.set_xticklabels(["Acc.", "Prec.", "Recall", "F1", "MCC"])
    ax.tick_params(axis="both", length=0, pad=5)
    ax.set_xticks(np.arange(-0.5, len(THRESHOLD_METRICS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(species), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.spines["bottom"].set_visible(False)
    for (row, col), value in np.ndenumerate(values):
        label = f"{value:.1f}" if np.isfinite(value) else "NA"
        ax.text(col, row, label, ha="center", va="center", fontsize=7.4,
                color="white" if np.isfinite(value) and heat.norm(value) > 0.63 else INK)
    ax.set_title("B  Threshold metrics (%)", loc="left", pad=24)
    ax.text(0, 1.04, f"Score > {100 * threshold:g}%", transform=ax.transAxes,
            fontsize=6.5, color=MUTED)
    colorbar_ax = ax.inset_axes([1.025, 0, 0.035, 1])
    inner_ticks = MaxNLocator(nbins=4).tick_values(vmin, vmax)
    # Include exact endpoints, keeping interior labels clear of them.
    inner_ticks = inner_ticks[(inner_ticks > vmin + 0.1 * (vmax - vmin))
                              & (inner_ticks < vmax - 0.1 * (vmax - vmin))]
    colorbar = fig.colorbar(heat, cax=colorbar_ax, ticks=[vmin, *inner_ticks, vmax],
                            format=FormatStrFormatter("%.1f"))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=6, length=2, pad=2)

    # D: pooling rows and averaging species answer different questions.
    ax = axes[1, 1]
    summary = overall.set_index("metric").loc[["AUROC", "AP", "F1", "MCC",
                                               "Accuracy", "Precision", "Recall"]]
    sy = np.arange(len(summary))
    for yi, row in zip(sy, summary.itertuples()):
        if np.isfinite(row.pooled) and np.isfinite(row.species_macro):
            ax.plot([row.pooled, row.species_macro], [yi, yi], color="#c2c2c2",
                     linewidth=2, zorder=2)
    for column, color, marker, label in [
        ("pooled", BLUE, "o", "Pooled pairs"),
        ("species_macro", ORANGE, "D", "Species mean"),
    ]:
        # An open circle remains visible when the two estimates coincide.
        ax.scatter(summary[column], sy, s=30 if column == "pooled" else 17,
                   facecolors="none" if column == "pooled" else color,
                   edgecolors=color, linewidths=1.0, marker=marker, label=label, zorder=4)
    ax.set_yticks(sy)
    ax.set_yticklabels(summary.index)
    ax.set_ylim(len(summary) - 0.5, -0.5)
    score_values = summary[["pooled", "species_macro"]].to_numpy()
    ax.set_xlim(*padded_limits(score_values))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    for yi, row in zip(sy, summary.itertuples()):
        if not np.isfinite(row.pooled) or not np.isfinite(row.species_macro):
            ax.text(0.02, yi + 0.25, "NA", transform=ax.get_yaxis_transform(),
                    fontsize=6, color=MUTED)
    ax.set_xlabel("Metric value (%)")
    ax.set_title("D  Pooled vs. species mean", loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2,
              frameon=False, fontsize=6.5, borderaxespad=0,
              handletextpad=0.3, columnspacing=0.8)
    return fig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="xgboost+mlp+han", help="Model suffix of the prediction file.")
    parser.add_argument("--predictions-dir", type=Path, default=PREDICTION_DIR)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--threshold", type=float, default=0.5, help="Predict positive only for scores strictly above this threshold (default: 0.5).")
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"], default=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution (default: 600).")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error("--threshold must be a finite number in [0, 1].")
    if args.dpi <= 0:
        parser.error("--dpi must be positive.")
    if not args.name or args.name in {"labels", "pathogens"} or any(c in args.name for c in "/\\"):
        parser.error("--name must be a model filename suffix, not labels/pathogens or a path.")
    return parser, args


def main():
    parser, args = parse_args()
    try:
        labels, scores, pathogens, paths = load_arrays(args.predictions_dir, args.name)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    species, overall, pooled = summarize(labels, scores, pathogens, args.threshold, args.name)
    fig = draw_figure(species, overall, pooled, args.threshold, args.name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    species.to_csv(args.output_dir / "per_species_metrics.csv", index=False, na_rep="NA")
    overall.to_csv(args.output_dir / "overall_metrics.csv", index=False, na_rep="NA")
    for extension in dict.fromkeys(args.formats):
        destination = args.output_dir / f"pathogen_zero_shot.{extension}"
        fig.savefig(destination, dpi=args.dpi, facecolor="white", bbox_inches="tight", pad_inches=0.12)
        print(f"Saved {destination}")
    plt.close(fig)
    notes = (
        f"Model: {args.name}\nPositive prediction: score > {args.threshold:g}\n"
        + "".join(f"{key}: {path.resolve()}\n" for key, path in paths.items())
        + f"\nEvaluation: {len(labels)} pairs, {len(species)} species, "
          f"{pooled['n_positive']} positive, {pooled['n_negative']} negative.\n"
        + "Counts are peptide-pathogen pairs, not unique peptides. dataset_fraction uses all evaluation pairs as its denominator.\n"
          "Species are sorted by pair count descending, with alphabetical tie-breaking.\n"
          "Figure and CSV metrics are percentages (native value times 100), including MCC in [-100, 100].\n"
          "Input scores, the threshold and CSV *_fraction columns retain [0, 1] units. No rounding precedes averaging.\n"
          "Panels: A contribution, B threshold metrics, C discrimination, D pooled versus species mean.\n"
          "Heatmap colour limits span the observed threshold metrics; a constant matrix uses a narrow display range.\n"
          "Panels C/D use observed x ranges with 5% padding (at least 1 percentage point); C includes prevalence and the 50% reference.\n"
          "F1 is positive-class F1. AP is sklearn average precision, not trapezoidal PR AUC.\n"
          "AUROC requires both observed classes; AP requires at least one positive.\n"
          "Undefined precision, recall, F1 and MCC (zero denominator) are NA.\n"
          "Species macro means average defined per-species metrics equally; n_species_defined records each denominator.\n"
          "Pooled metrics are recomputed on all pairs, not averages of per-species values.\n"
          "The positive percentage is an AP reference; AUROC's chance reference is 50%.\n"
          "These are descriptive point estimates; no confidence intervals or significance tests are implied.\n"
          "The fixed threshold is not optimized on held-out data.\n"
          "Arrays are assumed aligned: equal lengths cannot verify row identity without example IDs.\n"
          "The input arrays alone cannot establish species exclusion from model development.\n"
    )
    (args.output_dir / "analysis_notes.txt").write_text(notes, encoding="utf-8")
    print("\nPer-species metrics (%; dataset_fraction remains in [0, 1]):")
    print(species[["pathogen", "n_pairs", "dataset_fraction", *METRICS]].to_string(index=False, float_format="%.4f"))
    print("\nPooled vs. species mean:")
    print(overall[["metric", "pooled", "species_macro", "n_species_defined"]].to_string(index=False, float_format="%.4f"))
    print(f"\nTables and analysis notes: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
