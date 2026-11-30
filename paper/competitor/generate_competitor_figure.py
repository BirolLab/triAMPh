#!/usr/bin/env python3
"""Compare triAMPh against DBAASP and AMPSpeciesSpecific for the JAC manuscript.

Two evaluation sets are used: the public inductive test set ("Test") and the
in-house set ("In-house").  Each competitor is scored on its own subset
of those sets, because the tools accept different peptides (DBAASP needs >=9 aa,
AMPSpeciesSpecific <=50 aa), so the four comparisons are kept separate.

Predictions come from ./predictions, where peptide IDs have already been
reconciled with triAMPh's convention: in-house peptides that also occur in the
public databases carry their public ID.  Labels come from the repository's own
data/csvs; both competitors share them, since each prediction file already holds
only the pairs that competitor was able to score.

Writes dbaasp_metrics.csv, ampss_metrics.csv and p_values.csv to ./intermediates.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
PRED = HERE / "predictions"
OUT = HERE / "intermediates"
DATA = HERE.parents[1] / "data" / "csvs"

NUM_BOOTSTRAP = 100_000
THRESHOLD = 0.01
BASE_SEED = 42
FORCE = "--force" in sys.argv          # recompute even if intermediates exist

# Validated categorical slots 1-3 (see dataviz palette); shape encodes identity too,
# so the figure survives greyscale printing and colour-vision deficiency.
INK, INK_SOFT = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
STYLE = {"triAMPh": ("#257de0", "D"), "DBAASP": ("#f47230", "o"),
         "AMPSS": ("#00b894", "s")}
FULL_NAME = {"DBAASP": "Vishnepolsky et al.", "AMPSS": "AMPSpeciesSpecific"}
SET_NAME = {"Test": "Mined Test", "In-house": "In-house"}
# A model shown to be significantly outperformed is drawn faded.
FADED = 0.3
# Composition panels: one slot per species that at least one tool can score, so
# "Other" means only "no tool evaluates it". The ninth slot is outside the
# documented eight and was validated against its stack neighbours.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#00829e"]
OTHER, OTHER_COLOUR = "Other", "#c2c2c2"

METRICS = ["Accuracy", "Precision", "Recall", "Micro F1-Score",
           "Macro F1-Score", "MCC", "AUROC", "Average Precision"]
# These need a ranking, not a label. Fed a hard 0/1 call, roc_auc_score degenerates
# to balanced accuracy, so for a binary model they are left undefined rather than
# reported next to a probability-based score.
SCORE_ONLY_METRICS = {"AUROC", "Average Precision"}
BINARY_MODELS = {"DBAASP"}

# DBAASP reports one file per strain; map each to the species triAMPh predicts for.
DBAASP_STRAINS = {
    "test": {"25922": "Escherichia coli", "27853": "Pseudomonas aeruginosa",
             "700603": "Klebsiella pneumoniae", "14028": "Salmonella enterica",
             "19606": "Acinetobacter baumannii", "25923": "Staphylococcus aureus",
             "6633": "Bacillus subtilis", "29212": "Enterococcus faecalis"},
    "inhouse": {"ATCC25922": "Escherichia coli", "ATCC27853": "Pseudomonas aeruginosa",
                "ATCC19606": "Acinetobacter baumannii", "ATCC29212": "Enterococcus faecalis"},
}
AMPSS_SPECIES = {"B. subtilis": "Bacillus subtilis", "E. coli": "Escherichia coli",
                 "P. aeruginosa": "Pseudomonas aeruginosa", "S. aureus": "Staphylococcus aureus",
                 "S. epidermidis": "Staphylococcus epidermidis"}


# ================================== LOADING ==================================
def test_labels():
    """Held-out public pairs; this table stores Link as Positive/Negative."""
    t = pd.read_csv(DATA / "supervision_edges" / "test.csv", dtype={"ID": str})
    return t[["ID", "Pathogens"]].assign(Link=(t["Link"] == "Positive").astype(int))


def inhouse_labels():
    """In-house pairs, split across one file per class."""
    frames = [pd.read_csv(DATA / f"{cls}_inhouse.csv", dtype={"ID": str}).assign(Link=link)
              for cls, link in [("positive", 1), ("negative", 0)]]
    # Keep only the join keys and the label; Sequence would clash on the merge.
    return pd.concat(frames, ignore_index=True)[["ID", "Pathogens", "Link"]]


def dbaasp_predictions(subset):
    """DBAASP's calls for one subset, concatenated over its per-strain files."""
    frames = []
    for strain, species in DBAASP_STRAINS[subset].items():
        t = pd.read_csv(PRED / f"DBAASP_{subset}_results" / f"{strain}.tsv",
                        sep="\t", dtype={"ID": str})
        frames.append(pd.DataFrame({"ID": t["ID"], "Pathogens": species,
                                    "DBAASP": (t["Class"] == "Active").astype(int)}))
    return pd.concat(frames, ignore_index=True)


def ampss_predictions(subset):
    """AMPSpeciesSpecific scores, reshaped from one column per species to long form."""
    wide = pd.read_csv(PRED / f"ampspeciesspecific_{subset}_results.csv", dtype={"ID": str})
    long = wide.melt(id_vars="ID", value_vars=list(AMPSS_SPECIES),
                     var_name="Pathogens", value_name="AMPSS")
    return long.assign(Pathogens=long["Pathogens"].map(AMPSS_SPECIES))


def comparison(prefix, subset, predictions, labels):
    """Join a competitor's predictions, the labels and triAMPh's predictions."""
    triamph = pd.read_csv(PRED / f"{prefix}_{subset}_xgboost+mlp+han.csv", dtype={"ID": str})
    triamph = triamph[["ID", "Pathogens", "Pred"]].rename(columns={"Pred": "triAMPh"})
    return (predictions.merge(labels, on=["ID", "Pathogens"])
                       .merge(triamph, on=["ID", "Pathogens"]))


# ================================== METRICS ==================================
METRIC_FUNCTIONS = {
    "Accuracy": accuracy_score, "Precision": precision_score, "Recall": recall_score,
    "Micro F1-Score": f1_score, "MCC": matthews_corrcoef,
    "AUROC": roc_auc_score, "Average Precision": average_precision_score,
}


def calculate_macro_f1(labs, preds, pathogens, unique_pathogens_pool=None):
    """F1 averaged over the pathogens present, so common species cannot dominate."""
    if unique_pathogens_pool is None:
        unique_pathogens_pool = np.unique(pathogens)
    scores = []
    for pathogen in unique_pathogens_pool:
        mask = pathogens == pathogen
        # A rare pathogen can be missing from a bootstrap resample; average over
        # the classes actually present, and tolerate an all-negative slice.
        if np.any(mask):
            scores.append(f1_score(labs[mask], preds[mask], zero_division=0))
    return np.mean(scores) if scores else 0.0


def metric_value(labs, scores, pathogens, metric, pathogen_pool=None):
    """One metric, thresholding at 0.5 for everything but the ranking metrics."""
    if metric == "Macro F1-Score":
        return calculate_macro_f1(labs, (scores >= 0.5).astype(int), pathogens,
                                  unique_pathogens_pool=pathogen_pool)
    if metric in SCORE_ONLY_METRICS:
        return METRIC_FUNCTIONS[metric](labs, scores)
    return METRIC_FUNCTIONS[metric](labs, (scores >= 0.5).astype(int))


def get_metrics(labs, scores, pathogens, binary=False):
    return pd.DataFrame({
        metric: [np.nan] if (binary and metric in SCORE_ONLY_METRICS)
        else [100 * round(metric_value(labs, scores, pathogens, metric), 4)]
        for metric in METRICS})


def bootstrap_p_value(labs, pathogens, best, second, metric, n_bootstraps, seed):
    """One-sided p: how often resampling fails to reproduce 'best' beating 'second'."""
    rng = np.random.default_rng(seed)
    labs, pathogens = np.array(labs), np.array(pathogens)
    best, second = np.array(best), np.array(second)
    pool = np.unique(pathogens)

    observed = (metric_value(labs, best, pathogens, metric, pool)
                - metric_value(labs, second, pathogens, metric, pool))
    if observed <= 0:
        return 1.0

    failed = 0
    indices = rng.integers(0, len(labs), (n_bootstraps, len(labs)))
    for i in range(n_bootstraps):
        idx = indices[i]
        l, p = labs[idx], pathogens[idx]
        if (metric_value(l, best[idx], p, metric, pool)
                <= metric_value(l, second[idx], p, metric, pool)):
            failed += 1
    return failed / n_bootstraps


def worker_bootstrap_competitors(args):
    """Runs in a worker process; args is one tuple from bootstrap_tasks()."""
    loser, dataset, labs, pathogens, best, second, metric, n_bootstraps, seed = args
    print(f"{dataset} / {metric}", flush=True)
    return {"Metric": metric, "Model": loser, "Set": dataset,
            "p_raw": bootstrap_p_value(labs, pathogens, best, second,
                                       metric, n_bootstraps, seed)}


def metric_table(frames, competitor):
    """One row of metrics per (evaluation set, model)."""
    rows = [get_metrics(df["Link"].to_numpy(), df[model].to_numpy(),
                        df["Pathogens"].to_numpy(), binary=model in BINARY_MODELS)
            .assign(Set=name, Model=model)
            for name, df in frames.items()
            for model in ("triAMPh", competitor)]
    return pd.concat(rows)


def bootstrap_tasks(metrics, frames, competitor):
    """One task per (set, metric), with the better-scoring model passed as 'best'."""
    tasks = []
    for name in np.unique(metrics["Set"]):
        scored = metrics.loc[metrics["Set"] == name]
        df = frames[name]
        for metric in METRICS:
            if competitor in BINARY_MODELS and metric in SCORE_ONLY_METRICS:
                continue
            triamph = scored.loc[scored["Model"] == "triAMPh", metric].iloc[0]
            rival = scored.loc[scored["Model"] == competitor, metric].iloc[0]
            # The task is labelled with the losing model.
            if triamph > rival:
                loser, best, second = competitor, "triAMPh", competitor
            else:
                loser, best, second = f"triAMPh_{competitor}", competitor, "triAMPh"
            tasks.append((loser, name, df["Link"].to_numpy(), df["Pathogens"].to_numpy(),
                          df[best].to_numpy(), df[second].to_numpy(),
                          metric, NUM_BOOTSTRAP, BASE_SEED))
    return tasks


# =================================== FIGURE ==================================
def lane_table(metrics, p_values, competitor):
    """One row per lane: both scores, their difference and the significance flag."""
    rows = []
    for name in ("Test", "In-house"):
        scored = metrics.loc[metrics["Set"] == name]
        for metric in METRICS:
            if competitor in BINARY_MODELS and metric in SCORE_ONLY_METRICS:
                continue
            # bootstrap_tasks labelled each row with the losing model, so the task
            # for this lane is under the competitor's name or "triAMPh_<name>".
            sig = p_values[(p_values["Set"] == name) & (p_values["Metric"] == metric)
                           & p_values["Model"].isin([competitor, f"triAMPh_{competitor}"])]
            rows.append({
                "Metric": metric, "Set": name, "Competitor": competitor,
                "triAMPh": scored.loc[scored["Model"] == "triAMPh", metric].iloc[0],
                "rival": scored.loc[scored["Model"] == competitor, metric].iloc[0],
                "significant": bool(sig["is_significant"].iloc[0]) if len(sig) else False,
            })
    return pd.DataFrame(rows)


def style_axes(ax):
    """Recessive chrome: hairline vertical grid, no box."""
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK_SOFT, labelsize=8)


def composition_table(full, subsets):
    """Pair counts per pathogen for the full set and each competitor's subset."""
    counts = {"Full set": full["Pathogens"].value_counts()}
    counts.update({name: df["Pathogens"].value_counts() for name, df in subsets.items()})
    return pd.DataFrame(counts).fillna(0).astype(int)


def named_species(tables):
    """Every species a tool can score, most pairs first; the rest become "Other"."""
    totals = pd.concat([t.drop(columns="Full set").sum(axis=1) for t in tables])
    totals = totals.groupby(level=0).sum().sort_values(ascending=False)
    return list(totals[totals > 0].head(len(PALETTE)).index)


def draw_composition(ax, table, species, colour):
    """Species mix of each subset, normalised so the small subsets stay legible.

    Subset size would otherwise squeeze the smallest bar to a few percent of the
    panel, so it is carried by the count beside each bar instead of its length.
    """
    bars = list(table.columns)
    grand = table["Full set"].sum()
    labels = []
    for i, bar in enumerate(bars):
        total = table[bar].sum()
        left = 0.0
        for sp in species + [OTHER]:
            n = (table.loc[~table.index.isin(species), bar].sum() if sp == OTHER
                 else int(table.loc[sp, bar]) if sp in table.index else 0)
            if n:
                # The white edge is the surface gap that separates touching segments.
                ax.barh(i, 100 * n / total, left=left, height=0.62,
                        color=colour.get(sp, OTHER_COLOUR), edgecolor="white",
                        linewidth=1.1, zorder=2)
                left += 100 * n / total
        ax.annotate(f"{total:,} ({100 * total / grand:.0f}%)", xy=(103, i),
                    va="center", ha="left", fontsize=8.5, color=INK_SOFT)
        labels.append(bar)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels(labels, fontsize=8.5, color=INK_SOFT)
    ax.set_ylim(len(bars) - 0.45, -0.55)
    # Headroom past 100% is a gutter for the counts, so they never reach the
    # neighbouring panel; the axis itself still stops at 100.
    ax.set_xlim(0, 136)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel("Share of pairs (%)", fontsize=8.5, color=INK_SOFT, labelpad=3)
    ax.xaxis.set_label_coords(100 / 136 / 2, -0.30)


def draw_dumbbells(ax, sub, competitor, show_metrics):
    """One lane per metric, running from the competitor's score to triAMPh's."""
    metrics = [m for m in METRICS if m in set(sub["Metric"])]
    rival_colour, rival_marker = STYLE[competitor]
    for i, metric in enumerate(metrics):
        r = sub[sub["Metric"] == metric].iloc[0]
        delta, sig = r["triAMPh"] - r["rival"], r["significant"]
        # Significance is carried by fading whichever model was beaten.
        loser = ("rival" if delta > 0 else "triAMPh") if sig else None
        ax.plot([r["rival"], r["triAMPh"]], [i, i], color=AXIS, linewidth=2,
                solid_capstyle="round", zorder=2)
        for key, (colour, marker) in (("rival", (rival_colour, rival_marker)),
                                      ("triAMPh", STYLE["triAMPh"])):
            ax.plot(r[key], i, marker=marker, markersize=7, color=colour,
                    markeredgecolor="white", markeredgewidth=1.3, zorder=3,
                    alpha=FADED if key == loser else 1.0)
        ax.annotate(f"{delta:+.1f}", xy=(1.02, i), xycoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=8.5,
                    color=INK if sig else INK_SOFT)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics if show_metrics else [], fontsize=8.5, color=INK_SOFT)
    ax.set_ylim(len(metrics) - 0.4, -0.6)
    ax.set_xlim(0, 100)


def plot_comparison(lanes, comps, path):
    """Six panels: columns are the evaluation sets, rows composition then competitors."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 9, "axes.edgecolor": AXIS, "text.color": INK})
    columns = ["Test", "In-house"]
    species = named_species([comps[c] for c in columns])
    colour = dict(zip(species, PALETTE))
    rows = ["AMPSS", "DBAASP"]           # one dumbbell row per competitor

    fig = plt.figure(figsize=(9.6, 7.8))
    # Row 1 is the spacer that carries the pathogen legend.
    gs = fig.add_gridspec(4, 2, height_ratios=[4.4, 2.2, 9.4, 7.4],
                          left=0.172, right=0.915, top=0.915, bottom=0.115,
                          hspace=0.55, wspace=0.46)

    letters = iter("ABCDEF")

    def panel_letter(ax):
        ax.annotate(next(letters), xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 7), textcoords="offset points", ha="left",
                    va="bottom", fontsize=10, fontweight="bold", color=INK)

    def row_label(ax, text):
        box = ax.get_position()
        fig.text(0.008, (box.y0 + box.y1) / 2, text, rotation=90, va="center",
                 ha="left", fontsize=9, fontweight="bold", color=INK)

    first_row = []
    for j, col in enumerate(columns):
        ax = fig.add_subplot(gs[0, j])
        draw_composition(ax, comps[col], species, colour)
        style_axes(ax)
        panel_letter(ax)
        first_row.append(ax)
        if j == 0:
            row_label(ax, "Composition")

    for k, competitor in enumerate(rows, start=2):
        for j, col in enumerate(columns):
            ax = fig.add_subplot(gs[k, j])
            sub = lanes[(lanes["Competitor"] == competitor) & (lanes["Set"] == col)]
            draw_dumbbells(ax, sub, competitor, show_metrics=(j == 0))
            if k == len(rows) + 1:
                ax.set_xlabel("Score (%)", fontsize=8.5, color=INK_SOFT, labelpad=3)
            style_axes(ax)
            panel_letter(ax)
            if j == 0:
                row_label(ax, FULL_NAME[competitor])

    # One heading per column, sitting above the whole stack.
    for ax, col in zip(first_row, columns):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.975, SET_NAME[col], ha="center",
                 va="top", fontsize=11.5, fontweight="bold", color=INK)

    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")
    patches = [Line2D([], [], marker="s", linestyle="", markersize=8.5,
                      color=colour.get(s, OTHER_COLOUR), label=s)
               for s in species + [OTHER]]
    species_legend = legend_ax.legend(handles=patches, loc="center", ncol=4,
                                      frameon=False, fontsize=8.5,
                                      handletextpad=0.35, columnspacing=1.1,
                                      borderpad=0, labelspacing=0.45)
    for text in species_legend.get_texts():       # binomials are italicised
        if text.get_text() != OTHER:
            text.set_style("italic")

    models = [Line2D([], [], color=STYLE[m][0], marker=STYLE[m][1], linestyle="",
                     markersize=8, markeredgecolor="white", markeredgewidth=1.3,
                     label=FULL_NAME.get(m, m)) for m in ("triAMPh", "AMPSS", "DBAASP")]
    models.append(Line2D([], [], color=INK_SOFT, marker="o", linestyle="",
                         markersize=8, markeredgecolor="white", markeredgewidth=1.3,
                         alpha=FADED,
                         label=f"p<{THRESHOLD:g} after correction"))
    fig.legend(handles=models, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=4, frameon=False, fontsize=8.5, handletextpad=0.3,
               columnspacing=1.6)

    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)

    print(f"Wrote {path.with_suffix('.pdf')} and {path.with_suffix('.png')}")


# =================================== MAIN ====================================
def load_or_compute(dbaasp, ampss):
    """Reuse saved intermediates when they exist; the bootstrap is the slow part."""
    names = ("dbaasp_metrics", "ampss_metrics", "p_values")
    paths = {n: OUT / f"{n}.csv" for n in names}
    if not FORCE and all(p.exists() for p in paths.values()):
        print(f"Reusing intermediates in {OUT} (pass --force to recompute)")
        return tuple(pd.read_csv(paths[n], index_col=0) for n in names)

    dbaasp_metrics = metric_table(dbaasp, "DBAASP")
    ampss_metrics = metric_table(ampss, "AMPSS")
    dbaasp_metrics.to_csv(paths["dbaasp_metrics"])
    ampss_metrics.to_csv(paths["ampss_metrics"])

    tasks = (bootstrap_tasks(dbaasp_metrics, dbaasp, "DBAASP")
             + bootstrap_tasks(ampss_metrics, ampss, "AMPSS"))
    print(f"Starting {len(tasks)} parallel bootstrap tasks across CPU cores...")
    with ProcessPoolExecutor() as executor:
        # executor.map keeps the result order aligned with the task order.
        results = pd.DataFrame(list(executor.map(worker_bootstrap_competitors, tasks)))

    # A p-value of 0 only means no resample crossed over; report the resolution limit.
    results["p_raw"] = results["p_raw"].replace(0, 1 / NUM_BOOTSTRAP)
    reject, p_corrected, _, _ = multipletests(results["p_raw"], alpha=THRESHOLD,
                                              method="holm")
    results["p_corrected"] = p_corrected
    results["is_significant"] = reject
    results.to_csv(paths["p_values"])
    print(f"Wrote metrics and p-values to {OUT}")
    return dbaasp_metrics, ampss_metrics, results


def main():
    OUT.mkdir(exist_ok=True)

    test, inhouse = test_labels(), inhouse_labels()
    dbaasp = {
        "Test": comparison("DBAASP", "test", dbaasp_predictions("test"), test),
        "In-house": comparison("DBAASP", "inhouse", dbaasp_predictions("inhouse"), inhouse),
    }
    ampss = {
        "Test": comparison("ampspeciesspecific", "test", ampss_predictions("test"), test),
        "In-house": comparison("ampspeciesspecific", "inhouse",
                               ampss_predictions("inhouse"), inhouse),
    }
    for competitor, frames in [("DBAASP", dbaasp), ("AMPSpeciesSpecific", ampss)]:
        for name, df in frames.items():
            print(f"{competitor:<20} {name:<9} {len(df):>5} pairs, {df['ID'].nunique():>5} peptides")

    dbaasp_metrics, ampss_metrics, p_values = load_or_compute(dbaasp, ampss)

    lanes = pd.concat([lane_table(dbaasp_metrics, p_values, "DBAASP"),
                       lane_table(ampss_metrics, p_values, "AMPSS")], ignore_index=True)
    comps = {name: composition_table(
                full, {FULL_NAME["AMPSS"]: ampss[name], FULL_NAME["DBAASP"]: dbaasp[name]})
             for name, full in (("Test", test), ("In-house", inhouse))}
    plot_comparison(lanes, comps, OUT / "competitor_comparison")


if __name__ == "__main__":
    main()
