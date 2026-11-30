#!/usr/bin/env python3
"""
Run: python3 /projects/amp/triAMPh/triAMPh/paper/data_figures/plot_data_summary.py
Requires numpy, pandas and matplotlib >= 3.10. Writes transparent PNG/PDF/SVG
files to results/ beside this script.
"""

from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "triamph-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.environ["MPLCONFIGDIR"])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter, ScalarFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "csvs"
OUTPUT = HERE / "results"
SPLITS = ["Train", "Validation", "Test"]
# Same categorical palette and neutral colors as competitor/generate_competitor_figure.py.
COLORS = {"Positive": "#257de0", "Negative": "#f47230"}
MP_COLOR = "#00b894"
INK, MUTED, AXIS = "#191919", "#666666", "#c2c2c2"
ROLES = [
    ("Message passing", "Positive", MP_COLOR),
    ("Supervision", "Positive", COLORS["Positive"]),
    ("Supervision", "Negative", COLORS["Negative"]),
]


def load_data():
    cohorts = {}
    for name, suffix in [("Mined", ""), ("In-house", "_inhouse")]:
        cohorts[name] = pd.concat([
            pd.read_csv(DATA / f"{label.lower()}{suffix}.csv", dtype={"ID": str}).assign(Link=label)
            for label in COLORS
        ], ignore_index=True)
        cohorts[name]["Length"] = cohorts[name].Sequence.str.len()

    parts = []
    for split in SPLITS:
        for role, folder, prefix in [("Message passing", "message_passing_edges", "mp_"),
                                      ("Supervision", "supervision_edges", "")]:
            frame = pd.read_csv(DATA / folder / f"{prefix}{split.lower()}.csv", dtype={"ID": str})
            parts.append(frame.assign(Split=split, Role=role))
    edges = pd.concat(parts, ignore_index=True)

    # Check that the supplied edge files partition the mined data exactly.
    keys = ["ID", "Pathogens", "Link"]
    mined_pairs = set(cohorts["Mined"][keys].itertuples(index=False, name=None))
    edge_pairs = set(edges[keys].itertuples(index=False, name=None))
    if edges.duplicated(["ID", "Pathogens"]).any() or mined_pairs != edge_pairs:
        raise ValueError("Message-passing and supervision files must partition all mined links.")
    if not edges.loc[edges.Role == "Message passing", "Link"].eq("Positive").all():
        raise ValueError("This figure expects positive-only peptide–pathogen message-passing edges.")
    if edges.groupby("ID").Split.nunique().gt(1).any():
        raise ValueError("Peptide IDs overlap between the inductive splits.")
    # Attach the supplied role to each mined link for the length distributions.
    cohorts["Mined"] = cohorts["Mined"].merge(
        edges[keys + ["Role"]], on=keys, how="left", validate="one_to_one")
    return cohorts, edges


def format_axis(ax, labels, show_labels=True):
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.tick_params(axis="y", length=0, pad=4, labelleft=show_labels)
    for tick in ax.get_yticklabels():
        tick.set_fontstyle("italic")
    ax.grid(False)


def plot_lengths(ax, frame, pathogens, limits, categories):
    format_axis(ax, pathogens, show_labels=False)
    spacing = .76 / len(categories)
    for index, (role, label, color) in enumerate(categories):
        subset = frame.loc[frame.Link == label]
        if role:
            subset = subset.loc[subset.Role == role]
        values = [subset.loc[subset.Pathogens == p, "Length"].to_numpy() for p in pathogens]
        offset = (index - (len(categories) - 1) / 2) * spacing
        ax.boxplot(values, positions=np.arange(len(pathogens)) + offset,
                   orientation="horizontal", widths=spacing * .76, manage_ticks=False,
                   patch_artist=True, whis=1.5,
                   boxprops={"facecolor": color, "edgecolor": color, "alpha": .85},
                   medianprops={"color": "white", "linewidth": .65},
                   whiskerprops={"color": color, "linewidth": .65},
                   capprops={"color": color, "linewidth": .65},
                   flierprops={"marker": ".", "markersize": 1, "alpha": .25,
                               "markerfacecolor": color, "markeredgecolor": color})
    ax.set_xscale("log")
    ax.set_xlim(limits)
    ax.set_xticks([1, 5, 10, 20, 50, 100, 300])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()


def main():
    cohorts, edges = load_data()
    order = cohorts["Mined"].groupby("Pathogens").size().sort_values(ascending=False).index.tolist()
    role_counts = edges.groupby(["Pathogens", "Role", "Link"]).size()
    limits = (.85, max(320, max(df.Length.max() for df in cohorts.values()) * 1.1))
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": .6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.major.size": 2.5, "xtick.major.width": .6,
        "figure.facecolor": "none", "axes.facecolor": "none",
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(7.2, 9.2))
    # A–D: matched pathogen rows for link counts and peptide-length distributions.
    for row, (name, frame) in enumerate(cohorts.items()):
        pathogens = [p for p in order if p in set(frame.Pathogens)]
        top, bottom = [(.89, .565), (.455, .30)][row]
        grid = fig.add_gridspec(1, 2, left=.265, right=.985, top=top, bottom=bottom,
                               width_ratios=[1.05, 1], wspace=.30)
        ax = fig.add_subplot(grid[0, 0])
        format_axis(ax, pathogens)
        counts = frame.groupby(["Pathogens", "Link"]).size().unstack(fill_value=0).reindex(pathogens)
        left = np.zeros(len(pathogens))
        categories = ROLES if name == "Mined" else [(None, label, color) for label, color in COLORS.items()]
        for role, label, color in categories:
            values = (np.array([role_counts.get((p, role, label), 0) for p in pathogens])
                      if role else counts[label].to_numpy())
            ax.barh(np.arange(len(pathogens)), values, left=left, height=.64, color=color,
                    edgecolor=color if role else "none", linewidth=.3)
            left += values
        maximum = left.max()
        for y, total in enumerate(left):
            ax.text(total + .025 * maximum, y, f"{int(total):,}", va="center", fontsize=8.5)
        ax.set_xlim(0, maximum * 1.30)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set_xlabel("Peptide–pathogen links" if row else "", labelpad=3)
        ax.set_title(f"{'AC'[row]}  {name} links", loc="left", pad=34)
        ax.text(0, 1.025, f"{len(frame):,} links · {frame.ID.nunique():,} peptides\n{len(pathogens)} pathogens",
                transform=ax.transAxes, fontsize=8.3, color=MUTED, va="bottom", linespacing=1.2)

        ax = fig.add_subplot(grid[0, 1])
        plot_lengths(ax, frame, pathogens, limits, categories)
        ax.set_xlabel("Length (aa; log scale)" if row else "", labelpad=3)
        ax.set_title(f"{'BD'[row]}  {name} lengths", loc="left", pad=34)

    # E: proportions across roles, with exact link counts and all peptide nodes.
    ax = fig.add_axes([.265, .095, .72, .11])
    format_axis(ax, SPLITS)
    node_counts = edges.groupby("Split").ID.nunique()
    ax.set_yticklabels([f"{s}\n{node_counts[s]:,} peptides" for s in SPLITS], fontstyle="normal")
    ax.tick_params(axis="y", pad=5)
    ax.set_title("E  Mined graph allocation", loc="left", pad=14)
    totals = edges.groupby("Split").size().reindex(SPLITS).to_numpy()
    left = np.zeros(len(SPLITS))
    for role, label, color in ROLES:
        values = (edges.loc[(edges.Role == role) & (edges.Link == label)]
                  .groupby("Split").size().reindex(SPLITS, fill_value=0).to_numpy())
        widths = 100 * values / totals
        ax.barh(np.arange(3), widths, left=left, height=.62, color=color,
                edgecolor=color, linewidth=.35)
        for y, start, width, count in zip(np.arange(3), left, widths, values):
            ax.text(start + width / 2, y, f"{count:,}", ha="center", va="center", fontsize=9,
                    color="white" if (role, label) == ("Supervision", "Positive") else INK)
        left += widths
    for y, total in enumerate(totals):
        ax.text(102, y, f"{total:,}", va="center", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 117)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Share of links within split", labelpad=5)
    fig.legend(handles=[Patch(facecolor=COLORS[label], label=label) for label in COLORS] + [
        Patch(facecolor=MP_COLOR, label="Message passing (positive)")
    ], loc="lower center", bbox_to_anchor=(.535, .008), ncols=3,
        frameon=False, fontsize=9, handlelength=1.7, columnspacing=1.3)

    OUTPUT.mkdir(exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        path = OUTPUT / f"paper_data_summary.{extension}"
        fig.savefig(path, dpi=600, transparent=True, facecolor="none", edgecolor="none")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
