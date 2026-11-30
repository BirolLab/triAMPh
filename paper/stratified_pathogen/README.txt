PAPER FIGURES: SPECIES REPRESENTATION AND LABEL FREQUENCIES

Run from this directory:
    python generate_figures.py

The script is standalone and imports no other project modules. It reads the
original prediction arrays and CSV inputs directly. The default data location
is ../../data relative to the script; the default output is beside the script.
It can be copied elsewhere and run with explicit paths:
    python generate_figures.py --data-dir /path/to/data --output-dir /path/to/output

Dependencies: numpy, pandas, scipy, matplotlib, scikit-learn. Defaults: 5,000 bootstrap draws,
199,999 Monte Carlo permutations, seed 20261129, decision threshold 0.5.
Options: --bootstrap, --permutations, --seed, --threshold. Small matrix products
default to one BLAS thread unless the caller supplies a thread setting.

OUTPUTS
species_performance_multipanel.{png,pdf,svg}
    A: AUROC versus supervised training counts.
    B: predicted positive proportions versus training positive-label fractions.
    C: observed/predicted positive-rate shifts, in-house minus mined test.
    A compact numbered species key identifies the scatter points.
species_performance_supplementary.{png,pdf,svg}
    A: per-species performance heatmap for both evaluation datasets; its numbered
       species rows identify the scatter points and match the main figure's key.
    B-C: corresponding validation-count and label-fraction plots.
    D: pooled Brier scores and log losses for the ensemble and two predictors
       assigning each pair its species' training or validation positive fraction.
       The two metrics appear side by side on separate horizontal scales.
figure_caption.txt and supplementary_figure_caption.txt provide concise,
self-contained manuscript legends, with each panel's methods in its own
paragraph. Detailed procedures are documented below.
Scientific species names are italicized in both figures; their numbers stay upright.

All intermediate files are saved inside intermediates/:
    species_metrics.csv: AUROCs, simultaneous bounds, observed/predicted rates,
        and training/validation counts and positive-label fractions.
    heatmap_metrics.csv: accuracy, precision, recall, one positive-class F1,
        MCC, AUROC and average precision for each species/dataset, plus the
        species-number mapping. Contains only observed species/dataset pairs.
    correlation_tests.csv: the eight plotted correlations, raw permutation
        p-values needed for adjustment, and Holm-adjusted p-values.
    regression_bands.csv: fitted lines and the displayed confidence bands.
    rate_shifts.csv: the fourteen plotted rate differences and simultaneous bounds.
    baseline_metrics.csv: six pooled predictor/dataset loss estimates and bounds.
    run_manifest.json: settings, input hashes, validation checks, package versions,
        bootstrap structure, and correction families and critical values.
Rates and AUROCs use fractions in the tables and percentages in the figures.
Log loss uses natural-log units. Positive rate shifts mean higher in-house rates.
Heatmap metrics use their original scales in the table. All cells display values
on a percentage scale, with percent signs omitted. MCC spans -100% to 100%; the
other metrics span 0% to 100%. The shared color scale runs from -100% (orange),
through 0% (white), to 100% (blue). Absent species have gray cells with dashes,
not zero scores.

STATISTICAL METHODS
All results describe the fixed xgboost+mlp+han ensemble. Models and learning-stage
counts/frequencies are held fixed. A prediction is positive when its score is
greater than the selected threshold. Scores equal to the threshold are negative.
AUROC uses continuous scores and handles ties.
The heatmap contains point estimates only. Accuracy, precision, recall, F1 and
MCC use thresholded predictions; AUROC and average precision use continuous
scores. F1 is the positive-class binary F1 score for each named species; no
across-species macro F1 is calculated. Precision/recall/F1 use zero_division=0.
These seven metrics follow the competitor figure's metric set, consolidating
its two F1 summaries into the single F1 relevant to a species-level cell.

Peptide IDs are resampled jointly in test-only, in-house-only, and shared-ID
strata. Stratum sizes are fixed; all rows of a peptide share its multiplicity,
including across datasets. The sequence/ID mapping and prediction-array order
are validated before calculation. Bootstrap batches have size 200; together
with the seed, this preserves the original random draws. Intervals quantify
evaluation-sample uncertainty, conditional on the fitted model and named species.
Related sequences with distinct IDs are not grouped into sequence families.
The full in-house cohort includes some peptides seen for other species in the
mined data. Results are not a retraining or causal-independence experiment.

The 25 species/dataset AUROCs form one simultaneous 95% interval family. The
14 observed/predicted rate shifts form a separate family. For each family,
compute the 95th percentile c of the maximum absolute bootstrap deviation from
the point estimate, standardized by each coordinate's bootstrap standard
deviation. Bounds are estimate +/- c times that standard deviation. Intersect
AUROC bounds with [0, 1] and shift bounds with [-1, 1]. These are approximate
simultaneous intervals; repeating the AUROCs in the supplementary figure does
not add comparisons. Pooled loss intervals are pointwise 95% bootstrap
percentiles. Undefined draws remain NaN; at least 99% must be finite for each
estimate, and at least 99% jointly finite for a simultaneous family.

Regression lines are unweighted species-level OLS fits, using log2(count) in
main A/supplementary B and the learning positive-label fraction in main B/
supplementary C. Shading is a
pointwise 95% confidence band for the fitted mean (2.5th–97.5th percentiles), resampling species pairs
while holding estimated species outcomes fixed. This is separate from peptide
resampling and assumes exchangeable species. It is not a prediction interval.

Correlation annotations are Spearman rho and two-sided permutation p-values,
Holm-adjusted together across all eight main/supplementary correlations. The
figures label adjusted values simply p. Tests enumerate all 7! permutations for
the seven in-house species; mined-test tests use 199,999 random permutations
and the (extreme + 1)/(permutations + 1) estimator. Outcomes are permuted across
species within each dataset with predictors held fixed. Ties receive average
ranks; a permutation is extreme when its absolute rho is at least the observed
absolute rho. The exact p-value is the extreme count divided by 5,040. For Holm
adjustment, order the eight raw p-values, multiply by 8, 7, ..., 1, take the
running maximum, cap at 1, and restore the original order. The annotated p-values
test rank associations, not fitted regression slopes. Pointwise loss intervals
are the 2.5th–97.5th bootstrap percentiles and do not test predictor differences.
These exploratory tests condition on estimated outcomes and assume exchangeable
species. The separate correction families do not provide study-wide coverage
across every result; a nonsignificant trend does not establish its absence.

VERIFICATION
    python -B -m unittest discover -s tests -v
Tests include independent numerical comparisons and known-value metric cases.
They read inputs without producing figure or analysis files.
