"""Numerical checks for the standalone figure generator; no output files required."""
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn import metrics
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_figures as analysis
statistics = analysis



class WeightedMetricTests(unittest.TestCase):
    def test_integer_weights_match_expanded_sklearn_observations(self):
        # Ties span both classes and include the decision threshold. Zero-weight
        # rows must not contribute even though they remain in the score ordering.
        y = np.array([0, 1, 0, 1, 0, 1, 1, 0])
        score = np.array([0.2, 0.2, 0.5, 0.5, 0.8, 0.8, 0.1, 0.9])
        weights = np.array([[1, 1, 1, 1, 1, 1, 1, 1],
                            [3, 0, 2, 4, 0, 1, 2, 1],
                            [0, 3, 0, 1, 2, 2, 0, 4]])
        for threshold in (0.5, 0.75):
            calculated = {**analysis.weighted_metrics(y, score, weights, threshold),
                          **analysis.loss_metrics(y, score, weights)}
            for draw, w in enumerate(weights):
                idx = np.repeat(np.arange(len(y)), w)
                labels, scores = y[idx], score[idx]
                predicted = scores > threshold
                expected = {
                    "auroc": metrics.roc_auc_score(labels, scores),
                    "observed_positive_rate": labels.mean(),
                    "predicted_positive_rate": predicted.mean(),
                    "brier": metrics.brier_score_loss(labels, scores),
                    "log_loss": metrics.log_loss(labels, scores),
                }
                for name, value in expected.items():
                    with self.subTest(threshold=threshold, draw=draw, metric=name):
                        self.assertAlmostEqual(calculated[name][draw], value, places=13)

    def test_missing_class_does_not_create_a_discrimination_estimate(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.7, 0.4, 0.9])
        result = analysis.weighted_metrics(
            y, scores, np.array([[2, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 0]]), 0.5)
        self.assertTrue(np.isnan(result["auroc"]).all())
        result.update(analysis.loss_metrics(y, scores, np.array([[2, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 0]])))
        self.assertTrue(np.isfinite(result["brier"][:2]).all())
        self.assertTrue(np.isnan(result["brier"][2]))


class HeatmapMetricTests(unittest.TestCase):
    def test_exact_threshold_is_negative_in_rates_and_classification_metrics(self):
        frame = pd.DataFrame({"species": ["alpha"] * 3, "y": [0, 0, 1],
                              "score": [np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1)]})
        rates = analysis.weighted_metrics(
            frame.y.to_numpy(), frame.score.to_numpy(), np.ones((1, 3)), 0.5)
        self.assertAlmostEqual(rates["predicted_positive_rate"][0], 1 / 3)
        row = analysis.heatmap_metric_table({"Test": frame}, 0.5).iloc[0]
        for metric in ("accuracy", "precision", "recall", "f1", "mcc"):
            with self.subTest(metric=metric):
                self.assertEqual(row[metric], 1)

    def test_single_positive_class_f1_and_threshold_independent_ranking_scores(self):
        frame = pd.DataFrame({"species": ["alpha"] * 4, "y": [1, 1, 0, 0],
                              "score": [0.9, 0.8, 0.7, 0.1]})
        for threshold, precision, recall, f1 in ((0.5, 2 / 3, 1, 0.8), (0.85, 1, 0.5, 2 / 3)):
            row = analysis.heatmap_metric_table({"Test": frame}, threshold).iloc[0]
            self.assertAlmostEqual(row.accuracy, 0.75)
            self.assertAlmostEqual(row.precision, precision)
            self.assertAlmostEqual(row.recall, recall)
            self.assertAlmostEqual(row.f1, f1)
            self.assertAlmostEqual(row.mcc, 1 / np.sqrt(3))
            self.assertEqual(row.auroc, 1)
            self.assertEqual(row.average_precision, 1)

    def test_tied_scores_retain_distinct_auroc_and_average_precision(self):
        frame = pd.DataFrame({"species": ["alpha"] * 4, "y": [1, 0, 1, 0],
                              "score": [0.9, 0.9, 0.2, 0.1]})
        row = analysis.heatmap_metric_table({"Test": frame}, 0.5).iloc[0]
        for metric in ("accuracy", "precision", "recall", "f1"):
            self.assertAlmostEqual(row[metric], 0.5)
        self.assertAlmostEqual(row.mcc, 0)
        self.assertAlmostEqual(row.auroc, 0.625)
        self.assertAlmostEqual(row.average_precision, 7 / 12)


class ClusterBootstrapTests(unittest.TestCase):
    def test_shared_peptides_keep_one_weight_and_strata_keep_size(self):
        evaluations = {
            "Test": pd.DataFrame({"ID": ["a", "b", "shared1", "shared1", "shared2"]}),
            "In-house": pd.DataFrame({"ID": ["c", "d", "shared1", "shared2"]}),
        }
        ids, strata, codes = analysis.cluster_structure(evaluations)
        self.assertEqual(len(ids), 6)
        self.assertEqual(sorted(map(len, strata)), [2, 2, 2])
        weights = analysis.draw_cluster_weights(np.random.default_rng(19), 64, len(ids), strata)
        for stratum in strata:
            np.testing.assert_array_equal(weights[:, stratum].sum(axis=1), np.full(64, len(stratum)))
        rows = {name: weights[:, code] for name, code in codes.items()}
        for dataset, position in (("Test", 3), ("In-house", 2)):
            np.testing.assert_array_equal(rows["Test"][:, 2], rows[dataset][:, position])
        np.testing.assert_array_equal(rows["Test"][:, 4], rows["In-house"][:, 3])

    def test_pooled_losses_and_species_rates_match_expanded_cluster_resamples(self):
        frame = pd.DataFrame({
            "ID": np.repeat(["a", "b", "c", "d"], 2), "species": ["alpha", "beta"] * 4,
            "y": [0, 1, 1, 0, 1, 1, 0, 0], "score": [0.2, 0.7, 0.8, 0.4, 0.6, 0.8, 0.3, 0.2],
        })
        evaluations = {"Test": frame, "In-house": frame.copy()}
        learning = pd.DataFrame({
            "stage": ["train", "train", "validation", "validation"],
            "species": ["alpha", "beta", "alpha", "beta"], "positive_rate": [0.4, 0.6, 0.3, 0.7],
        })
        cluster_weights = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [0, 2, 1, 1]])
        with patch.object(analysis, "draw_cluster_weights", return_value=cluster_weights):
            _, draws, _, losses, _ = analysis.calculate_bootstraps(evaluations, learning, 3, 11, 0.5)
        for draw, weights in enumerate(cluster_weights):
            idx = np.repeat(np.arange(len(frame)), np.repeat(weights, 2))
            expanded = frame.iloc[idx]
            for model, prior in (("Ensemble", None), ("Training frequency", {"alpha": 0.4, "beta": 0.6}),
                                 ("Validation frequency", {"alpha": 0.3, "beta": 0.7})):
                score = expanded.score if prior is None else expanded.species.map(prior)
                for metric, scorer in (("brier", metrics.brier_score_loss), ("log_loss", metrics.log_loss)):
                    self.assertAlmostEqual(losses[("Test", model)][metric][draw], scorer(expanded.y, score), places=13)
                    np.testing.assert_array_equal(losses[("Test", model)][metric], losses[("In-house", model)][metric])
            for species, sub in expanded.groupby("species"):
                self.assertAlmostEqual(draws[("Test", species)]["observed_positive_rate"][draw], sub.y.mean())
                self.assertAlmostEqual(draws[("Test", species)]["predicted_positive_rate"][draw], (sub.score > .5).mean())
                for metric in analysis.METRICS:
                    np.testing.assert_array_equal(draws[("Test", species)][metric], draws[("In-house", species)][metric])


class InputTests(unittest.TestCase):
    def test_audited_prediction_order_and_cluster_membership(self):
        evaluations, learning, _ = analysis.load_inputs(analysis.DATA)
        test, inhouse = evaluations["Test"], evaluations["In-house"]
        self.assertEqual((len(test), test.species.nunique()), (6171, 18))
        self.assertEqual((len(inhouse), inhouse.species.nunique()), (3076, 7))
        self.assertEqual(test.species.iloc[:2].tolist(), ["Escherichia coli", "Staphylococcus epidermidis"])
        self.assertTrue(inhouse.y.iloc[:1354].eq(1).all())
        self.assertTrue(inhouse.y.iloc[1354:].eq(0).all())
        self.assertEqual(len(set(test.ID) & set(inhouse.ID)), 20)
        self.assertEqual(set(learning.stage), {"train", "validation"})



class IntervalTests(unittest.TestCase):
    def test_simultaneous_band_on_perfectly_correlated_coordinates(self):
        # Both coordinates attain their maximum deviation on every draw; the
        # simultaneous envelope must equal those deviations, despite unequal SDs.
        estimates = np.array([0.4, -0.2])
        deviations = np.array([[-0.1, -0.2], [0.1, 0.2], [-0.1, -0.2], [0.1, 0.2]])
        low, high, critical = analysis.simultaneous_intervals(estimates, estimates + deviations)
        self.assertEqual(low.shape, (2,))
        self.assertEqual(high.shape, (2,))
        np.testing.assert_allclose(low, [0.3, -0.4], atol=1e-14)
        np.testing.assert_allclose(high, [0.5, 0.0], atol=1e-14)
        self.assertAlmostEqual(critical, np.sqrt(3) / 2, places=13)

    def test_simultaneous_band_rejects_wrong_shape_or_degenerate_coordinates(self):
        with self.assertRaises(ValueError):
            analysis.simultaneous_intervals([0, 0], np.zeros((4, 3)))
        with self.assertRaises(ValueError):
            analysis.simultaneous_intervals([0, 0], np.zeros(4))
        with self.assertRaises(ValueError):
            analysis.simultaneous_intervals([0, 0], np.zeros((4, 2)))

    def test_interval_suppresses_more_than_one_percent_invalid_draws(self):
        values = np.arange(100, dtype=float)
        values[:2] = np.nan
        self.assertTrue(np.isnan(analysis.interval(values)).all())
        values[1] = 1
        np.testing.assert_allclose(analysis.interval(values), np.quantile(np.arange(1, 100), [0.025, 0.975]))
        self.assertTrue(np.isnan(analysis.interval(np.full(100, np.nan))).all())


class PermutationTests(unittest.TestCase):
    def test_three_species_perfect_rank_correlation_has_two_sided_p_one_third(self):
        for y in ([1, 2, 3], [3, 2, 1]):
            result = statistics.spearman_permutation([1, 2, 3], y)
            self.assertAlmostEqual(abs(result["spearman_rho"]), 1)
            self.assertEqual(result["permutation_method"], "exact")
            self.assertEqual(result["n_permutations"], 6)
            self.assertEqual(result["extreme_permutations"], 2)
            self.assertAlmostEqual(result["p_permutation"], 1 / 3)

    def test_tied_ranks_match_independent_scipy_enumeration(self):
        x = np.array([1, 1, 2, 3])
        y = np.array([3, 1, 1, 2])
        observed = spearmanr(x, y).statistic
        distribution = [spearmanr(x, y[list(order)]).statistic
                        for order in itertools.permutations(range(len(y)))]
        expected = np.mean(np.abs(distribution) >= abs(observed) - 1e-12)
        result = statistics.spearman_permutation(x, y)
        self.assertAlmostEqual(result["spearman_rho"], observed, places=14)
        self.assertAlmostEqual(result["p_permutation"], expected, places=14)

    def test_undefined_correlations_are_rejected(self):
        for x, y in (([1, 1, 1], [1, 2, 3]), ([1, 2, 3], [1, 1, 1]),
                     ([1, 2, 3], [1, np.nan, 3]), ([1, 2], [2, 1])):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                statistics.spearman_permutation(x, y)

    def test_monte_carlo_is_reproducible_and_uses_positive_plus_one_estimate(self):
        x, y = np.arange(9), np.arange(9)
        first = statistics.spearman_permutation(x, y, n_permutations=999, seed=713)
        second = statistics.spearman_permutation(x, y, n_permutations=999, seed=713)
        self.assertEqual(first, second)
        self.assertEqual(first["permutation_method"], "Monte Carlo")
        self.assertEqual(first["n_permutations"], 999)
        self.assertEqual(first["p_permutation"], (first["extreme_permutations"] + 1) / 1000)
        self.assertGreaterEqual(first["p_permutation"], 0.001)

    def test_current_inhouse_exact_probabilities(self):
        evaluations, learning, _ = statistics.load_inputs(statistics.DATA)
        rows = []
        for species, sub in evaluations["In-house"].groupby("species", sort=True):
            metrics = statistics.weighted_metrics(sub.y, sub.score, np.ones((1, len(sub))), 0.5)
            row = {"species": species, **{m: float(v[0]) for m, v in metrics.items()}}
            for stage in ("train", "validation"):
                prior = learning.loc[learning.stage.eq(stage) & learning.species.eq(species)].iloc[0]
                row[f"{stage}_n"], row[f"{stage}_positive_rate"] = prior.n, prior.positive_rate
            rows.append(row)
        frame = pd.DataFrame(rows)
        cases = [
            ("train_n", "auroc", 4232 / 5040),
            ("validation_n", "auroc", 2240 / 5040),
            ("train_positive_rate", "predicted_positive_rate", 120 / 5040),
            ("validation_positive_rate", "predicted_positive_rate", 172 / 5040),
        ]
        self.assertEqual(len(frame), 7)
        for predictor, outcome, p_value in cases:
            with self.subTest(predictor=predictor, outcome=outcome):
                result = statistics.spearman_permutation(frame[predictor], frame[outcome])
                self.assertEqual(result["n_permutations"], 5040)
                self.assertAlmostEqual(result["p_permutation"], p_value, places=13)


class HolmTests(unittest.TestCase):
    def test_adjustment_preserves_original_order_and_step_down_monotonicity(self):
        np.testing.assert_allclose(statistics.holm_adjust([0.04, 0.01, 0.03, 0.2]),
                                   [0.09, 0.04, 0.09, 0.2])
        np.testing.assert_allclose(statistics.holm_adjust([0.02, 0.02, 0.6]), [0.06, 0.06, 0.6])
        np.testing.assert_allclose(statistics.holm_adjust([0.8, 0.9, 1.0]), [1, 1, 1])
        for values in ([0.1, np.nan], [-0.1, 0.2], [0.1, 1.1]):
            with self.assertRaises(ValueError):
                statistics.holm_adjust(values)


class RegressionBandTests(unittest.TestCase):
    def test_exact_log_linear_relationship_retains_original_count_axis(self):
        x = np.array([1, 2, 4, 8, 16, 32, 64], dtype=float)
        y = 0.2 + 0.1 * np.log2(x)
        samples = np.random.default_rng(24).integers(0, len(x), size=(1000, len(x)))
        band = statistics.regression_band(x, y, samples, log_x=True, grid_size=17)
        np.testing.assert_allclose(band.x, np.geomspace(x.min(), x.max(), 17))
        expected = 0.2 + 0.1 * np.log2(band.x)
        for column in ("fitted", "ci_low", "ci_high"):
            np.testing.assert_allclose(band[column], expected, atol=1e-13)
        np.testing.assert_allclose(band.slope, 0.1, atol=1e-13)
        np.testing.assert_allclose(band.intercept, 0.2, atol=1e-13)
        self.assertTrue(band.x_transform.eq("log2").all())

    def test_mean_fit_interval_matches_independent_bootstrap_refits(self):
        x = np.array([0.1, 0.2, 0.4, 0.8])
        y = np.array([0.15, 0.1, 0.7, 0.6])
        samples = np.array([[0, 1, 2, 3], [0, 0, 1, 3], [1, 1, 2, 3],
                            [0, 1, 2, 2], [0, 2, 3, 3], [1, 2, 2, 3]])
        band = statistics.regression_band(x, y, samples, grid_size=13)
        grid = np.linspace(x.min(), x.max(), 13)
        fitted = np.polyval(np.polyfit(x, y, 1), grid)
        replicate_fits = np.array([np.polyval(np.polyfit(x[draw], y[draw], 1), grid)
                                   for draw in samples])
        expected_low, expected_high = np.quantile(replicate_fits, [0.025, 0.975], axis=0)
        np.testing.assert_allclose(band.fitted, fitted, atol=1e-13)
        np.testing.assert_allclose(band.ci_low, expected_low, atol=1e-13)
        np.testing.assert_allclose(band.ci_high, expected_high, atol=1e-13)
        self.assertTrue(band.valid_bootstrap_draws.eq(len(samples)).all())

    def test_degenerate_draws_are_flagged_and_not_replaced_by_zero_slopes(self):
        x, y = np.array([1, 2, 3]), np.array([2, 4, 6])
        samples = np.tile(np.arange(3), (100, 1))
        samples[0] = 0
        band = statistics.regression_band(x, y, samples)
        self.assertTrue(band.valid_bootstrap_draws.eq(99).all())
        np.testing.assert_allclose(band.ci_low, 2 * band.x)
        np.testing.assert_allclose(band.ci_high, 2 * band.x)
        samples[1] = 0
        with self.assertRaises(ValueError):
            statistics.regression_band(x, y, samples)
        with self.assertRaises(ValueError):
            statistics.regression_band([0, 1, 2], y, samples, log_x=True)
        with self.assertRaises(ValueError):
            statistics.regression_band([1, 1, 1], y, samples)


if __name__ == "__main__":
    unittest.main()
