"""Scientific checks on synthetic clouds only; no JetNet files are opened."""
import inspect
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from jetnet import evaluation

from analysis import metrics as h
from analysis.contrasts import paired_gains
from analysis.coverage import calibrate
from analysis.ranks import ranked_fractions, summarize as summarize_ranks


def clouds():
    x = np.zeros((8, 5, 3))
    mask = np.zeros((8, 5), bool)
    for i in range(8):
        x[i, 0] = [-.1 - i*.01, -.2, .4]
        x[i, 1] = [.12, .23 + i*.01, .6]
        x[i, 2] = [.5, .1, 0.]  # Occupied slots with zero energy remain active.
        mask[i, :3] = True
    return x, mask


def scale():
    directions = np.random.default_rng(201).normal(size=(64, 6))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return dict(center=np.zeros(6), scale=np.ones(6), radius=.1, directions=directions)


class Sequential:
    def choice(self, n, size):
        assert n == size
        return np.arange(n)


class MetricChecks(unittest.TestCase):
    def test_mass_against_two_particle_identity(self):
        x, m = clouds()
        p = h.feature_pack(x, m)
        expected = np.sqrt(2*x[:, 0, 2]*x[:, 1, 2]*(np.cosh(x[:, 0, 0]-x[:, 1, 0])-np.cos(x[:, 0, 1]-x[:, 1, 1])))
        np.testing.assert_allclose(p["mass"], expected, rtol=2e-14)

    def test_padding_nonfinite_values_do_not_contaminate_features(self):
        x, m = clouds()
        clean = h.feature_pack(x, m)
        x[~m] = [np.nan, np.inf, -10.]
        padded = h.feature_pack(x, m)
        for k in ["mass", "energy", "shape", "efp"]:
            np.testing.assert_array_equal(clean[k], padded[k])

    def test_permuting_constituents_keeps_observables_and_metrics(self):
        x, m = clouds()
        a = h.feature_pack(x, m)
        perm = [4, 2, 0, 3, 1]
        b = h.feature_pack(x[:, perm], m[:, perm])
        scores = h.measure(a, b, scale())
        for k in ["D", "W1_M", "W1_P", "W1_EFP"]:
            self.assertLess(abs(scores[k]), 1e-14)

    def test_full_sample_statistics_match_official_jetnet_with_same_rows(self):
        x, m = clouds()
        y = x.copy()
        y[..., 0] += .03*m
        y[..., 2] *= .97
        ours = h.measure(h.feature_pack(x, m), h.feature_pack(y, m), scale())
        module = inspect.getmodule(evaluation.w1m)
        with patch.object(module, "rng", Sequential()), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mass = evaluation.w1m(x, y, num_eval_samples=8, num_batches=1)[0]
            particle = evaluation.w1p(x, y, mask1=m, mask2=m, exclude_zeros=False, num_eval_samples=8, num_batches=1)[0].mean()
            efp = evaluation.w1efp(x, y, efpset_args=h.EFP_ARGS, efp_jobs=1, num_eval_samples=8, num_batches=1)[0].mean()
        np.testing.assert_allclose([ours["W1_M"], ours["W1_P"], ours["W1_EFP"]], [mass, particle, efp], rtol=1e-13, atol=1e-15)

    def test_mask_active_zero_energy_constituents_contribute_particle_score(self):
        x, m = clouds()
        y = x.copy()
        y[:, 2, 0] += .3
        scores = h.measure(h.feature_pack(x, m), h.feature_pack(y, m), scale())
        self.assertAlmostEqual(scores["W1_ETA"], .1, places=14)
        self.assertAlmostEqual(scores["W1_P"], .1/3, places=14)
        self.assertEqual(scores["W1_M"], 0.)

    def test_insufficient_reference_is_not_filled(self):
        x, m = clouds()
        a = h.feature_pack(x, m)
        b = h.subset(a, np.arange(len(x)) < 1)
        self.assertTrue(all(v is None for v in h.measure(a, b, scale()).values()))

    def test_unequal_sample_sizes_have_exact_empirical_w1(self):
        directions = np.eye(2)
        a = np.array([[0., 0.], [2., 4.]])
        b = np.array([[1., 1.], [1., 2.], [3., 3.]])
        expected = (h.wasserstein_distance(a[:, 0], b[:, 0]) + h.wasserstein_distance(a[:, 1], b[:, 1]))/2
        self.assertAlmostEqual(h.sliced_w1(a, b, directions), expected, places=14)


class CoverageChecks(unittest.TestCase):
    def setUp(self):
        self.train = dict(shape=np.zeros((20, 6)), labels=np.repeat(np.arange(5), 4), ids=np.arange(20))
        self.ref = dict(shape=np.tile([[0.]*6, [10.]*6], (5, 1)), labels=np.repeat(np.arange(5), 2), ids=np.arange(100, 110))
        self.geometry = {c:dict(center=np.zeros(6), scale=np.ones(6), radius=.1) for c in range(5)}

    def test_radius_coverage_counts_reference_jets(self):
        rows, summary = calibrate(self.train, self.ref, self.geometry, n=3, replicates=4)
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(row["coverage"] == .5 for row in rows))
        self.assertEqual(summary["summaries"][-1]["mean"], .5)

    def test_no_replacement_requires_enough_distinct_candidates(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            calibrate(self.train, self.ref, self.geometry, n=5, replicates=1)

    def test_native_id_overlap_is_rejected(self):
        self.ref["ids"][0] = self.train["ids"][0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            calibrate(self.train, self.ref, self.geometry, n=3, replicates=1)


class PairedGainChecks(unittest.TestCase):
    def rows(self):
        rows = []
        for fit, candidate in [(1, [.5, 1., 4., 8., 16.]), (2, [.5, 1., 2., 4., 8.])]:
            for cl, a, b in zip(h.CLASSES, candidate, [1., 2., 4., 8., 16.]):
                rows.extend([dict(target="e100", seed=fit, jet_class=cl, arm="PSA", sw1=a),
                             dict(target="e100", seed=fit, jet_class=cl, arm="PD", sw1=b)])
        return rows

    def test_global_gain_averages_classes_before_ratios(self):
        result = paired_gains(self.rows(), "PSA", "PD")
        summary = result["summaries"][0]
        expected = (100 * (1 - 29.5/31) + 50) / 2
        self.assertAlmostEqual(summary["mean_gain_percent"], expected)
        self.assertNotAlmostEqual(summary["mean_gain_percent"], 35.)  # Mean of class-specific gains.
        self.assertEqual(summary["class_fit_wins"], 7)
        self.assertEqual(result["candidate"], "PS-A")

    def test_missing_class_cannot_change_equal_class_weights(self):
        with self.assertRaisesRegex(ValueError, "Missing matched"):
            paired_gains(self.rows()[2:], "PSA", "PD")

    def test_duplicate_cell_cannot_change_fit_weights(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_gains(rows + rows[:1], "PSA", "PD")


class RankChecks(unittest.TestCase):
    def test_rank_profiles_use_energy_and_mask_and_are_permutation_invariant(self):
        x = np.zeros((1, 6, 3))
        x[0, :5, 0] = [.8, 0., -.4, .2, 0.]
        amounts = np.array([.2, .4, .1, .3, 0.])
        x[0, :5, 2] = amounts / np.cosh(x[0, :5, 0])
        x[0, 5] = [0., 0., 100.]  # Inactive energy is excluded by the supplied mask.
        mask = np.array([[True, True, True, True, True, False]])
        expected = np.array([[.4, .7, .9, 1., 1., 1.]])
        profile = ranked_fractions(x, mask, np.ones(1))
        np.testing.assert_allclose(profile, expected, rtol=0., atol=2e-16)
        order = [5, 2, 4, 0, 3, 1]
        np.testing.assert_array_equal(profile, ranked_fractions(x[:, order], mask[:, order], np.ones(1)))

    def test_equal_class_rank_average_does_not_weight_more_populous_classes(self):
        labels = np.array([0]*10 + [1, 2, 3, 4])
        x = np.zeros((len(labels), 30, 3))
        x[:10, 0, 2] = 1.
        x[10:, :2, 2] = .5
        mask = np.zeros(x.shape[:2], bool)
        mask[:, :2] = True
        summary = summarize_ranks(x, mask, labels, target=1.)
        self.assertAlmostEqual(summary["equal_class_mean"][0], .6)
        self.assertAlmostEqual(summary["equal_class_mean"][-1], 1.)


if __name__ == "__main__":
    unittest.main()
