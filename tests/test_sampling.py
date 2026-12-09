"""CPU checks for the unchanged PS rules and their deferred implementation."""
import unittest

import numpy as np
import torch

from src.constraints.weighted_energy_simplex import TorchWeightedSimplex, weighted_simplex
from src.data.transforms import MaskedStandardizer
from src.models.diffusion import CosineDDPM
from src.samplers.quarter_gain import sample_quarters
from src.samplers.lazy_quarter_gain import sample_lazy_quarters


def inputs():
    rng = torch.Generator().manual_seed(101)
    mask = torch.tensor([[True, True, True, False], [True, False, True, False]])
    x = torch.randn(2, 4, 3, generator=rng)
    norm = MaskedStandardizer.fit(x.numpy(), mask.numpy())
    labels = torch.tensor([0, 3])
    variance = np.linspace(.1, 2., 100).reshape(5, 4, 5)
    project = TorchWeightedSimplex(norm, mask, labels, variance)
    return (lambda x, t, m, c: x*.1, CosineDDPM(100), x,
            torch.randn(100, 2, 4, 3, generator=rng), mask, labels, project)


class SamplerChecks(unittest.TestCase):
    def test_full_and_deferred_outputs_are_bit_identical(self):
        schedules = [[0., 0., 0., 0.], [0., 0., .3, 0.], [.3, 0., 0., .1],
                     [0., 0., .1, .1], [.8]*4]
        for family in ("PS-A", "PS-B", "PS-C"):
            for gains in schedules:
                with self.subTest(family=family, gains=gains):
                    args = (*inputs(), family, gains)
                    full, full_calls = sample_quarters(*args)
                    deferred, calls = sample_lazy_quarters(*args)
                    np.testing.assert_array_equal(full.numpy().view("u8"), deferred.numpy().view("u8"))
                    self.assertEqual(full_calls, 100 if family == "PS-C" else 101)
                    self.assertLessEqual(calls, full_calls)
                    if gains == [0., 0., .3, 0.]:
                        self.assertEqual(calls, 26)
                    if gains == [0.]*4:
                        self.assertEqual(calls, 1)

    def test_zero_gain_returns_terminal_projection(self):
        args = inputs()
        final, count = sample_quarters(*args, "Final", [0.]*4)
        self.assertEqual(count, 1)
        for family in ("PS-A", "PS-B", "PS-C"):
            with self.subTest(family=family):
                output, _ = sample_quarters(*args, family, [0.]*4)
                torch.testing.assert_close(output, final, rtol=0., atol=0.)

    def test_unit_instantaneous_relaxation_matches_hard_projection(self):
        args = inputs()
        hard, hard_calls = sample_quarters(*args, "PD", [0.]*4)
        instantaneous, calls = sample_quarters(*args, "PS-C", [1.]*4)
        torch.testing.assert_close(instantaneous, hard, rtol=1e-6, atol=2e-7)
        self.assertEqual(calls, hard_calls)

    def test_weighted_simplex_has_the_known_kkt_solution(self):
        q = torch.tensor([[.8, .7, -.1, 999.]], dtype=torch.float64)
        v = torch.tensor([[1., 2., 1., 1.]], dtype=torch.float64)
        mask = torch.tensor([[True, True, True, False]])
        u = weighted_simplex(q, v, mask)
        expected = torch.tensor([[.8-1/6, .7-2/6, 0., 0.]], dtype=torch.float64)
        torch.testing.assert_close(u, expected, rtol=0., atol=2e-16)
        self.assertAlmostEqual(float(u.sum()), 1., places=14)
        self.assertTrue(bool((u >= 0).all()))


if __name__ == "__main__":
    unittest.main()
