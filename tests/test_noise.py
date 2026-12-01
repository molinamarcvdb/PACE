"""Checks for the exact lattice-noise sampler used by the prototype."""

from fractions import Fraction
import math
import random
import unittest

import torch

from asyncddp.noise import (
    _bernoulli_exp,
    sample_committee_share_sum,
    sample_discrete_gaussian,
    sample_discrete_gaussian_ints,
    sample_gaussian_reference_sum,
)


class DiscreteGaussianSamplerTests(unittest.TestCase):
    def test_exponential_coin_has_correct_probability(self) -> None:
        rng = random.Random(174)
        draws = [_bernoulli_exp(Fraction(1), rng) for _ in range(5000)]
        self.assertAlmostEqual(sum(draws) / len(draws), math.exp(-1), delta=0.025)

    def test_lattice_mass_and_symmetry(self) -> None:
        rng = random.Random(221)
        draws = sample_discrete_gaussian_ints(Fraction(2), 6000, rng=rng)
        normalizer = sum(math.exp(-k * k / 4) for k in range(-20, 21))
        self.assertAlmostEqual(draws.count(0) / len(draws), 1 / normalizer, delta=0.025)
        self.assertAlmostEqual(
            draws.count(1) / len(draws),
            math.exp(-1 / 4) / normalizer,
            delta=0.025,
        )
        self.assertAlmostEqual(draws.count(1), draws.count(-1), delta=150)

    def test_tensor_shape_and_zero_scale(self) -> None:
        tensor = sample_discrete_gaussian(Fraction(0), (2, 3))
        self.assertEqual(tensor.dtype, torch.long)
        self.assertEqual(tuple(tensor.shape), (2, 3))
        self.assertTrue(torch.equal(tensor, torch.zeros((2, 3), dtype=torch.long)))

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            sample_discrete_gaussian_ints(-1.0, 1)
        with self.assertRaises(ValueError):
            sample_discrete_gaussian_ints(float("inf"), 1)
        with self.assertRaises(ValueError):
            sample_discrete_gaussian_ints(1.0, -1)
        with self.assertRaises(ValueError):
            sample_discrete_gaussian(1.0, (-1,))

    def test_committee_share_sum_uses_honest_floor_scale(self) -> None:
        actual = sample_committee_share_sum(
            Fraction(12), (3,), live_privatisers=4, honest_floor=3,
            rng=random.Random(123),
        )
        expected_rng = random.Random(123)
        expected = sum(
            (sample_discrete_gaussian(Fraction(4), (3,), rng=expected_rng)
             for _ in range(4)),
            torch.zeros(3, dtype=torch.long),
        )
        self.assertTrue(torch.equal(actual, expected))
        with self.assertRaises(ValueError):
            sample_committee_share_sum(1, (3,), live_privatisers=2, honest_floor=3)

    def test_gaussian_reference_sum_uses_sum_of_share_variances(self) -> None:
        sample = sample_gaussian_reference_sum(3., 200, (100000,),
            generator=torch.Generator().manual_seed(431))
        expected = torch.randn((100000,), dtype=torch.float64,
            generator=torch.Generator().manual_seed(431)) * math.sqrt(600)
        self.assertTrue(torch.equal(sample, expected))
        self.assertEqual(sample.dtype, torch.float64)
        self.assertAlmostEqual(sample.var().item(), 600, delta=12)
        self.assertAlmostEqual(sample.mean().item(), 0, delta=.3)
        self.assertTrue(torch.equal(sample_gaussian_reference_sum(0., 8, (3,)),
                                    torch.zeros(3, dtype=torch.float64)))
        for scale, count, shape in ((-1., 2, (1,)), (float("inf"), 2, (1,)),
                                     (1., 0, (1,)), (1., True, (1,)), (1., 1, (-1,))):
            with self.assertRaises(ValueError):
                sample_gaussian_reference_sum(scale, count, shape)


if __name__ == "__main__":
    unittest.main()
