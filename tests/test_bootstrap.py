import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import market


class BootstrapTests(unittest.TestCase):
    def test_matches_unbatched_calculation(self):
        x = np.arange(13, dtype=float)
        for stat in (np.mean, np.median):
            rng = np.random.default_rng(42)
            expected = np.percentile(stat(x[rng.integers(0, len(x), size=(251, len(x)))], axis=1), [2.5, 97.5])
            with patch.object(market, "RNG", np.random.default_rng(42)):
                np.testing.assert_allclose(market.bootstrap_ci(x, n=251, stat=stat), expected)

    def test_temporary_batches_are_bounded(self):
        sizes = []
        def stat(values, axis):
            sizes.append(len(values))
            return values.mean(axis=axis)
        market.bootstrap_ci([1, 2, 3], n=251, stat=stat)
        self.assertEqual(sizes, [100, 100, 51])

    def test_invalid_inputs(self):
        for x, n in (([], 10), ([[1]], 10), ([1], 0), ([1], 1.5)):
            with self.assertRaises(ValueError):
                market.bootstrap_ci(x, n=n)


class BootstrapReproducibilityTests(unittest.TestCase):
    def test_seeded_runs_are_independent_of_global_rng(self):
        x = np.arange(20)
        first = market.bootstrap_ci(x, n=151, rng=np.random.default_rng(7))
        market.bootstrap_ci(x, n=17)
        second = market.bootstrap_ci(x, n=151, rng=np.random.default_rng(7))
        self.assertEqual(first, second)

    def test_explicit_generator_does_not_advance_global_rng(self):
        global_rng = np.random.default_rng(42)
        reference = np.random.default_rng(42)
        with patch.object(market, "RNG", global_rng):
            market.bootstrap_ci([1, 2, 3], n=11, rng=np.random.default_rng(1))
        self.assertEqual(global_rng.integers(1000000), reference.integers(1000000))


class BootstrapFiniteInputTests(unittest.TestCase):
    def test_invalid_values_fail_before_sampling(self):
        for values in ([1, np.nan], [1, np.inf], [-np.inf, 2], ["1", "2"], [1 + 2j]):
            generator = Mock()
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "finite real numbers"):
                    market.bootstrap_ci(values, rng=generator)
                generator.integers.assert_not_called()

    def test_finite_negative_values_are_valid(self):
        self.assertEqual(market.bootstrap_ci([-2, -2], n=10), (-2, -2))
