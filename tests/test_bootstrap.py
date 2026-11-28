import sys
from pathlib import Path
import unittest
from unittest.mock import patch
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
