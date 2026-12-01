import sys
from pathlib import Path
import unittest
import warnings
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import summary, log_loss_per_match, brier_per_match, rps_per_match


class EmptyMetricsTests(unittest.TestCase):
    def test_empty_summary_fails_without_runtime_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with self.assertRaisesRegex(ValueError, "without any match outcomes"):
                summary(np.empty((0, 3)), np.array([], dtype=int))

    def test_per_match_metrics_preserve_empty_arrays(self):
        for metric in (log_loss_per_match, brier_per_match, rps_per_match):
            with self.subTest(metric=metric.__name__):
                self.assertEqual(metric(np.empty((0, 3)), []).shape, (0,))

    def test_single_match_summary(self):
        result = summary([[1, 0, 0]], [0])
        self.assertEqual(result, {"n": 1, "log_loss": 0, "brier": 0, "rps": 0, "accuracy": 1})
