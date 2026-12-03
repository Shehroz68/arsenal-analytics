import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import elo


class EloCoverageTests(unittest.TestCase):
    def test_tuning_without_training_seasons_fails_before_grid_search(self):
        for seasons in ([], ["0001"], ["0506", "0607"]):
            with self.subTest(seasons=seasons):
                with patch.object(elo, "run_elo") as run:
                    with self.assertRaisesRegex(ValueError, "Elo tuning requires"):
                        elo.tune(pd.DataFrame({"season": seasons}))
                    run.assert_not_called()

    def test_scoring_uncovered_seasons_raises_clear_error(self):
        with self.assertRaisesRegex(ValueError, "No matches available"):
            elo.score(pd.DataFrame({"season": ["0001"]}), pd.DataFrame(), ["0102"])

    def test_valid_score_unchanged(self):
        matches = pd.DataFrame({"season": ["0102", "0102"], "fthg": [1, 0], "ftag": [0, 0]})
        ratings = pd.DataFrame({"elo_exp_home": [0.75, 0.5]})
        self.assertAlmostEqual(elo.score(matches, ratings, ["0102"]), 0.03125)
