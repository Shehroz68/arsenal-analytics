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


class EloChronologyTests(unittest.TestCase):
    def test_out_of_order_and_invalid_dates_rejected(self):
        for dates in (["2020-02-01", "2020-01-01"], ["bad", "2020-01-01"], [None, "2020-01-01"]):
            with self.subTest(dates=dates):
                with self.assertRaisesRegex(ValueError, "chronological order"):
                    elo.run_elo(pd.DataFrame({"date": dates}))

    def test_equal_dates_preserve_input_order(self):
        matches = pd.DataFrame({"date": ["2020-01-01"] * 2, "season": ["1920"] * 2,
                                "hometeam": ["A", "C"], "awayteam": ["B", "D"],
                                "fthg": [1, 0], "ftag": [0, 0]})
        expected = elo.run_elo(matches.drop(columns="date"))
        pd.testing.assert_frame_equal(elo.run_elo(matches), expected)
