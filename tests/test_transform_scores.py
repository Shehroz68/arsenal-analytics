import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import transform


class TransformScoreTests(unittest.TestCase):
    def test_invalid_scores_removed_after_numeric_conversion(self):
        frame = pd.DataFrame({"date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
                              "hometeam": ["A"] * 4, "awayteam": ["B"] * 4,
                              "fthg": ["2", "bad", "1", None], "ftag": ["0", "1", "bad", "0"]})
        # An incomplete duplicate arriving first must not hide the valid result.
        incomplete = frame.iloc[[0]].copy()
        incomplete["fthg"] = "bad"
        frame = pd.concat([incomplete, frame], ignore_index=True)
        frame["b365h"] = float("inf")
        frame["b365d"] = "3.4"
        frame["b365a"] = float("-inf")
        for index, score in enumerate((-1, 1.5, float("inf"))):
            invalid = frame.iloc[[1]].copy()
            invalid["date"] = f"2020-02-{index + 1:02d}"
            invalid["fthg"] = score
            frame = pd.concat([frame, invalid], ignore_index=True)
        report = pd.DataFrame(columns=["season", "position", "pts", "gf", "ga", "goals_per_sot"])
        saved = []
        def save(data, *args, **kwargs):
            saved.append(data.copy())
        with patch.object(transform.sqlite3, "connect", return_value=Mock()):
            with patch.object(transform.pd, "read_sql", side_effect=[frame, report]):
                with patch.object(pd.DataFrame, "to_sql", new=save):
                    transform.main()
        self.assertEqual(len(saved[0]), 1)
        self.assertEqual(saved[0].fthg.tolist(), [2])
        self.assertEqual(saved[0].ftag.tolist(), [0])
        self.assertTrue(saved[0].b365h.isna().all())
        self.assertTrue(saved[0].b365a.isna().all())
        self.assertEqual(saved[0].b365d.tolist(), [3.4])
