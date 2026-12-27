import sys
import sqlite3
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import transform


class TransformScoreTests(unittest.TestCase):
    def test_empty_cleaned_dataset_does_not_replace_matches(self):
        frame = pd.DataFrame({
            "date": ["2020-01-01"], "hometeam": ["A"], "awayteam": ["B"],
            "fthg": ["bad"], "ftag": [0],
        })
        connection = Mock()
        with patch.object(transform.sqlite3, "connect", return_value=connection):
            with patch.object(transform.pd, "read_sql", return_value=frame):
                with patch.object(pd.DataFrame, "to_sql") as write:
                    with self.assertRaisesRegex(ValueError, "No valid completed matches"):
                        transform.main()
                    write.assert_not_called()
        connection.executescript.assert_not_called()
        connection.close.assert_called_once_with()

    def test_connection_closes_when_match_read_fails(self):
        connection = Mock()
        with patch.object(transform.sqlite3, "connect", return_value=connection):
            with patch.object(transform.pd, "read_sql", side_effect=RuntimeError("read failed")):
                with self.assertRaisesRegex(RuntimeError, "read failed"):
                    transform.main()
        connection.close.assert_called_once_with()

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
        # Older databases can contain matches without either team's name.
        for team_column in ("hometeam", "awayteam"):
            for name in ("   ", None):
                invalid = frame.iloc[[1]].copy()
                invalid[team_column] = name
                frame = pd.concat([frame, invalid], ignore_index=True)
        self_match = frame.iloc[[1]].copy()
        self_match["hometeam"] = " A "
        self_match["awayteam"] = "A"
        frame = pd.concat([frame, self_match], ignore_index=True)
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


    def test_result_labels_and_sql_points_follow_scores(self):
        for labels in (["A", None, "invalid"], None):
            with self.subTest(labels=labels):
                frame = pd.DataFrame({
                    "match_id": [1, 2, 3], "season": ["1920"] * 3,
                    "date": ["2020-01-01", "2020-01-02", "2020-01-03"],
                    "hometeam": ["Arsenal"] * 3, "awayteam": ["Chelsea"] * 3,
                    "fthg": [2, 1, 0], "ftag": [0, 1, 3],
                })
                if labels is not None:
                    frame["ftr"] = labels
                for column in ("hs", "as", "hst", "ast", "hc", "ac", "hy", "hr", "ay", "ar"):
                    frame[column] = 0
                class InspectableConnection(sqlite3.Connection):
                    def close(self):
                        pass  # Keep the database alive until the assertions finish.
                con = sqlite3.connect(":memory:", factory=InspectableConnection)
                real_read_sql = pd.read_sql
                def read_sql(query, connection):
                    if query == "SELECT * FROM matches":
                        return frame.copy()
                    return real_read_sql(query, con)
                try:
                    with patch.object(transform.sqlite3, "connect", return_value=con):
                        with patch.object(transform.pd, "read_sql", side_effect=read_sql):
                            transform.main()
                    self.assertEqual(con.execute("SELECT ftr FROM matches ORDER BY match_id").fetchall(),
                                     [("H",), ("D",), ("A",)])
                    self.assertEqual(con.execute(
                        "SELECT played, won, drawn, lost, pts FROM season_table WHERE team = 'Arsenal'"
                    ).fetchone(), (3, 1, 1, 1, 4))
                    self.assertEqual(con.execute("SELECT SUM(pts) FROM season_table").fetchone()[0], 8)
                finally:
                    sqlite3.Connection.close(con)
