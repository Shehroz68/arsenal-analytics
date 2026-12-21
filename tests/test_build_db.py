import sqlite3
import subprocess
import sys
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src/build_db.py"


class BuildDatabaseTests(unittest.TestCase):
    def load_helpers(self):
        with patch("sqlite3.connect") as connect:
            namespace = runpy.run_path(str(SCRIPT), run_name="build_db_module")
        connect.assert_not_called()
        return namespace

    def test_import_does_not_build_database(self):
        self.assertTrue(callable(self.load_helpers()["main"]))

    def test_mixed_date_formats(self):
        parsed = self.load_helpers()["parse_dates"](pd.Series(["01/02/03 ", " 02/03/2020", "bad", None]))
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2003-02-01"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2020-03-02"))
        self.assertTrue(parsed.iloc[2:].isna().all())

    def test_extra_columns_and_blank_rows_preserve_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "season.csv"
            path.write_text("HomeTeam,AwayTeam,FTHG,\nA,B,2,extra,extra\n\nC,D\n")
            result = self.load_helpers()["read_season"](str(path))
        self.assertEqual(result.HomeTeam.tolist(), ["A", "C"])
        self.assertEqual(result.FTHG.tolist(), ["2", None])


    def test_invalid_csv_errors_identify_file(self):
        for content in ("", "name,value\na,1\n"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "broken.csv"
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, "broken.csv"):
                    self.load_helpers()["read_season"](str(path))

    def test_no_downloads_reports_next_step_without_opening_database(self):
        helpers = self.load_helpers()
        with patch("glob.glob", return_value=[]):
            with patch("sqlite3.connect") as connect:
                with self.assertRaisesRegex(ValueError, "src/download.py"):
                    helpers["main"]()
                connect.assert_not_called()


    def test_database_closed_when_write_fails(self):
        helpers = self.load_helpers()
        frame = pd.DataFrame({"Date": ["01/01/2020"], "HomeTeam": ["A"], "AwayTeam": ["B"], "FTHG": [1], "FTAG": [0]})
        con = Mock()
        with patch("glob.glob", return_value=["data/raw/fd/E0_1920.csv"]):
            with patch.dict(helpers["main"].__globals__, {"read_season": lambda path: frame.copy()}):
                with patch("sqlite3.connect", return_value=con):
                    with patch.object(pd.DataFrame, "to_sql", side_effect=RuntimeError("write failed")):
                        with self.assertRaisesRegex(RuntimeError, "write failed"):
                            helpers["main"]()
        con.close.assert_called_once_with()


    def test_whitespace_team_names_are_cleaned_and_empty_teams_dropped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "season.csv"
            path.write_text("HomeTeam,AwayTeam,FTHG\n Arsenal , Chelsea ,2\n   ,B,1\nC,   ,0\n")
            result = self.load_helpers()["read_season"](str(path))
        self.assertEqual(result.HomeTeam.tolist(), ["Arsenal"])
        self.assertEqual(result.AwayTeam.tolist(), ["Chelsea"])
        self.assertEqual(result.FTHG.tolist(), ["2"])


    def test_duplicate_headers_rejected_with_file_and_column(self):
        for header in ("HomeTeam,AwayTeam,HomeTeam", "HomeTeam,AwayTeam, HomeTeam "):
            with self.subTest(header=header):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "duplicate.csv"
                    path.write_text(header + "\nA,B,C\n")
                    with self.assertRaisesRegex(ValueError, "duplicate.csv.*duplicate columns: HomeTeam"):
                        self.load_helpers()["read_season"](str(path))

    def test_script_creates_missing_database_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "data/raw/fd"
            raw.mkdir(parents=True)
            (raw / "E0_1920.csv").write_text(
                "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
                "18/01/2020,Arsenal,Chelsea,2,1,H\n"
            )
            result = subprocess.run(
                [sys.executable, str(SCRIPT)], cwd=root, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            database = root / "data/processed/epl.db"
            self.assertTrue(database.is_file())
            con = sqlite3.connect(database)
            try:
                self.assertEqual(
                    con.execute("SELECT date, hometeam, awayteam FROM matches").fetchone(),
                    ("2020-01-18", "Arsenal", "Chelsea"),
                )
            finally:
                con.close()

    def test_build_rejects_missing_date_or_score_columns_before_opening_database(self):
        for missing in ("Date", "FTHG", "FTAG"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "E0_1920.csv"
                row = {"Date": "01/01/2020", "HomeTeam": "A", "AwayTeam": "B", "FTHG": "1", "FTAG": "0"}
                del row[missing]
                path.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n")
                helpers = self.load_helpers()
                with patch("glob.glob", return_value=[str(path)]), patch("sqlite3.connect") as connect:
                    with self.assertRaisesRegex(ValueError, f"E0_1920.csv.*missing columns: {missing}"):
                        helpers["main"]()
                    connect.assert_not_called()

    def test_build_rejects_seasons_without_dated_matches(self):
        for rows in ("", "bad-date,A,B,1,0\n", "01/01/2020, ,B,1,0\n"):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "E0_1920.csv"
                path.write_text("Date,HomeTeam,AwayTeam,FTHG,FTAG\n" + rows)
                helpers = self.load_helpers()
                with patch("glob.glob", return_value=[str(path)]), patch("sqlite3.connect") as connect:
                    with self.assertRaisesRegex(ValueError, "E0_1920.csv.*no matches with a valid date"):
                        helpers["main"]()
                    connect.assert_not_called()

    def test_build_rejects_unexpected_season_filenames(self):
        for filename in ("E0_latest.csv", "E0_1920_backup.csv", "E0_19201.csv"):
            with self.subTest(filename=filename):
                helpers = self.load_helpers()
                with patch("glob.glob", return_value=[f"data/raw/fd/{filename}"]):
                    with patch("sqlite3.connect") as connect:
                        with self.assertRaisesRegex(ValueError, "Unexpected season CSV filename.*" + filename):
                            helpers["main"]()
                        connect.assert_not_called()
