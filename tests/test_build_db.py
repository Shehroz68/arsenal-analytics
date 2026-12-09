import sys
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch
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
        parsed = self.load_helpers()["parse_dates"](pd.Series(["01/02/03", "02/03/2020", "bad"]))
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2003-02-01"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2020-03-02"))
        self.assertTrue(pd.isna(parsed.iloc[2]))

    def test_extra_columns_and_blank_rows_preserve_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "season.csv"
            path.write_text("HomeTeam,AwayTeam,FTHG,\nA,B,2,extra,extra\n\nC,D\n")
            result = self.load_helpers()["read_season"](str(path))
        self.assertEqual(result.HomeTeam.tolist(), ["A", "C"])
        self.assertEqual(result.FTHG.tolist(), ["2", None])
