"""Step 2 - clean the raw matches table and build the SQL modelling layer.

- Normalises team names (football-data occasionally changes spellings between seasons).
- Drops matches with missing results, flags duplicates.
- Creates views: team_matches, season_table, arsenal_seasons (sql/02_views.sql).
"""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd

from config import DB_PATH, ROOT

# football-data.co.uk is consistent across seasons, so this starts empty. If validate.py ever shows
# two spellings of one club, add {"variant": "canonical"} here.
TEAM_ALIASES: dict[str, str] = {}


def main():
    with closing(sqlite3.connect(DB_PATH)) as con:
        m = pd.read_sql("SELECT * FROM matches", con)
        n0 = len(m)

        for col in ("hometeam", "awayteam"):
            m[col] = m[col].str.strip().replace(TEAM_ALIASES).replace("", None)

        for c in ["fthg", "ftag", "hs", "as", "hst", "ast", "hf", "af", "hc", "ac", "hy", "ay", "hr", "ar"]:
            if c in m:
                m[c] = pd.to_numeric(m[c], errors="coerce")
        m = m.dropna(subset=["date", "hometeam", "awayteam", "fthg", "ftag"]).copy()
        m = m.loc[m["hometeam"] != m["awayteam"]].copy()
        valid_scores = np.isfinite(m[["fthg", "ftag"]]).all(axis=1)
        valid_scores &= (m[["fthg", "ftag"]] >= 0).all(axis=1)
        valid_scores &= (m[["fthg", "ftag"]] % 1 == 0).all(axis=1)
        m = m.loc[valid_scores].copy()
        if m.empty:
            raise ValueError("No valid completed matches remain after cleaning; check the source data")
        # Scores are authoritative; stale or missing result labels corrupt SQL points.
        m["ftr"] = np.select(
            [m["fthg"] > m["ftag"], m["fthg"] < m["ftag"]],
            ["H", "A"], default="D",
        )
        dupes = m.duplicated(subset=["date", "hometeam", "awayteam"])
        if dupes.any():
            print(f"dropping {dupes.sum()} duplicate rows")
            m = m[~dupes].copy()

        for c in ["b365h", "b365d", "b365a", "psh", "psd", "psa", "whh", "whd", "wha"]:
            if c in m:
                m[c] = pd.to_numeric(m[c], errors="coerce")
                m.loc[~np.isfinite(m[c]) | (m[c] <= 1.0), c] = None  # invalid decimal odds

        m = m.sort_values(["date", "hometeam"]).reset_index(drop=True)
        m.to_sql("matches", con, if_exists="replace", index=False)
        con.executescript((ROOT / "sql" / "02_views.sql").read_text())
        con.execute("CREATE INDEX IF NOT EXISTS ix_matches_date ON matches(date)")
        con.commit()

        print(f"matches: {n0} -> {len(m)} rows")
        print(pd.read_sql("SELECT season, position, pts, gf, ga, goals_per_sot FROM arsenal_seasons", con).to_string(index=False))



if __name__ == "__main__":
    main()
