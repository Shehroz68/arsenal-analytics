"""The most important property of the whole project: features never see the match they predict."""
import numpy as np
import pandas as pd

from features import team_features


def _team_matches():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        gf, ga = rng.integers(0, 4, 2)
        rows.append(dict(match_id=i, season="0001", date=f"2000-{8 + i // 10:02d}-{1 + i % 10 * 2:02d}",
                         team="A", opponent="B", is_home=i % 2, gf=gf, ga=ga, shots_f=10, shots_a=10,
                         sot_f=4, sot_a=4, corners_f=5, corners_a=5,
                         points=3 if gf > ga else 1 if gf == ga else 0))
    return pd.DataFrame(rows)


def test_rolling_features_ignore_current_match():
    tm = _team_matches()
    base = team_features(tm).set_index("match_id")
    # change the result of match 20 drastically; its own features must not move
    tm2 = tm.copy()
    tm2.loc[tm2.match_id == 20, ["gf", "points"]] = [9, 3]
    after = team_features(tm2).set_index("match_id")
    cols = [c for c in base.columns if c not in ("team", "is_home")]
    pd.testing.assert_frame_equal(base.loc[:20, cols], after.loc[:20, cols])
    # ...but later matches should see it
    assert after.loc[21, "gf_r5"] != base.loc[21, "gf_r5"]


def test_first_match_has_no_history():
    f = team_features(_team_matches())
    assert np.isnan(f.iloc[0]["gf_r5"])
    assert f.iloc[0]["matches_this_season"] == 0


def test_interleaved_teams_keep_independent_history_when_input_is_shuffled():
    first = _team_matches()
    second = first.copy()
    second["team"] = "C"
    second["match_id"] += 100
    second["gf"] = 7
    second["points"] = 3
    combined = pd.concat([first, second], ignore_index=True).sample(frac=1, random_state=4)

    actual = team_features(combined).set_index("match_id").sort_index()
    # Each club must get the same history as when processed in isolation.
    expected = pd.concat([team_features(first), team_features(second)])
    expected = expected.set_index("match_id").sort_index()
    pd.testing.assert_frame_equal(actual, expected)

    changed = combined.copy()
    changed.loc[changed.team == "C", ["gf", "points"]] = [0, 0]
    after = team_features(changed).set_index("match_id").sort_index()
    pd.testing.assert_frame_equal(actual.loc[first.match_id], after.loc[first.match_id])


def test_season_change_resets_season_totals_and_preserves_rolling_form():
    matches = _team_matches()
    matches.loc[15:, "season"] = "0102"
    matches.loc[15:, "date"] = pd.date_range("2001-08-01", periods=15).strftime("%Y-%m-%d")
    features = team_features(matches).set_index("match_id")

    first = features.loc[15]
    assert first.matches_this_season == 0
    assert pd.isna(first.ppg_season)
    assert pd.isna(first.gdpg_season)
    assert first.gf_r5 == matches.loc[10:14, "gf"].mean()
    assert first.rest_days == 21

    second = features.loc[16]
    assert second.matches_this_season == 1
    assert second.ppg_season == matches.loc[15, "points"]
    assert second.gdpg_season == matches.loc[15, "gf"] - matches.loc[15, "ga"]
    assert second.rest_days == 1
