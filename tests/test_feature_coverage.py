from unittest.mock import Mock, patch

import pandas as pd
import pytest

import features


@pytest.mark.parametrize("elo_ids", [[1], [1, 2, 2], [1, 2]])
def test_feature_build_requires_one_elo_row_per_match(elo_ids):
    matches = pd.DataFrame({"match_id": [1, 2], "date": ["2020-01-01", "2020-01-02"]})
    teams = pd.DataFrame({
        "match_id": [1, 1, 2, 2], "team": ["A", "B", "A", "B"],
        "is_home": [1, 0, 1, 0], "gf_r5": [1., 2., 3., 4.],
    })
    elo = pd.DataFrame({"match_id": elo_ids})
    with patch.object(features.pd, "read_sql", side_effect=[teams, matches, elo]):
        with patch.object(features, "team_features", return_value=teams):
            if elo_ids == [1, 2]:
                result = features.build(object())
                assert result.match_id.tolist() == [1, 2]
                assert result.diff_gf_r5.tolist() == [-1., -1.]
            else:
                with pytest.raises(ValueError, match="exactly one row per match"):
                    features.build(object())


def test_feature_entry_point_closes_database_when_build_fails():
    connection = Mock()
    with patch.object(features.sqlite3, "connect", return_value=connection):
        with patch.object(features, "build", side_effect=ValueError("incomplete coverage")):
            with patch.object(pd.DataFrame, "to_sql") as write:
                with pytest.raises(ValueError, match="incomplete coverage"):
                    features.main()
                write.assert_not_called()
    connection.close.assert_called_once_with()


@pytest.mark.parametrize("team_rows", [[0, 1, 2], [0, 1, 2, 3, 3], [0, 1, 1, 2]])
def test_feature_build_rejects_missing_or_duplicate_team_sides(team_rows):
    matches = pd.DataFrame({"match_id": [1, 2], "date": ["2020-01-01", "2020-01-02"]})
    teams = pd.DataFrame({
        "match_id": [1, 1, 2, 2], "team": ["A", "B", "A", "B"],
        "is_home": [1, 0, 1, 0], "gf_r5": [1., 2., 3., 4.],
    }).iloc[team_rows]
    elo = pd.DataFrame({"match_id": [1, 2]})
    with patch.object(features.pd, "read_sql", side_effect=[teams, matches, elo]):
        with patch.object(features, "team_features", return_value=teams):
            with pytest.raises(ValueError, match="exactly one row per match"):
                features.build(object())
