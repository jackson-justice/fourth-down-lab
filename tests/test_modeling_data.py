import unittest

import pandas as pd

from fourth_down import PRE_PLAY_FEATURES, prepare_modeling_data


class ModelingDataTests(unittest.TestCase):
    def setUp(self):
        self.play = {
            "season": 2023, "season_type": "REG", "week": 13, "game_date": "2023-12-03",
            "game_id": "2023_13_IND_TEN", "play_id": 3540, "down": 4,
            "home_team": "TEN", "away_team": "IND", "posteam": "TEN", "defteam": "IND",
            "play_type": "run", "penalty": 0, "play_deleted": 0, "aborted_play": 0,
            "punt_attempt": 0, "field_goal_attempt": 0, "ydstogo": 2, "yards_gained": 3,
            "fourth_down_converted": 0, "fourth_down_failed": 1, "first_down": 0,
            "touchdown": 0, "td_team": None, "epa": -2.0, "yardline_100": 60,
            "qtr": 4, "quarter_seconds_remaining": 800, "game_seconds_remaining": 800,
            "goal_to_go": 0, "posteam_timeouts_remaining": 3, "defteam_timeouts_remaining": 2,
            "posteam_score": 19, "defteam_score": 22, "score_differential": -3,
            "game_half": "Half2", "field_goal_result": None,
        }
        self.ratings = pd.DataFrame({
            "season": [2023, 2023], "week": [13, 13], "team": ["TEN", "IND"],
            "offensive_epa_per_play": [0.1, 0.2], "defensive_epa_allowed_per_play": [0.3, 0.4],
        })

    def test_labels_follow_adjudication_and_kicks_have_no_conversion_label(self):
        plays = pd.DataFrame([
            self.play,
            {**self.play, "play_id": 3541},  # Reviewed breakdown before a punt.
            {**self.play, "play_id": 3542, "play_type": "punt", "punt_attempt": 1},
            {**self.play, "play_id": 3543, "penalty": 1},
        ])
        result = prepare_modeling_data(plays, self.ratings).set_index("play_id")
        self.assertEqual(result.index.to_list(), [3540, 3542])
        self.assertEqual(result.at[3540, "converted"], 0)
        self.assertTrue(pd.isna(result.at[3542, "converted"]))
        self.assertEqual(result.at[3540, "offensive_epa_per_play"], 0.1)
        self.assertEqual(result.at[3540, "defensive_epa_allowed_per_play"], 0.4)
        self.assertTrue(set(PRE_PLAY_FEATURES).isdisjoint({"decision", "converted", "observed_epa"}))

    def test_contradictory_conversion_flags_fail_validation(self):
        plays = pd.DataFrame([{**self.play, "fourth_down_converted": 1}])
        with self.assertRaisesRegex(ValueError, "one adjudicated conversion or failure"):
            prepare_modeling_data(plays, self.ratings)
