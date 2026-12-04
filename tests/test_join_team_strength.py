import unittest

from fourth_down.join_team_strength import attach_team_strength


RATINGS = [
    {
        "season": "2023",
        "week": "1",
        "team": "ARI",
        "offensive_epa_per_play": "0.12",
        "defensive_epa_allowed_per_play": "0.17",
    },
    {
        "season": "2023",
        "week": "1",
        "team": "BAL",
        "offensive_epa_per_play": "-0.08",
        "defensive_epa_allowed_per_play": "-0.04",
    },
]
PLAY = {"season": "2023", "week": "01", "offense": "ARZ", "defense": "BLT", "play_id": "42"}


class JoinTeamStrengthTests(unittest.TestCase):
    def test_join_preserves_source_fields_and_selects_regular_season(self):
        plays = [PLAY, {**PLAY, "week": "P2"}, {**PLAY, "week": "WC"}]
        self.assertEqual(
            list(attach_team_strength(plays, RATINGS)),
            [{
                **PLAY,
                "offensive_epa_per_play": "0.12",
                "defensive_epa_allowed_per_play": "-0.04",
            }],
        )

    def test_missing_rating_fails_instead_of_dropping_a_play(self):
        with self.assertRaisesRegex(ValueError, "Missing team-strength key"):
            list(attach_team_strength([PLAY], RATINGS[:1]))

    def test_duplicate_rating_key_fails(self):
        with self.assertRaisesRegex(ValueError, "Duplicate team-strength key"):
            list(attach_team_strength([PLAY], [*RATINGS, RATINGS[0]]))
