import unittest

from fourth_down.team_strength import summarize_season, weekly_team_strength


def play(week, epa, *, offense="KC", defense="DET", kind="pass", season_type="REG"):
    teams = "_".join(sorted((offense, defense)))
    return {
        "game_id": f"{week}_{teams}",
        "week": str(week),
        "epa": epa,
        "posteam": offense,
        "defteam": defense,
        "home_team": offense,
        "away_team": defense,
        "play_type": kind,
        "season_type": season_type,
    }


class WeeklyTeamStrengthTests(unittest.TestCase):
    def test_pregame_averages_use_only_earlier_regular_season_runs_and_passes(self):
        plays = [
            play(1, "4"),
            play(1, "2", kind="run"),
            play(1, "-1", offense="DET", defense="KC"),
            play(1, "100", kind="punt"),
            play(1, "NA"),
            play(2, "0"),
            play(3, "50", offense="BUF", defense="MIA"),
            play(4, "100", season_type="POST"),
        ]
        rows = {(row.team, row.week): row for row in weekly_team_strength(2023, plays)}

        self.assertEqual(rows["KC", 1][3:], (None, None))
        self.assertEqual(rows["KC", 2][3:], (3.0, -1.0))
        self.assertEqual(rows["DET", 2][3:], (-1.0, 3.0))
        self.assertEqual(rows["KC", 3][3:], (2.0, -1.0))
        self.assertNotIn(("KC", 4), rows)

    def test_previous_season_has_two_games_of_weight(self):
        previous = summarize_season(
            [
                play(1, "4"),
                play(2, "2"),
                play(3, "6"),
                play(4, "0"),
                play(1, "-2", offense="DET", defense="KC"),
                play(2, "0", offense="DET", defense="KC"),
                play(3, "3", offense="DET", defense="KC"),
                play(4, "-1", offense="DET", defense="KC"),
                play(5, "100", season_type="POST"),
            ]
        )
        current = summarize_season(
            [
                play(1, "0"),
                play(1, "0"),
                play(1, "0"),
                play(1, "4", offense="DET", defense="KC"),
                play(2, "100"),
            ]
        )
        rows = {
            (row.team, row.week): row
            for row in weekly_team_strength(2023, current, previous_season=previous)
        }

        self.assertEqual(rows["KC", 1][3:], (3.0, 0.0))
        self.assertAlmostEqual(rows["KC", 2].offensive_epa_per_play, 6 / 5)
        self.assertAlmostEqual(rows["KC", 2].defensive_epa_allowed_per_play, 4 / 3)
