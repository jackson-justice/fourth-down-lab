"""Pregame team-strength metrics from nflverse play-by-play data."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from math import isfinite
from typing import NamedTuple

PFF_TEAM_CODES = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
NON_REGULAR_WEEKS = {"P1", "P2", "P3", "P4", "WC", "DP", "CC", "SB"}
OFFENSIVE_EPA = "offensive_epa_per_play"
DEFENSIVE_EPA = "defensive_epa_allowed_per_play"


class TeamStrength(NamedTuple):
    season: int
    week: int
    team: str
    offensive_epa_per_play: float | None
    defensive_epa_allowed_per_play: float | None


class SeasonPlays(NamedTuple):
    weeks: set[int]
    games: dict[str, set[str]]
    offense: dict[tuple[str, int], list[float]]
    defense: dict[tuple[str, int], list[float]]


def summarize_season(plays: Iterable[Mapping[str, str]]) -> SeasonPlays:
    """Collect eligible EPA by team and week and record each team's games."""
    weeks: set[int] = set()
    games: dict[str, set[str]] = defaultdict(set)
    offense: dict[tuple[str, int], list[float]] = defaultdict(list)
    defense: dict[tuple[str, int], list[float]] = defaultdict(list)

    for play in plays:
        if play["season_type"] != "REG":
            continue

        week = int(play["week"])
        weeks.add(week)
        game_id = play.get("game_id") or str(week)
        games[play["home_team"]].add(game_id)
        games[play["away_team"]].add(game_id)

        if play["play_type"] not in {"run", "pass"} or play["epa"] in {"", "NA"}:
            continue

        epa = float(play["epa"])
        if isfinite(epa):
            offense[play["posteam"], week].append(epa)
            defense[play["defteam"], week].append(epa)

    return SeasonPlays(weeks, games, offense, defense)


def _two_game_prior(
    plays: Mapping[tuple[str, int], list[float]], team: str, weeks: Iterable[int], games: int
) -> tuple[float, float]:
    if games == 0:
        return 0.0, 0.0

    two_game_fraction = 2 / games
    weekly_plays = [plays.get((team, week), []) for week in weeks]
    epa = sum(sum(week_plays) for week_plays in weekly_plays)
    play_count = sum(len(week_plays) for week_plays in weekly_plays)
    return epa * two_game_fraction, play_count * two_game_fraction


def weekly_team_strength(
    season: int,
    plays: SeasonPlays | Iterable[Mapping[str, str]],
    *,
    previous_season: SeasonPlays | None = None,
) -> Iterator[TeamStrength]:
    """Yield pregame EPA per play, with an optional two-game prior from last season."""
    current = plays if isinstance(plays, SeasonPlays) else summarize_season(plays)
    ordered_weeks = sorted(current.weeks)
    for team in sorted(current.games):
        offensive_epa = defensive_epa = 0.0
        offensive_plays = defensive_plays = 0.0
        if previous_season is not None:
            prior_games = len(previous_season.games.get(team, set()))
            offensive_epa, offensive_plays = _two_game_prior(
                previous_season.offense, team, previous_season.weeks, prior_games
            )
            defensive_epa, defensive_plays = _two_game_prior(
                previous_season.defense, team, previous_season.weeks, prior_games
            )

        for week in ordered_weeks:
            yield TeamStrength(
                season,
                week,
                team,
                offensive_epa / offensive_plays if offensive_plays else None,
                defensive_epa / defensive_plays if defensive_plays else None,
            )

            offense_this_week = current.offense.get((team, week), [])
            defense_this_week = current.defense.get((team, week), [])
            offensive_epa += sum(offense_this_week)
            defensive_epa += sum(defense_this_week)
            offensive_plays += len(offense_this_week)
            defensive_plays += len(defense_this_week)
