"""Field-position conventions, model cohorts, and situation validation.

Field position convention used throughout the package: ``yardline_100`` is the
number of yards between the line of scrimmage and the *opponent's* goal line
(nflverse convention). ``yardline_100 = 75`` is the offense's own 25-yard line;
``yardline_100 = 25`` is the opponent's 25-yard line.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fourth_down.modeling_data import PRE_PLAY_FEATURES

TRAIN_SEASONS = (2023,)
VALIDATION_SEASONS = (2024,)
TEST_SEASONS = (2025,)
GARBAGE_TIME_MARGIN = 17
GARBAGE_TIME_SECONDS = 300
FIELD_GOAL_SNAP_YARDS = 17  # Kick distance is about yardline_100 + 17 (10 end zone + 7 snap).


def field_position_to_yardline_100(side: str, yard_line: int) -> int:
    """Convert a sideline field position to ``yardline_100``.

    ``side`` is ``"own"`` or ``"opp"`` (case-insensitive) and ``yard_line`` is the
    number painted on the field (1–50). ``("own", 25)`` returns 75 and
    ``("opp", 25)`` returns 25. Midfield is 50 for either side.
    """
    side = side.strip().lower()
    if side not in {"own", "opp"}:
        raise ValueError("side must be 'own' or 'opp'")
    if not 1 <= int(yard_line) <= 50:
        raise ValueError("yard_line must be between 1 and 50")
    return 100 - int(yard_line) if side == "own" else int(yard_line)


def yardline_100_to_field_position(yardline_100: float) -> str:
    """Describe ``yardline_100`` as ``"Own 25"``, ``"Opp 25"``, or ``"Midfield"``."""
    if not 0 < yardline_100 < 100:
        raise ValueError("yardline_100 must be between 0 and 100 (exclusive)")
    if yardline_100 == 50:
        return "Midfield"
    return f"Own {100 - yardline_100:g}" if yardline_100 > 50 else f"Opp {yardline_100:g}"


def half_seconds_remaining(qtr: pd.Series, quarter_seconds_remaining: pd.Series) -> pd.Series:
    """Seconds left in the current half for regulation quarters 1–4."""
    return quarter_seconds_remaining + np.where(pd.Series(qtr).isin((1, 3)), 900, 0)


def add_model_features(plays: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with derived pre-snap features used by the outcome models.

    Adds ``half_seconds_remaining`` and ``kick_distance`` (approximate field-goal
    distance in yards). Both are deterministic functions of pre-snap inputs.
    """
    plays = plays.copy()
    plays["half_seconds_remaining"] = half_seconds_remaining(
        plays["qtr"], plays["quarter_seconds_remaining"]
    )
    plays["kick_distance"] = plays["yardline_100"] + FIELD_GOAL_SNAP_YARDS
    return plays


def is_garbage_time(score_differential, game_seconds_remaining):
    """Flag trailing by 17+ with five minutes or less left (Bryson's definition)."""
    return (np.asarray(score_differential) <= -GARBAGE_TIME_MARGIN) & (
        np.asarray(game_seconds_remaining) <= GARBAGE_TIME_SECONDS
    )


def model_cohort(plays: pd.DataFrame, exclude_garbage_time: bool = True) -> pd.DataFrame:
    """Keep regulation plays (quarters 1–4) used to fit the outcome models.

    Overtime has different rules and few plays. By default, plays in garbage
    time are also removed because expected points is a poor objective there.
    The result includes derived model features.
    """
    keep = plays["qtr"].between(1, 4)
    if exclude_garbage_time:
        keep &= ~is_garbage_time(plays["score_differential"], plays["game_seconds_remaining"])
    return add_model_features(plays.loc[keep])


def temporal_split(plays: pd.DataFrame, seasons) -> pd.DataFrame:
    """Return rows from the requested seasons (whole seasons keep games intact)."""
    return plays.loc[plays["season"].isin(tuple(seasons))]


@dataclass
class Situation:
    """A single fourth-down game state entered by a user.

    ``yardline_100`` follows the package convention (yards to the opponent's goal
    line). ``quarter_seconds_remaining`` is the clock in the current quarter.
    Team ratings default to 0.0, roughly league-average EPA per play.
    """

    ydstogo: int
    yardline_100: int
    qtr: int
    quarter_seconds_remaining: int
    score_differential: int
    posteam_timeouts_remaining: int = 3
    defteam_timeouts_remaining: int = 3
    offense_is_home: int = 1
    offensive_epa_per_play: float = 0.0
    defensive_epa_allowed_per_play: float = 0.0

    def problems(self) -> list[str]:
        """Return human-readable reasons the situation is invalid (empty if valid)."""
        issues = []
        if not 1 <= self.yardline_100 <= 99:
            issues.append("Field position must be between your own 1 and the opponent's 1.")
        if self.ydstogo < 1:
            issues.append("Yards to gain must be at least 1.")
        elif self.ydstogo > self.yardline_100:
            issues.append("Yards to gain cannot exceed the distance to the goal line.")
        if self.qtr not in (1, 2, 3, 4):
            issues.append("Only regulation quarters 1–4 are supported.")
        if not 0 <= self.quarter_seconds_remaining <= 900:
            issues.append("Quarter clock must be between 0:00 and 15:00.")
        for name in ("posteam_timeouts_remaining", "defteam_timeouts_remaining"):
            if getattr(self, name) not in (0, 1, 2, 3):
                issues.append("Timeouts must be between 0 and 3.")
                break
        return issues

    def to_frame(self) -> pd.DataFrame:
        """Return a one-row DataFrame with pre-play and derived model features."""
        if self.problems():
            raise ValueError("; ".join(self.problems()))
        row = {
            "ydstogo": self.ydstogo,
            "yardline_100": self.yardline_100,
            "goal_to_go": int(self.ydstogo == self.yardline_100),
            "qtr": self.qtr,
            "quarter_seconds_remaining": self.quarter_seconds_remaining,
            "game_seconds_remaining": self.quarter_seconds_remaining + 900 * (4 - self.qtr),
            "score_differential": self.score_differential,
            "posteam_timeouts_remaining": self.posteam_timeouts_remaining,
            "defteam_timeouts_remaining": self.defteam_timeouts_remaining,
            "offense_is_home": self.offense_is_home,
            "offensive_epa_per_play": self.offensive_epa_per_play,
            "defensive_epa_allowed_per_play": self.defensive_epa_allowed_per_play,
        }
        frame = pd.DataFrame([row], columns=list(PRE_PLAY_FEATURES))
        return add_model_features(frame)
