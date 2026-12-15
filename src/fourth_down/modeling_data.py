"""Prepare a public fourth-down cohort and audit its alignment with PFF."""

import pandas as pd

from fourth_down.team_strength import (
    DEFENSIVE_EPA,
    NON_REGULAR_WEEKS,
    OFFENSIVE_EPA,
    PFF_TEAM_CODES,
)

GAME_CONTEXT = ("season", "week", "home_team", "away_team")
PLAY_KEY = ("game_id", "play_id")
DEVELOPMENT_SEASONS = (2023, 2024)
ACTIONS = {"run": "go_for_it", "pass": "go_for_it", "punt": "punt", "field_goal": "field_goal"}
# These scrimmage-coded rows were reviewed against public recaps. See docs/modeling-data.md.
REVIEWED_EXCLUSIONS = (
    ("2023_13_IND_TEN", 3541),  # Punter hit before the kick.
    ("2023_14_CAR_NO", 1533),  # Punter hit before the kick.
    ("2023_18_HOU_IND", 4064),  # Intentional safety.
    ("2025_04_PHI_TB", 4548),  # Intentional safety.
    ("2025_13_NYG_NE", 1460),  # Kicker missed the ball and the holder ran.
)
NFLVERSE_FEATURES = (
    "ydstogo", "yardline_100", "goal_to_go", "qtr", "quarter_seconds_remaining",
    "game_seconds_remaining", "score_differential", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
)
PRE_PLAY_FEATURES = (*NFLVERSE_FEATURES, "offense_is_home", OFFENSIVE_EPA, DEFENSIVE_EPA)
PBP_COLUMNS = (
    *GAME_CONTEXT, *PLAY_KEY, "game_date", "season_type", "down", "posteam", "defteam",
    "posteam_score", "defteam_score", "play_type", "penalty", "play_deleted",
    "aborted_play", "punt_attempt", "field_goal_attempt", "fourth_down_converted",
    "fourth_down_failed", "first_down", "touchdown", "td_team", "epa",
    "game_half", "field_goal_result", *NFLVERSE_FEATURES,
)
METADATA_COLUMNS = (*PLAY_KEY, *GAME_CONTEXT, "game_date", "posteam", "defteam")


def regular_fourth_downs(pbp: pd.DataFrame) -> pd.DataFrame:
    """Return regular-season fourth-down records with verified unique play IDs."""
    plays = pbp.loc[pbp["season_type"].eq("REG") & pbp["down"].eq(4)].copy()
    if plays.empty or plays[list(PLAY_KEY)].isna().any().any():
        raise ValueError("Expected regular-season fourth downs with complete nflverse play IDs")
    plays["play_id"] = plays["play_id"].astype("Int64")
    if plays.duplicated(list(PLAY_KEY)).any():
        raise ValueError("Duplicate nflverse game and play IDs")
    return plays.reset_index(drop=True)


PUNT_RESULTS = ("opponent_ball", "return_touchdown", "punting_team_ball", "half_ended")


def add_next_snap(pbp: pd.DataFrame) -> pd.DataFrame:
    """Attach the possession team and field position of the next snap in the same half.

    A snap is any row with a recorded down. Rows are ordered by ``play_id`` within
    ``game_id`` and ``game_half``. Pass every play of each game (not only fourth
    downs) so the next snap is the true next snap. Adds ``next_posteam`` and
    ``next_yardline_100``; both are missing when no later snap exists in the half.
    """
    pbp = pbp.sort_values(["game_id", "play_id"]).copy()
    half = pbp["game_half"] if "game_half" in pbp else pd.Series("", index=pbp.index)
    snaps = pbp.loc[pbp["down"].notna(), ["game_id", "posteam", "yardline_100"]].assign(half=half)
    # For every row, the next snap is the first snap row strictly after it.
    nxt = snaps.groupby(["game_id", "half"])[["posteam", "yardline_100"]].shift(-1)
    pbp["next_posteam"] = pd.Series(pd.NA, index=pbp.index, dtype="string")
    pbp["next_yardline_100"] = pd.Series(pd.NA, index=pbp.index, dtype="Float64")
    pbp.loc[snaps.index, "next_posteam"] = nxt["posteam"].astype("string")
    pbp.loc[snaps.index, "next_yardline_100"] = nxt["yardline_100"].astype("Float64")
    return pbp


def classify_punts(plays: pd.DataFrame) -> pd.DataFrame:
    """Label punt results and the receiving team's starting spot.

    ``punt_receiving_yardline_100`` is the receiving team's distance to the
    punting team's end zone at its first snap, using nflverse's ``yardline_100``
    convention from the receiving team's perspective. It is defined only when the
    receiving team took over without scoring on the return.
    """
    punt = plays["decision"].eq("punt")
    return_td = punt & plays["touchdown"].eq(1) & plays["td_team"].eq(plays["defteam"])
    result = pd.Series(pd.NA, index=plays.index, dtype="string")
    result[punt & plays["next_posteam"].isna()] = "half_ended"
    result[punt & plays["next_posteam"].eq(plays["defteam"]).fillna(False)] = "opponent_ball"
    result[punt & plays["next_posteam"].eq(plays["posteam"]).fillna(False)] = "punting_team_ball"
    result[return_td] = "return_touchdown"
    plays = plays.assign(punt_result=result)
    receiving = plays["punt_result"].eq("opponent_ball").fillna(False)
    plays["punt_receiving_yardline_100"] = plays["next_yardline_100"].where(receiving).astype("Float64")
    return plays


def prepare_modeling_data(pbp: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Build one row per clean executed fourth-down decision from nflverse records.

    Pass every nflverse play-by-play row for the relevant games (the punt
    landing spot is read from the next snap) and pregame ratings keyed by
    season, week, and team. Use PRE_PLAY_FEATURES for model inputs. The nullable
    ``converted`` label is defined only for go-for-it plays, ``fg_made`` only for
    field goals, and punt columns only for punts. EPA is the realized nflverse value.
    """
    fourth = regular_fourth_downs(add_next_snap(pbp))
    clean_snap = fourth[["penalty", "play_deleted", "aborted_play"]].eq(0).fillna(False).all(axis=1)
    eligible = (
        clean_snap & fourth["play_type"].isin(ACTIONS) & fourth["ydstogo"].gt(0)
    )
    reviewed_exclusion = pd.MultiIndex.from_frame(fourth[list(PLAY_KEY)]).isin(REVIEWED_EXCLUSIONS)
    plays = fourth.loc[eligible & ~reviewed_exclusion].copy()
    if plays.empty:
        raise ValueError("No eligible fourth-down decisions")

    plays["decision"] = plays["play_type"].map(ACTIONS)
    if (
        not plays["punt_attempt"].eq(plays["decision"].eq("punt")).all()
        or not plays["field_goal_attempt"].eq(plays["decision"].eq("field_goal")).all()
    ):
        raise ValueError("nflverse action flags disagree with play type")

    go = plays["decision"].eq("go_for_it")
    attempts = plays.loc[go]
    converted = attempts["fourth_down_converted"]
    failed = attempts["fourth_down_failed"]
    if not (converted.isin((0, 1)) & failed.isin((0, 1)) & (converted + failed).eq(1)).all():
        raise ValueError("Expected one adjudicated conversion or failure for each go-for-it play")
    offensive_td = attempts["touchdown"].eq(1) & attempts["td_team"].eq(attempts["posteam"])
    if not (
        attempts["first_down"].isin((0, 1))
        & converted.eq(attempts["first_down"].eq(1) | offensive_td)
    ).all():
        raise ValueError("Conversion flags disagree with the first-down or offensive-touchdown flag")
    plays["converted"] = converted.astype("Int64").reindex(plays.index)
    kicks = plays["decision"].eq("field_goal")
    if not plays.loc[kicks, "field_goal_result"].isin(("made", "missed", "blocked")).all():
        raise ValueError("Every field goal needs a made, missed, or blocked result")
    plays["fg_made"] = plays["field_goal_result"].eq("made").astype("Int64").where(kicks)
    plays = classify_punts(plays)
    plays["offense_is_home"] = plays["posteam"].eq(plays["home_team"]).astype("int8")

    for team, rating in (("posteam", OFFENSIVE_EPA), ("defteam", DEFENSIVE_EPA)):
        plays = plays.merge(
            ratings[["season", "week", "team", rating]].rename(columns={"team": team}),
            on=["season", "week", team],
            how="left",
            validate="many_to_one",
        )
    plays = plays.rename(columns={"epa": "observed_epa"})
    if plays[list(METADATA_COLUMNS)].isna().any().any():
        raise ValueError("Missing game metadata on an eligible fourth down")
    features = plays[list(PRE_PLAY_FEATURES)]
    if features.isna().any().any() or features.isin([float("inf"), -float("inf")]).any().any():
        raise ValueError("Missing or non-finite pre-play feature or team-strength rating")
    if not plays["yardline_100"].between(1, 99).all():
        raise ValueError("Invalid distance to the opponent's goal line")
    if not plays["score_differential"].eq(plays["posteam_score"] - plays["defteam_score"]).all():
        raise ValueError("Invalid pre-play score differential")
    columns = [
        *METADATA_COLUMNS, *PRE_PLAY_FEATURES, "decision", "converted", "fg_made",
        "punt_result", "punt_receiving_yardline_100", "observed_epa",
    ]
    return plays[columns].sort_values(["season", *PLAY_KEY], ignore_index=True)


def audit_pff_crosswalk(pff: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """Match regular-season PFF rows to nflverse and report local audit fields.

    Require one-to-one match coverage and agreement on date, quarter, teams,
    and scores. Keep clock, distance, field position, action, and penalty
    differences for review. The result can contain restricted PFF identifiers.
    """
    pff = pff.loc[~pff["week"].astype("string").str.strip().str.upper().isin(NON_REGULAR_WEEKS)].copy()
    pff["week"] = pff["week"].astype(int)
    if not pff["week"].between(1, 18).all() or not pff["down"].eq(4).all():
        raise ValueError("Expected regular-season weeks 1–18 and fourth-down PFF rows")
    for column in ("home_team", "away_team", "offense", "defense"):
        pff[column] = pff[column].str.strip().str.upper().replace(PFF_TEAM_CODES)
    for key in (["game_id", "play_id"], ["gsis_game_key", "gsis_play_id"]):
        if pff[key].isna().any().any() or pff.duplicated(key).any():
            raise ValueError(f"Missing or duplicate PFF key: {key}")

    pff = pff.rename(columns={
        "game_id": "pff_game_id", "play_id": "pff_play_id", "gsis_play_id": "play_id",
        "game_date": "pff_game_date", "penalty": "pff_penalty",
    })
    fourth = regular_fourth_downs(pbp)
    match_key = [*GAME_CONTEXT, "play_id"]
    matched = pff.merge(fourth, on=match_key, how="left", validate="one_to_one", indicator=True)
    unmatched = matched["_merge"].ne("both")
    if unmatched.any() or matched.empty:
        raise ValueError(f"PFF crosswalk matched {len(matched) - unmatched.sum()} of {len(matched)} rows")

    game_map = matched[["pff_game_id", "gsis_game_key", "game_id"]].drop_duplicates()
    if any(game_map[column].duplicated().any() for column in game_map):
        raise ValueError("PFF and nflverse game identifiers do not map one-to-one")
    for pff_column, nfl_column in (
        ("pff_game_date", "game_date"), ("quarter", "qtr"), ("offense", "posteam"),
        ("defense", "defteam"), ("offense_score", "posteam_score"), ("defense_score", "defteam_score"),
    ):
        agrees = matched[pff_column].eq(matched[nfl_column]).fillna(False)
        if not agrees.all():
            raise ValueError(f"PFF crosswalk metadata mismatch: {pff_column} on {(~agrees).sum()} rows")

    clock = pd.to_timedelta("00:" + matched["clock"]).dt.total_seconds()
    field = matched["field_position"]
    matched["clock_delta_seconds"] = clock - matched["quarter_seconds_remaining"]
    matched["distance_delta_yards"] = matched["distance"] - matched["ydstogo"]
    matched["field_position_delta_yards"] = field.where(field.gt(0), field + 100) - matched["yardline_100"]
    matched["pff_penalty_recorded"] = matched["pff_penalty"].fillna("").str.strip().ne("")
    matched["pff_decision"] = matched["special_teams_type"].map({"PUNT": "punt", "FIELD GOAL": "field_goal"})
    matched.loc[matched["go_for_it"].eq(1), "pff_decision"] = "go_for_it"
    matched["nflverse_decision"] = matched["play_type"].map(ACTIONS)
    columns = [
        *PLAY_KEY, "season", "week", "pff_game_id", "pff_play_id", "gsis_game_key", "play_type",
        "pff_decision", "nflverse_decision", "pff_penalty_recorded", "penalty",
        "clock_delta_seconds", "distance_delta_yards", "field_position_delta_yards",
    ]
    return matched[columns].sort_values(["season", *PLAY_KEY], ignore_index=True)
