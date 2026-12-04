"""Attach pregame ratings to PFF regular-season fourth-down plays."""

import csv
from collections.abc import Iterable, Iterator, Mapping
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile


PROCESSED_DATA = Path("data/processed")
PFF_TEAM_CODES = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
NON_REGULAR_WEEKS = {"P1", "P2", "P3", "P4", "WC", "DP", "CC", "SB"}
OFFENSIVE_EPA = "offensive_epa_per_play"
DEFENSIVE_EPA = "defensive_epa_allowed_per_play"


def attach_team_strength(
    plays: Iterable[Mapping[str, str]],
    ratings: Iterable[Mapping[str, str]],
) -> Iterator[dict[str, str]]:
    """Yield regular-season plays with opposing pregame ratings and original fields."""
    by_team_week: dict[tuple[int, int, str], tuple[str, str]] = {}
    for rating in ratings:
        key = (int(rating["season"]), int(rating["week"]), rating["team"])
        if key in by_team_week:
            raise ValueError(f"Duplicate team-strength key {key}")
        offense, defense = rating[OFFENSIVE_EPA], rating[DEFENSIVE_EPA]
        if not all(value and isfinite(float(value)) for value in (offense, defense)):
            raise ValueError(f"Missing or non-finite rating for {key}")
        by_team_week[key] = offense, defense

    for play in plays:
        week_label = play["week"].strip().upper()
        if week_label in NON_REGULAR_WEEKS:
            continue
        if not week_label.isdecimal() or not 1 <= int(week_label) <= 18:
            raise ValueError(f"Unexpected PFF week label {play['week']!r}")

        season, week = int(play["season"]), int(week_label)
        offense, defense = play["offense"].strip().upper(), play["defense"].strip().upper()
        offense_key = (season, week, PFF_TEAM_CODES.get(offense, offense))
        defense_key = (season, week, PFF_TEAM_CODES.get(defense, defense))
        try:
            offensive_epa = by_team_week[offense_key][0]
            defensive_epa = by_team_week[defense_key][1]
        except KeyError as error:
            raise ValueError(f"Missing team-strength key {error.args[0]}") from error
        yield {**play, OFFENSIVE_EPA: offensive_epa, DEFENSIVE_EPA: defensive_epa}


def main() -> None:
    plays_path = PROCESSED_DATA / "data_complete.csv"
    ratings_path = PROCESSED_DATA / "team_strength.csv"
    output_path = PROCESSED_DATA / "fourth_down_with_team_strength.csv"
    with (
        plays_path.open(encoding="utf-8-sig", newline="") as plays_file,
        ratings_path.open(encoding="utf-8-sig", newline="") as ratings_file,
    ):
        plays = csv.DictReader(plays_file)
        rows = list(attach_team_strength(plays, csv.DictReader(ratings_file)))
        if not plays.fieldnames or not rows:
            raise ValueError("Expected regular-season fourth-down plays in data_complete.csv")
        fieldnames = [*plays.fieldnames, OFFENSIVE_EPA, DEFENSIVE_EPA]

    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output_path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary as file:
            writer = csv.DictWriter(file, fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Wrote {len(rows):,} regular-season fourth-down plays to {output_path}")


if __name__ == "__main__":
    main()
