"""Build the 2023–2025 regular-season team-strength table from nflverse."""

import csv
import gzip
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from fourth_down.team_strength import (
    TeamStrength,
    summarize_season,
    weekly_team_strength,
)

FIRST_SEASON = 2023
LAST_SEASON = 2025
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp"
OUTPUT = Path(__file__).resolve().parents[2] / "data/processed/team_strength.csv"


def main() -> None:
    rows: list[TeamStrength] = []
    previous = None
    for season in range(FIRST_SEASON - 1, LAST_SEASON + 1):
        print(f"Reading nflverse play-by-play for {season}...", flush=True)
        url = f"{PBP_URL}/play_by_play_{season}.csv.gz"
        with urlopen(url, timeout=60) as response:
            with gzip.GzipFile(fileobj=response) as compressed:
                with TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                    current = summarize_season(csv.DictReader(text))
        if current.weeks != set(range(1, 19)) or len(current.games) != 32:
            raise ValueError(f"Expected 32 teams and 18 regular-season weeks for {season}")
        if previous is not None:
            rows.extend(weekly_team_strength(season, current, previous_season=previous))
        previous = current

    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=OUTPUT.parent, delete=False
    )
    temporary_csv = Path(temporary.name)
    try:
        with temporary as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(TeamStrength._fields)
            writer.writerows(rows)
        temporary_csv.replace(OUTPUT)
    finally:
        temporary_csv.unlink(missing_ok=True)

    print(f"Wrote {len(rows):,} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
