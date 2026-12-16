"""Acquire nflverse snapshots and build the fourth-down modeling dataset."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

from fourth_down import audit_pff_crosswalk, prepare_modeling_data
from fourth_down.modeling_data import PBP_COLUMNS, PLAY_KEY, regular_fourth_downs

SEASONS = (2023, 2024, 2025)
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp"


def load_season(season: int, raw_dir: Path) -> pd.DataFrame:
    snapshot = raw_dir / f"play_by_play_{season}.parquet"
    if not snapshot.exists():
        url = f"{PBP_URL}/{snapshot.name}"
        print(f"Downloading {url}", flush=True)
        with NamedTemporaryFile(dir=raw_dir, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with urlopen(url, timeout=60) as response, temporary_path.open("wb") as output:
                copyfileobj(response, output)
            pd.read_parquet(temporary_path, columns=["season"])
            temporary_path.replace(snapshot)
        finally:
            temporary_path.unlink(missing_ok=True)

    with snapshot.open("rb") as file:
        print(f"{snapshot.name} SHA-256 {file_digest(file, 'sha256').hexdigest()}")
    plays = pd.read_parquet(snapshot, columns=list(PBP_COLUMNS))
    regular = plays.loc[plays["season_type"].eq("REG")]
    if (
        not regular["season"].eq(season).all()
        or set(regular["week"].unique()) != set(range(1, 19))
        or regular["game_id"].nunique() != 272
    ):
        raise ValueError(f"Expected 272 regular-season games across 18 weeks in {snapshot}")
    regular_fourth_downs(regular)  # Validate play keys early.
    return regular.reset_index(drop=True)


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        frame.to_parquet(temporary_path, index=False)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--ratings", type=Path, default=Path("data/processed/team_strength.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/fourth_down_modeling.parquet"))
    parser.add_argument("--pff", type=Path, help="Local PFF snapshot for the crosswalk audit")
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    pbp = pd.concat((load_season(season, args.raw_dir) for season in SEASONS), ignore_index=True)
    print(f"Read {len(pbp):,} regular-season play records")
    with args.ratings.open("rb") as file:
        print(f"{args.ratings.name} SHA-256 {file_digest(file, 'sha256').hexdigest()}")
    data = prepare_modeling_data(pbp, pd.read_csv(args.ratings))

    if args.pff is not None:
        pff = pd.read_csv(args.pff, dtype={"week": "string"})
        crosswalk = audit_pff_crosswalk(pff, pbp)
        linked = data[list(PLAY_KEY)].merge(crosswalk, on=list(PLAY_KEY), how="left", validate="one_to_one", indicator=True)
        audit_path = args.raw_dir / "pff_nflverse_crosswalk.parquet"
        write_parquet(crosswalk, audit_path)
        print(f"Matched {len(crosswalk):,} PFF rows to {len(regular_fourth_downs(pbp)):,} nflverse fourth-down records")
        print(f"Modeling rows without a PFF match: {linked['_merge'].ne('both').sum():,}")
        print(f"Modeling rows with a PFF penalty flag: {linked['pff_penalty_recorded'].eq(True).sum():,}")
        action_mismatch = linked["pff_decision"].ne(linked["nflverse_decision"]) & linked["_merge"].eq("both")
        print(f"Modeling rows with a different PFF action: {action_mismatch.sum():,}")
        for column in ("clock_delta_seconds", "distance_delta_yards", "field_position_delta_yards"):
            print(f"Crosswalk nonzero {column}: {crosswalk[column].dropna().ne(0).sum():,}")
        print(f"Wrote local crosswalk to {audit_path}")

    write_parquet(data, args.output)
    print(f"Wrote {len(data):,} plays from {data['game_id'].nunique():,} games to {args.output}")
    counts = data.groupby(["season", "decision"]).size().unstack(fill_value=0)
    print(counts.to_string())


if __name__ == "__main__":
    main()
