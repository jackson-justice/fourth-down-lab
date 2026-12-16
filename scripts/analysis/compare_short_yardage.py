"""Compare fourth-and-one and fourth-and-two in the 2023–2024 development data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fourth_down import group_field_position, summarize_decision_rates
from fourth_down.modeling_data import DEVELOPMENT_SEASONS

DISTANCES = (1, 2)
COUNTS = ("plays", "attempts", "conversions")
KEY = ["game_id", "play_id"]


def game_bootstrap(plays: pd.DataFrame, games: pd.DataFrame) -> np.ndarray:
    """Return 95% percentile intervals for the one-yard minus two-yard gaps."""
    per_game = summarize_decision_rates(plays, "game_id", "ydstogo")[list(COUNTS)].unstack(fill_value=0)
    grid = pd.MultiIndex.from_product([COUNTS, DISTANCES])
    per_game = per_game.reindex(index=games["game_id"], columns=grid, fill_value=0)
    rng = np.random.default_rng(42)
    totals = np.zeros((10_000, len(grid)), dtype=np.int64)
    for season in DEVELOPMENT_SEASONS:
        counts = per_game.loc[games.loc[games["season"].eq(season), "game_id"]].to_numpy(dtype=np.int64)
        weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=len(totals))
        totals += weights @ counts
    go = totals[:, 2:4] / totals[:, :2]
    conversion = totals[:, 4:6] / totals[:, 2:4]
    differences = np.column_stack([go[:, 0] - go[:, 1], conversion[:, 0] - conversion[:, 1]])
    return np.quantile(differences, [0.025, 0.975], axis=0).T


def common_context(plays: pd.DataFrame) -> None:
    """Compare rates under a pooled mix of supported regulation-game contexts."""
    regulation = plays.loc[plays["qtr"].le(4)]
    grouped = summarize_decision_rates(regulation, "season", "field", "score", "late", "ydstogo")
    unadjusted = summarize_decision_rates(regulation, "ydstogo")
    print("\nStandardized within season, field position, score margin, and clock")
    for numerator, denominator in (("attempts", "plays"), ("conversions", "attempts")):
        bases = grouped[denominator].unstack().reindex(columns=DISTANCES)
        eligible = bases.ge(10).all(axis=1)
        bases = bases.loc[eligible]
        if bases.empty:
            print(f"{numerator}/{denominator}: no cells with at least 10 at both distances")
            continue
        outcomes = grouped[numerator].unstack().reindex(index=bases.index, columns=DISTANCES)
        weights = bases.sum(axis=1)
        rates = (outcomes / bases).multiply(weights / weights.sum(), axis=0).sum()
        coverage = bases.sum() / unadjusted[denominator]
        print(f"{numerator}/{denominator} across {len(bases)} cells")
        for distance in DISTANCES:
            print(f"  {distance} yard(s): {rates[distance]:.1%}, coverage {coverage[distance]:.1%}")
        print(f"  Gap: {100 * (rates[1] - rates[2]):.1f} percentage points")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/fourth_down_modeling.parquet"))
    parser.add_argument("--crosswalk", type=Path, help="Optional local PFF crosswalk for sensitivity analysis")
    args = parser.parse_args()

    development = pd.read_parquet(args.data, filters=[("season", "in", list(DEVELOPMENT_SEASONS))])
    if set(development["season"]) != set(DEVELOPMENT_SEASONS):
        raise ValueError("Expected modeling data from both development seasons")
    games = development[["season", "game_id"]].drop_duplicates()
    plays = development.loc[development["ydstogo"].isin(DISTANCES)].copy()
    plays["field"] = group_field_position(plays["yardline_100"])
    plays["score"] = pd.cut(
        plays["score_differential"], [-np.inf, -4, -1, 0, np.inf],
        labels=["Trailing by 4+", "Trailing by 1–3", "Tied", "Leading"],
    )
    plays["late"] = plays["qtr"].eq(4) & plays["game_seconds_remaining"].le(300)
    assert plays["converted"].notna().equals(plays["decision"].eq("go_for_it"))

    format_rates = {"go_rate": "{:.1%}".format, "conversion_rate": "{:.1%}".format}
    print("2023–2024 regular season")
    print(summarize_decision_rates(plays, "ydstogo").to_string(formatters=format_rates))
    print("\nDecision counts")
    print(pd.crosstab(plays["ydstogo"], plays["decision"]).to_string())
    for metric, (lower, upper) in zip(("Go-for-it", "Conversion"), game_bootstrap(plays, games)):
        print(f"{metric} gap, 95% game-bootstrap CI: {100 * lower:.1f} to {100 * upper:.1f} pp")

    for groups, sample in (
        (("season",), plays),
        (("field",), plays),
        (("late", "score"), plays.loc[plays["qtr"].le(4)]),
    ):
        print(f"\nBy {', '.join(groups)}")
        print(summarize_decision_rates(sample, *groups, "ydstogo").to_string(formatters=format_rates))
    common_context(plays)

    if args.crosswalk is not None:
        flags = pd.read_parquet(
            args.crosswalk,
            columns=[*KEY, "pff_penalty_recorded"],
            filters=[("season", "in", list(DEVELOPMENT_SEASONS))],
        )
        linked = plays.merge(flags, on=KEY, how="left", validate="one_to_one")
        if linked["pff_penalty_recorded"].isna().any():
            raise ValueError("PFF crosswalk is missing development plays")
        no_flag = linked.loc[~linked["pff_penalty_recorded"]]
        print(f"\nPFF sensitivity check, excluding {len(linked) - len(no_flag)} flagged plays")
        print(summarize_decision_rates(no_flag, "ydstogo").to_string(formatters=format_rates))


if __name__ == "__main__":
    main()
