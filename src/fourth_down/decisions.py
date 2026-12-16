"""Load the analysis dataset and summarize observed fourth-down decisions."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path("data/processed/fourth_down_modeling.parquet")
DATA_URL = (
    "https://raw.githubusercontent.com/jackson-justice/fourth-down-lab/main/"
    "data/processed/fourth_down_modeling.parquet"
)

DISTANCE_GROUPS = ("1", "2–3", "4–6", "7–10", "11+")
FIELD_POSITION_GROUPS = (
    "Opponent 1–20", "Opponent 21–40", "Midfield (own 40 to opponent 41)", "Own 1–39",
)


def group_field_position(yardline_100: pd.Series) -> pd.Series:
    """Group yards to the opponent's end zone into field-position bands."""
    return pd.cut(yardline_100, [0, 20, 40, 60, 100], labels=FIELD_POSITION_GROUPS)


def summarize_decision_rates(plays: pd.DataFrame, *groups: str) -> pd.DataFrame:
    """Count plays, attempts, and conversions within one or more grouping columns.

    Input rows must follow the modeling dataset's decision and conversion schema.
    Go rate uses all eligible plays. Conversion rate uses only go-for-it attempts
    and is missing when a group has no attempts.
    """
    counts = plays.assign(go=plays["decision"].eq("go_for_it")).groupby(
        list(groups), observed=True
    ).agg(
        plays=("decision", "size"),
        attempts=("go", "sum"),
        conversions=("converted", "sum"),
    )
    return counts.assign(
        go_rate=counts["attempts"] / counts["plays"],
        conversion_rate=counts["conversions"] / counts["attempts"].where(counts["attempts"].gt(0)),
    )


def eligible_decisions(plays: pd.DataFrame) -> pd.DataFrame:
    """Keep labeled fourth downs with a positive distance and no recorded penalty."""
    valid = (
        plays["penalty"].fillna("").str.strip().eq("")
        & plays["distance"].gt(0)
        & plays["go_for_it"].isin((0, 1))
    )
    return plays.loc[valid].copy()


def summarize_go_for_it(plays: pd.DataFrame) -> pd.DataFrame:
    """Count all plays and attempts by yards to gain for an eligible sample."""
    distance_group = pd.cut(
        plays["distance"],
        bins=[0, 1, 3, 6, 10, float("inf")],
        labels=DISTANCE_GROUPS,
    ).rename("Yards to gain")
    summary = (
        plays.groupby(distance_group, observed=True)["go_for_it"]
        .agg(plays="size", attempts="sum")
        .reset_index()
    )
    summary["rate"] = summary["attempts"] / summary["plays"]
    return summary


def load_modeling_data(path=None, seasons=None) -> pd.DataFrame:
    """Load the fourth-down analysis dataset (one row per eligible fourth-down snap).

    ``path`` may be a local file or URL. When omitted, the function looks for
    ``data/processed/fourth_down_modeling.parquet`` in the current directory and
    its parents (so it works anywhere inside a clone) and otherwise downloads the
    copy published in the project's GitHub repository.
    ``seasons`` optionally restricts rows, for example ``(2023, 2024)``.
    """
    if path is None:
        here = Path.cwd()
        local = [base / DATA_FILE for base in (here, *here.parents) if (base / DATA_FILE).is_file()]
        path = local[0] if local else DATA_URL
    plays = pd.read_parquet(path)
    if seasons is not None:
        plays = plays.loc[plays["season"].isin(tuple(seasons))].reset_index(drop=True)
    return plays


def wilson_interval(successes, trials, z: float = 1.96):
    """Wilson score interval for a binomial proportion.

    Accepts scalars or arrays and returns ``(lower, upper)``. Intervals are
    missing where ``trials`` is zero. Use for go and conversion rates in small groups.
    """
    successes = np.asarray(successes, dtype=float)
    trials = np.asarray(trials, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = successes / trials
        denominator = 1 + z**2 / trials
        center = (p + z**2 / (2 * trials)) / denominator
        half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    lower = np.where(trials > 0, np.clip(center - half, 0, 1), np.nan)
    upper = np.where(trials > 0, np.clip(center + half, 0, 1), np.nan)
    return lower, upper


def team_go_over_expected(plays: pd.DataFrame, go_probability, team: str = "posteam") -> pd.DataFrame:
    """Compare each team's go-for-it attempts with the attempts expected in its situations.

    ``go_probability`` is the estimated probability that a league-typical team
    goes for it on each row (for example, out-of-season predictions from the
    historical decision model, which does not see team identity). Returns one row
    per team with plays, actual and expected attempts, go rate over expected in
    percentage points, and an approximate standard error assuming independent
    plays. Positive values mean more aggressive than comparable situations predict.
    """
    frame = pd.DataFrame({
        "team": plays[team].to_numpy(),
        "go": plays["decision"].eq("go_for_it").to_numpy(dtype=float),
        "expected": np.asarray(go_probability, dtype=float),
    })
    frame["variance"] = frame["expected"] * (1 - frame["expected"])
    summary = frame.groupby("team").agg(
        plays=("go", "size"), attempts=("go", "sum"), expected_attempts=("expected", "sum"),
        variance=("variance", "sum"),
    )
    summary["go_rate"] = summary["attempts"] / summary["plays"]
    summary["expected_rate"] = summary["expected_attempts"] / summary["plays"]
    summary["go_over_expected_pp"] = 100 * (summary["go_rate"] - summary["expected_rate"])
    summary["standard_error_pp"] = 100 * np.sqrt(summary["variance"]) / summary["plays"]
    return summary.drop(columns="variance").sort_values("go_over_expected_pp", ascending=False)
