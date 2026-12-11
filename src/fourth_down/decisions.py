"""Summaries of observed fourth-down decisions."""

import pandas as pd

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
