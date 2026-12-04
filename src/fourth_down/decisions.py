"""Summaries of observed fourth-down decisions."""

import pandas as pd

DISTANCE_GROUPS = ("1", "2–3", "4–6", "7–10", "11+")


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
