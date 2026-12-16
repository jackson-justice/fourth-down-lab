"""Methods: data, validation results, and limitations."""

import pandas as pd
import streamlit as st

from app_support import ROOT

st.title("Methods and limitations", anchor=False)
st.markdown(
    """
**Data.** One row per eligible fourth-down snap in the 2023–2025 NFL regular seasons from
[nflverse play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp) (CC BY 4.0), joined with pregame
team ratings built from previous-season and completed-week EPA. Plays with penalties, no-plays, aborted snaps, and
five reviewed breakdowns are excluded. See the [project website](https://jackson-justice.github.io/fourth-down-lab/)
and [GitHub repository](https://github.com/jackson-justice/fourth-down-lab).

**Models.** Fourth-down conversion (logistic regression on distance, field position, and goal-to-go), field-goal
success (logistic regression on kick distance), punt landing spot (spline regression on field position), and average
realized EPA after each outcome. Choices were made on 2024 after training on 2023, then evaluated once on 2025.
"""
)
results = ROOT / "results/model_test_2025.csv"
if results.is_file():
    table = pd.read_csv(results)
    st.subheader("2025 holdout performance (trained on 2023–2024)", anchor=False)
    st.dataframe(
        table[["model", "candidate", "n", "log_loss", "brier", "roc_auc", "mae", "rmse"]],
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("log_loss", "brier", "roc_auc", "mae", "rmse")},
    )
    st.caption("Baselines: base rate, mean net punt, or mean EPA. Lower log loss, Brier, MAE, and RMSE are better.")
st.markdown(
    """
**Limitations.**
- Expected points ignore the clock and score; late in close games, win probability is the better objective.
- Outcomes are only observed for the option a team chose, so values for rarely chosen options rely on extrapolation.
- Unmeasured context (injuries, weather, kicker quality, play call) can bias estimates.
- nflverse EPA comes from an upstream expected-points model that may have been fit on seasons after some plays.
- Recommendations are associations from historical data, not evidence that following them wins more games.
"""
)
