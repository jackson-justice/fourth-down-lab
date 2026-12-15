"""Team aggressiveness relative to league-typical decisions in the same situations."""

import plotly.graph_objects as go
import streamlit as st

from app_support import decision_probabilities, require_data
from fourth_down import team_go_over_expected

st.title("Team aggressiveness", anchor=False)
st.caption(
    "Actual go-for-it attempts minus the attempts a league-typical coach would make in each team's situations. "
    "The benchmark is a random forest of historical decisions (distance, field position, score, clock, timeouts, "
    "home field, and team ratings), fit on the other seasons so no play predicts itself. Regulation plays only."
)
require_data()

probabilities = decision_probabilities()
season = st.segmented_control("Season", ["All", 2023, 2024, 2025], default="All", key="team_season")
shown = probabilities if season in (None, "All") else probabilities.loc[probabilities["season"].eq(season)]
table = team_go_over_expected(shown, shown["p_go_for_it"]).reset_index()

order = table.sort_values("go_over_expected_pp")
figure = go.Figure(go.Bar(
    x=order["go_over_expected_pp"], y=order["team"], orientation="h",
    error_x=dict(type="data", array=1.96 * order["standard_error_pp"], thickness=1),
    marker_color=["#2e7d32" if v > 0 else "#9e9e9e" for v in order["go_over_expected_pp"]],
    customdata=order[["attempts", "expected_attempts", "plays"]].to_numpy(),
    hovertemplate=(
        "%{y}: %{x:+.1f} pp<br>%{customdata[0]:.0f} attempts vs %{customdata[1]:.1f} expected"
        "<br>%{customdata[2]} fourth downs<extra></extra>"
    ),
))
figure.update_layout(height=780, margin=dict(t=10), xaxis_title="Go-for-it rate over expected (percentage points)")
st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
st.caption(
    "Bars show 95% intervals that assume independent plays. A positive value means the team went for it more often "
    "than comparable situations predict; it says nothing about whether those decisions were good."
)
st.dataframe(
    table.rename(columns={
        "team": "Team", "plays": "Fourth downs", "attempts": "Attempts", "expected_attempts": "Expected attempts",
        "go_rate": "Go rate", "expected_rate": "Expected rate", "go_over_expected_pp": "Over expected (pp)",
        "standard_error_pp": "Std. error (pp)",
    }),
    hide_index=True,
    column_config={
        "Go rate": st.column_config.NumberColumn(format="percent"),
        "Expected rate": st.column_config.NumberColumn(format="percent"),
        "Expected attempts": st.column_config.NumberColumn(format="%.1f"),
        "Over expected (pp)": st.column_config.NumberColumn(format="%+.1f"),
        "Std. error (pp)": st.column_config.NumberColumn(format="%.1f"),
    },
)
