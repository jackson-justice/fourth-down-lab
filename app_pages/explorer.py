"""Historical explorer: decision and conversion rates with denominators."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_support import plays, require_data
from fourth_down import group_field_position, summarize_decision_rates, wilson_interval
from fourth_down.decisions import FIELD_POSITION_GROUPS

st.title("Historical explorer", anchor=False)
st.caption(
    "Eligible 2023–2025 regular-season fourth downs (clean snaps, no penalties). Go-for-it rate divides "
    "attempts by all fourth downs; conversion rate divides conversions by attempts only."
)
require_data()

DISTANCE_GROUPS = ("1", "2", "3", "4–6", "7–10", "11+")
SCORE_GROUPS = ("Trailing 9+", "Trailing 1–8", "Tied", "Leading 1–8", "Leading 9+")
BREAKDOWNS = {
    "Yards to gain": "distance", "Field position": "field_position", "Score": "score",
    "Quarter": "qtr", "Season": "season",
}

data = plays().copy()
data["field_position"] = group_field_position(data["yardline_100"])
data["distance"] = pd.cut(data["ydstogo"], [0, 1, 2, 3, 6, 10, np.inf], labels=DISTANCE_GROUPS)
data["score"] = pd.cut(data["score_differential"], [-np.inf, -9, -1, 0, 8, np.inf], labels=SCORE_GROUPS)
data["qtr"] = data["qtr"].map({1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4", 5: "OT"})

with st.container(border=True):
    a, b, c = st.columns(3)
    seasons = a.pills("Seasons", [2023, 2024, 2025], selection_mode="multi", default=[2023, 2024, 2025], key="seasons")
    offense = b.selectbox("Offense", ["All teams", *sorted(data["posteam"].unique())], key="team")
    field = c.selectbox("Field position", ["All field positions", *FIELD_POSITION_GROUPS], key="field")
    breakdown = st.segmented_control("Break down by", list(BREAKDOWNS), default="Yards to gain", key="breakdown")

shown = data.loc[data["season"].isin(seasons or [])]
if offense != "All teams":
    shown = shown.loc[shown["posteam"].eq(offense)]
if field != "All field positions":
    shown = shown.loc[shown["field_position"].eq(field)]
if shown.empty:
    st.info("No eligible fourth downs match these filters. Select at least one season or widen the filters.")
    st.stop()

group = BREAKDOWNS[breakdown or "Yards to gain"]
summary = summarize_decision_rates(shown, group)
attempts, conversions = int(summary["attempts"].sum()), int(summary["conversions"].sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric("Eligible fourth downs", f"{len(shown):,}")
m2.metric("Went for it", f"{attempts:,}")
m3.metric("Go-for-it rate", f"{attempts / len(shown):.1%}")
m4.metric("Conversion rate", f"{conversions / attempts:.1%}" if attempts else "No attempts")

go_lo, go_hi = wilson_interval(summary["attempts"], summary["plays"])
cv_lo, cv_hi = wilson_interval(summary["conversions"], summary["attempts"])
figure = go.Figure()
for name, rate, lo, hi, num, den, word in (
    ("Go-for-it rate", "go_rate", go_lo, go_hi, "attempts", "plays", "went for it out of"),
    ("Conversion rate", "conversion_rate", cv_lo, cv_hi, "conversions", "attempts", "converted out of"),
):
    y = summary[rate].to_numpy(dtype=float, na_value=np.nan)
    figure.add_bar(
        x=[str(i) for i in summary.index], y=y, name=name,
        error_y=dict(type="data", symmetric=False, array=hi - y, arrayminus=y - lo, thickness=1),
        customdata=summary[[num, den]].to_numpy(dtype=int),
        hovertemplate=f"%{{y:.1%}}<br>%{{customdata[0]}} {word} %{{customdata[1]}}<extra>{name}</extra>",
    )
figure.update_xaxes(title=breakdown, type="category")
figure.update_yaxes(title="Rate", tickformat=".0%", range=[0, 1.05])
figure.update_layout(barmode="group", height=380, legend=dict(orientation="h"), margin=dict(t=30))
st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
st.caption("Error bars are 95% Wilson intervals that treat plays as independent. Groups with no attempts have no conversion rate.")

with st.expander("Counts behind the chart"):
    table = summary.rename_axis(breakdown).reset_index().rename(columns={
        "plays": "Eligible plays", "attempts": "Went for it", "conversions": "Converted",
        "go_rate": "Go-for-it rate", "conversion_rate": "Conversion rate",
    })
    st.dataframe(
        table, hide_index=True,
        column_config={
            "Go-for-it rate": st.column_config.NumberColumn(format="percent"),
            "Conversion rate": st.column_config.NumberColumn(format="percent"),
        },
    )

st.subheader("Go-for-it rate by distance and field position", anchor=False)
grid = summarize_decision_rates(shown, "distance", "field_position")
rates = grid["go_rate"].unstack().reindex(columns=list(FIELD_POSITION_GROUPS))
counts = grid["plays"].unstack().reindex(columns=list(FIELD_POSITION_GROUPS)).fillna(0).astype(int)
rates = rates.where(counts.ge(10))
heat = go.Figure(go.Heatmap(
    z=rates.to_numpy(dtype=float), x=list(rates.columns), y=[str(i) for i in rates.index],
    colorscale="Greens", zmin=0, zmax=1, colorbar=dict(title="Go rate", tickformat=".0%"),
    text=counts.to_numpy(), texttemplate="%{z:.0%}<br>n=%{text}",
    hovertemplate="%{y} yards, %{x}<br>Go rate %{z:.1%}<br>%{text} plays<extra></extra>",
))
heat.update_yaxes(title="Yards to gain", autorange="reversed", type="category")
heat.update_layout(height=380, margin=dict(t=10))
st.plotly_chart(heat, width="stretch", config={"displayModeBar": False})
st.caption("Cells with fewer than 10 plays are blank.")
