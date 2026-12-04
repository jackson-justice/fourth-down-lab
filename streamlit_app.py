from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from fourth_down.decisions import (
    DISTANCE_GROUPS,
    eligible_decisions,
    summarize_go_for_it,
)
from fourth_down.join_team_strength import PFF_TEAM_CODES

DATA_PATH = Path(__file__).parent / "data/processed/fourth_down_with_team_strength.csv"

st.set_page_config(page_title="Fourth Down Lab", page_icon="🏈", layout="wide")
st.title("Go for it on fourth down?")
st.write("Compare how often NFL offenses went for it at different distances.")

if not DATA_PATH.is_file():
    st.warning("Build the joined dataset from the repository root, then reload this page.")
    st.code("uv run --locked python -m fourth_down.join_team_strength", language="bash")
    st.stop()

data = pd.read_csv(
    DATA_PATH, usecols=["season", "offense", "distance", "penalty", "go_for_it"]
)
plays = eligible_decisions(data)
plays["offense"] = plays["offense"].replace(PFF_TEAM_CODES)

with st.sidebar:
    season = st.selectbox("Season", ["All seasons", *sorted(plays["season"].unique())])
    offense = st.selectbox("Offense", ["All teams", *sorted(plays["offense"].unique())])

shown = plays
if season != "All seasons":
    shown = shown.loc[shown["season"].eq(season)]
if offense != "All teams":
    shown = shown.loc[shown["offense"].eq(offense)]
if shown.empty:
    st.info("No eligible plays match these filters. Choose another season or offense.")
    st.stop()

plays_column, attempts_column, rate_column = st.columns(3)
plays_column.metric("Fourth-down plays", f"{len(shown):,}")
attempts_column.metric("Went for it", f"{shown['go_for_it'].sum():,}")
rate_column.metric("Go-for-it rate", f"{shown['go_for_it'].mean():.1%}")

st.subheader("Go-for-it rate by yards to gain")
summary = summarize_go_for_it(shown)
figure = px.bar(
    summary,
    x="Yards to gain",
    y="rate",
    category_orders={"Yards to gain": list(DISTANCE_GROUPS)},
    labels={"rate": "Go-for-it rate", "attempts": "Went for it", "plays": "Fourth-down plays"},
    hover_data={"rate": ":.1%", "attempts": True, "plays": True},
    color_discrete_sequence=["#087F6B"],
)
figure.update_yaxes(tickformat=".0%", range=[0, 1])
figure.update_layout(height=370, margin=dict(l=0, r=8, t=12, b=0))
st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
st.caption(
    "Source is PFF play-by-play for the 2023–2025 regular seasons. "
    "Each rate divides go-for-it attempts by fourth-down plays with no recorded penalty "
    "in that distance group."
)

with st.expander("View counts by distance"):
    table = summary.assign(rate=summary["rate"].map("{:.1%}".format)).rename(
        columns={"plays": "Fourth-down plays", "attempts": "Went for it", "rate": "Go-for-it rate"}
    )
    st.dataframe(table, hide_index=True)
