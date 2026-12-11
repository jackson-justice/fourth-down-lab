from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fourth_down import group_field_position, summarize_decision_rates
from fourth_down.decisions import FIELD_POSITION_GROUPS
from fourth_down.modeling_data import DEVELOPMENT_SEASONS

DATA_PATH = Path(__file__).parent / "data/processed/fourth_down_modeling.parquet"
DISTANCE_GROUPS = ("1", "2", "3–6", "7–10", "11+")

st.set_page_config(page_title="Fourth Down Lab", page_icon="🏈", layout="wide")
st.title("Go for it on fourth down?")
st.write("Explore NFL regular-season decisions and conversion rates from 2023–2024.")

if not DATA_PATH.is_file():
    st.warning("Build the modeling dataset from the repository root, then reload this page.")
    st.code("uv run --locked python scripts/acquisition/build_modeling_data.py", language="bash")
    st.stop()

plays = pd.read_parquet(
    DATA_PATH,
    columns=["season", "posteam", "ydstogo", "yardline_100", "decision", "converted"],
    filters=[("season", "in", list(DEVELOPMENT_SEASONS))],
)
plays["field_position"] = group_field_position(plays["yardline_100"])
plays["distance"] = pd.cut(
    plays["ydstogo"], [0, 1, 2, 6, 10, float("inf")], labels=DISTANCE_GROUPS,
)

with st.sidebar:
    season = st.selectbox("Season", ["All seasons", *sorted(plays["season"].unique())])
    offense = st.selectbox("Offense", ["All teams", *sorted(plays["posteam"].unique())])
    field_position = st.selectbox("Field position", ["All field positions", *FIELD_POSITION_GROUPS])

shown = plays
if season != "All seasons":
    shown = shown.loc[shown["season"].eq(season)]
if offense != "All teams":
    shown = shown.loc[shown["posteam"].eq(offense)]
if field_position != "All field positions":
    shown = shown.loc[shown["field_position"].eq(field_position)]
if shown.empty:
    st.info("No eligible fourth downs match these filters.")
    st.stop()

summary = summarize_decision_rates(shown, "distance")
attempts = summary["attempts"].sum()
conversions = summary["conversions"].sum()

plays_column, attempts_column, go_column, conversion_column = st.columns(4)
plays_column.metric("Eligible fourth downs", f"{len(shown):,}")
attempts_column.metric("Went for it", f"{attempts:,}")
go_column.metric("Go-for-it rate", f"{attempts / len(shown):.1%}")
conversion_column.metric(
    "Conversion rate", f"{conversions / attempts:.1%}" if attempts else "No attempts",
)

st.subheader("Rates by yards to gain")
figure = go.Figure()
for name, rate, numerator, denominator, detail in (
    ("Go-for-it rate", "go_rate", "attempts", "plays", "went for it out of %{customdata[1]} plays"),
    ("Conversion rate", "conversion_rate", "conversions", "attempts", "converted out of %{customdata[1]} attempts"),
):
    figure.add_bar(
        x=summary.index.to_list(),
        y=summary[rate].to_numpy(dtype=float, na_value=float("nan")),
        name=name,
        customdata=summary[[numerator, denominator]].to_numpy(dtype=int),
        hovertemplate=f"%{{y:.1%}}<br>%{{customdata[0]}} {detail}<extra>{name}</extra>",
    )
figure.update_xaxes(title="Yards to gain", type="category", categoryorder="array", categoryarray=DISTANCE_GROUPS)
figure.update_yaxes(title="Rate", tickformat=".0%", range=[0, 1.05])
figure.update_layout(barmode="group", height=360, legend={"orientation": "h"})
st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
st.caption(
    "Go-for-it rate uses all eligible plays. Conversion rate uses only the plays teams chose to attempt. "
    "Groups with zero attempts have no conversion estimate."
)

with st.expander("View counts by distance"):
    table = summary.rename_axis("Yards to gain").reset_index().rename(columns={
        "plays": "Eligible plays", "attempts": "Went for it", "conversions": "Converted",
        "go_rate": "Go-for-it rate", "conversion_rate": "Conversion rate",
    })
    for column in ("Go-for-it rate", "Conversion rate"):
        table[column] = table[column].map(lambda rate: f"{rate:.1%}" if pd.notna(rate) else "—")
    st.dataframe(table, hide_index=True)
