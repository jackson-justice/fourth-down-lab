"""RF-PHATE decision map of fourth-down situations."""

import plotly.express as px
import streamlit as st

from app_support import embedding

st.title("Decision map (RF-PHATE)", anchor=False)
st.caption(
    "Each point is a fourth down placed by RF-PHATE using proximities from a random forest trained to predict the "
    "historical decision. Nearby points are situations the forest treats as similar for that decision."
)
points = embedding()
if points is None:
    st.info("The embedding has not been generated. Run the optional RF-PHATE script described in the README.")
    st.code("uv run --locked --group rfphate python scripts/analysis/run_rfphate.py", language="bash")
    st.stop()

COLOR = {
    "Actual decision": "decision", "Yards to gain": "ydstogo", "Yards to opponent goal": "yardline_100",
    "Score margin": "score_differential", "Seconds left in game": "game_seconds_remaining",
    "Neighbor agreement": "neighbor_majority_share",
}
a, b = st.columns(2)
color = a.selectbox("Color by", list(COLOR), key="map_color")
split = b.segmented_control(
    "Plays", ["development 2023–2024", "projected 2025"], default="development 2023–2024", key="map_split",
)
shown = points.loc[points["split"].eq(split or "development 2023–2024")]
column = COLOR[color]
if shown[column].isna().all():
    st.info("Neighbor agreement is computed for the development sample only.")
    st.stop()
figure = px.scatter(
    shown, x="rfphate_1", y="rfphate_2", color=column, opacity=0.7,
    color_discrete_map={"go_for_it": "#2e7d32", "punt": "#1565c0", "field_goal": "#ef6c00"},
    color_continuous_scale="Viridis" if column != "neighbor_majority_share" else "RdYlGn",
    hover_data={"posteam": True, "ydstogo": True, "yardline_100": True, "score_differential": True,
                "qtr": True, "decision": True, "rfphate_1": False, "rfphate_2": False},
    labels={column: color},
)
figure.update_traces(marker=dict(size=5))
figure.update_layout(height=560, xaxis_title="RF-PHATE 1", yaxis_title="RF-PHATE 2", margin=dict(t=10))
st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})

dev = points.loc[points["split"].str.startswith("development")]
contested = dev.loc[dev["neighbor_majority_share"].lt(0.6)]
st.subheader("Where coaches disagree", anchor=False)
st.markdown(
    f"{len(contested):,} of {len(dev):,} sampled development plays ({len(contested) / len(dev):.0%}) have no decision "
    "chosen by at least 60% of their 25 nearest neighbors on the map. Typical situations:"
)
st.dataframe(
    contested[["ydstogo", "yardline_100", "score_differential", "game_seconds_remaining"]]
    .describe().loc[["25%", "50%", "75%"]]
    .rename(columns={"ydstogo": "Yards to gain", "yardline_100": "Yards to opponent goal",
                     "score_differential": "Score margin", "game_seconds_remaining": "Seconds left"}),
)
st.caption(
    "The forest was trained on the decision labels, so separation by decision is built in and is not evidence of natural "
    "clusters. Strong agreement means coaches were consistent, not that they were right."
)
