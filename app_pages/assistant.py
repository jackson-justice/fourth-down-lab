"""Decision assistant: expected EPA of each fourth-down option."""

import pandas as pd
import streamlit as st

from app_support import bundle, latest_ratings, plays, require_data
from fourth_down import (
    Situation,
    football_field_figure,
    predict_actions,
    recommend,
    wilson_interval,
)
from fourth_down.models import ACTION_LABELS, ACTIONS, MIN_SUPPORT

st.title("Fourth-down decision assistant", anchor=False)
st.caption(
    "Expected points added (EPA) for each option, estimated from 2023–2025 NFL regular-season plays. "
    "A planning aid, not a substitute for coaching judgment."
)
require_data()

FIELD_SPOTS = [f"Own {y}" for y in range(1, 50)] + ["50"] + [f"Opp {y}" for y in range(49, 0, -1)]
CLOCK = [f"{s // 60}:{s % 60:02d}" for s in range(900, -1, -15)]


def spot_to_yardline_100(spot: str) -> int:
    if spot == "50":
        return 50
    side, yard = spot.split()
    return 100 - int(yard) if side == "Own" else int(yard)


with st.container(border=True):
    spot = st.select_slider("Ball on", FIELD_SPOTS, value="Own 45", key="spot")
    left, middle, right = st.columns(3)
    ydstogo = left.number_input("Yards to gain", min_value=1, max_value=99, value=2, step=1, key="ydstogo")
    score = middle.number_input(
        "Score margin (your team minus opponent)", min_value=-50, max_value=50, value=0, step=1, key="score",
    )
    qtr = right.segmented_control("Quarter", [1, 2, 3, 4], default=2, key="qtr", width="stretch")
    clock = st.select_slider("Time left in quarter", CLOCK, value="8:00", key="clock")
    with st.expander("Matchup and timeouts (used only for the 'what coaches usually do' estimate)"):
        ratings = latest_ratings()
        teams = ["League average", *ratings.index]
        a, b = st.columns(2)
        offense = a.selectbox("Offense", teams, key="offense")
        defense = b.selectbox("Defense", teams, key="defense")
        c, d, e = st.columns(3)
        own_timeouts = c.segmented_control("Your timeouts", [0, 1, 2, 3], default=3, key="own_to")
        opp_timeouts = d.segmented_control("Opponent timeouts", [0, 1, 2, 3], default=3, key="opp_to")
        home = e.toggle("Your team is at home", value=True, key="home")
        st.caption(
            "Ratings are each team's latest pregame EPA per play from the repository's team-strength table. "
            "Validation showed team ratings did not improve conversion predictions, so the outcome models ignore them."
        )

yardline_100 = spot_to_yardline_100(spot)
minutes, seconds = (int(x) for x in clock.split(":"))
situation = Situation(
    ydstogo=int(ydstogo), yardline_100=yardline_100, qtr=int(qtr or 0),
    quarter_seconds_remaining=60 * minutes + seconds, score_differential=int(score),
    posteam_timeouts_remaining=int(own_timeouts if own_timeouts is not None else 3),
    defteam_timeouts_remaining=int(opp_timeouts if opp_timeouts is not None else 3),
    offense_is_home=int(home),
    offensive_epa_per_play=0.0 if offense == "League average" else float(ratings.at[offense, "offensive_epa_per_play"]),
    defensive_epa_allowed_per_play=(
        0.0 if defense == "League average" else float(ratings.at[defense, "defensive_epa_allowed_per_play"])
    ),
)
if problems := situation.problems():
    for problem in problems:
        st.error(problem, icon=":material/error:")
    st.stop()

frame = situation.to_frame()
models = bundle()
prediction = predict_actions(models, frame).iloc[0]
result = recommend(models, frame.iloc[0], prediction)
support = result["support"]
punt_ok = "punt" in result["supported"]

st.plotly_chart(
    football_field_figure(
        yardline_100, ydstogo,
        punt_spot=prediction["punt_spot"] if punt_ok else None,
        punt_range=(prediction["punt_spot_p10"], prediction["punt_spot_p90"]) if punt_ok else None,
        offense="Your end zone" if offense == "League average" else offense,
        defense="Opponent" if defense == "League average" else defense,
    ),
    width="stretch", config={"displayModeBar": False, "staticPlot": True},
)

action = result["action"]
if action is None:
    st.warning(
        "Not enough comparable historical evidence to compare the options here. See the notes below.",
        title="No recommendation", icon=":material/help:",
    )
elif result["toss_up"]:
    st.info(
        f"{ACTION_LABELS[action]} rates slightly higher, by {result['margin']:.2f} expected points. "
        "Treat this as a coin flip and decide on game context.",
        title="Toss-up", icon=":material/balance:",
    )
else:
    st.success(
        f"{ACTION_LABELS[action]} is worth about {result['margin']:.2f} more expected points than the next-best option.",
        title=f"Expected points favor: {ACTION_LABELS[action]}", icon=":material/check_circle:",
    )

cards = st.columns(3)
details = {
    "go_for_it": f"Conversion probability {prediction['conversion_probability']:.0%}",
    "field_goal": (
        f"Make probability {prediction['fg_probability']:.0%} ({yardline_100 + 17}-yard try)"
        if pd.notna(prediction["fg_probability"]) else f"{yardline_100 + 17}-yard try is beyond the data"
    ),
    "punt": (
        f"Opponent likely starts near their own {100 - prediction['punt_spot']:.0f}"
        if prediction["punt_spot"] > 50 else f"Opponent likely starts near your {prediction['punt_spot']:.0f}"
    ),
}
for card, option in zip(cards, ACTIONS):
    with card.container(border=True, height="stretch"):
        value = prediction[f"epa_{option}"]
        is_supported = option in result["supported"]
        st.metric(
            ACTION_LABELS[option],
            f"{value:+.2f} EPA" if pd.notna(value) and is_supported else "Not estimated",
        )
        st.caption(details[option] if option != "punt" or punt_ok else "Too few comparable punts")
        st.caption(f"{support[option]} comparable attempts, 2023–2025")

st.subheader("Why", anchor=False)
breakeven = prediction["go_breakeven_probability"]
attempts, made = support["go_for_it"], support["go_conversions"]
lines = []
if pd.notna(breakeven) and result["supported"] and "go_for_it" in result["supported"]:
    lines.append(
        f"Going for it beats the best kick in expected points when the conversion probability exceeds "
        f"**{breakeven:.0%}**. The model estimates **{prediction['conversion_probability']:.0%}**."
    )
if attempts:
    lo, hi = wilson_interval(made, attempts)
    lines.append(
        f"In comparable attempts (similar distance, within 10 yards of this spot), teams converted "
        f"**{made} of {attempts}** ({made / attempts:.0%}, 95% interval {float(lo):.0%}–{float(hi):.0%})."
    )
shares = {a: prediction[f"historical_{a}_share"] for a in ACTIONS}
lines.append(
    "A league-typical coach in this situation historically chooses: "
    + ", ".join(f"{ACTION_LABELS[a].lower()} {shares[a]:.0%}" for a in ACTIONS)
    + ". Historical behavior is not the same as the best choice."
)
for line in lines:
    st.markdown(f"- {line}")
for note in result["notes"]:
    if not note.startswith("Toss-up"):  # Already shown in the recommendation box.
        st.warning(note, icon=":material/warning:")

with st.expander("How the numbers are calculated and what they leave out"):
    st.markdown(
        f"""
- **EPA** is the change in expected points from the offense's point of view, using nflverse's expected-points model.
  Positive values mean the option leaves the offense better off than before the snap, on average.
- **Go for it** = P(convert) × average EPA after a conversion + P(fail) × average EPA after a failure.
  **Field goal** = P(make) × EPA of a make + P(miss) × EPA of a miss. **Punt** = average EPA of all punts from
  this spot, including touchbacks, returns, blocks, and muffs.
- The outcome models were chosen with 2023 training and 2024 validation, checked once on 2025, and refit on all three seasons.
- Options with fewer than {MIN_SUPPORT} comparable historical attempts are shown as not estimated and are excluded.
- **Expected points are not win probability.** Late in close games, the clock and score matter more than points; use this as one input.
- Estimates come from what teams chose to do. Teams that went for it may have had reasons (personnel, matchup, weather)
  the model cannot see, so values for rarely chosen options are less certain.
"""
    )
