"""Tests for field-position conventions, summaries, outcome models, and action values."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fourth_down import (
    PRE_PLAY_FEATURES,
    Situation,
    field_position_to_yardline_100,
    fit_outcome_models,
    football_field_figure,
    load_modeling_data,
    model_cohort,
    predict_actions,
    recommend,
    summarize_decision_rates,
    team_go_over_expected,
    wilson_interval,
    yardline_100_to_field_position,
)
from fourth_down.modeling_data import add_next_snap, classify_punts
from fourth_down.models import ACTIONS, EPA_COMPONENTS, outcome_subsets

DATA = Path(__file__).resolve().parents[1] / "data/processed/fourth_down_modeling.parquet"


# --- Field position -------------------------------------------------------

@pytest.mark.parametrize(("side", "yard", "expected"), [("own", 25, 75), ("opp", 25, 25), ("Own", 50, 50), ("opp", 1, 1)])
def test_field_position_round_trip(side, yard, expected):
    assert field_position_to_yardline_100(side, yard) == expected
    label = yardline_100_to_field_position(expected)
    assert label == "Midfield" if expected == 50 else label == f"{side.title()} {yard}"


@pytest.mark.parametrize(("side", "yard"), [("own", 0), ("opp", 51), ("home", 20)])
def test_field_position_rejects_invalid_inputs(side, yard):
    with pytest.raises(ValueError):
        field_position_to_yardline_100(side, yard)


def test_situation_validation_catches_impossible_states():
    assert Situation(ydstogo=10, yardline_100=5, qtr=2, quarter_seconds_remaining=100, score_differential=0).problems()
    assert Situation(ydstogo=1, yardline_100=40, qtr=5, quarter_seconds_remaining=100, score_differential=0).problems()
    assert Situation(ydstogo=0, yardline_100=40, qtr=1, quarter_seconds_remaining=100, score_differential=0).problems()
    with pytest.raises(ValueError):
        Situation(ydstogo=10, yardline_100=5, qtr=2, quarter_seconds_remaining=100, score_differential=0).to_frame()


def test_situation_frame_derives_consistent_features():
    frame = Situation(ydstogo=3, yardline_100=3, qtr=3, quarter_seconds_remaining=120, score_differential=-4).to_frame()
    row = frame.iloc[0]
    assert set(PRE_PLAY_FEATURES) <= set(frame.columns)
    assert row["goal_to_go"] == 1
    assert row["game_seconds_remaining"] == 120 + 900
    assert row["half_seconds_remaining"] == 120 + 900
    assert row["kick_distance"] == 20


# --- Dataset outcome labels -------------------------------------------------

def test_next_snap_and_punt_classification():
    pbp = pd.DataFrame({
        "game_id": ["g"] * 4, "play_id": [1, 2, 3, 4], "game_half": ["Half1"] * 4,
        "down": [4, np.nan, 1, 2], "posteam": ["A", None, "B", "B"], "yardline_100": [70, np.nan, 72, 70],
    })
    snapped = add_next_snap(pbp)
    assert snapped.loc[0, "next_posteam"] == "B"
    assert snapped.loc[0, "next_yardline_100"] == 72
    plays = snapped.loc[[0]].assign(decision="punt", defteam="B", touchdown=0, td_team=None)
    punts = classify_punts(plays)
    assert punts.loc[0, "punt_result"] == "opponent_ball"
    assert punts.loc[0, "punt_receiving_yardline_100"] == 72


def test_summary_denominators():
    plays = pd.DataFrame({
        "ydstogo": [1, 1, 1, 2], "decision": ["go_for_it", "punt", "go_for_it", "punt"],
        "converted": pd.array([1, None, 0, None], dtype="Int64"),
    })
    summary = summarize_decision_rates(plays, "ydstogo")
    assert summary.loc[1, "go_rate"] == pytest.approx(2 / 3)
    assert summary.loc[1, "conversion_rate"] == pytest.approx(0.5)
    assert pd.isna(summary.loc[2, "conversion_rate"])


def test_wilson_interval_bounds():
    lower, upper = wilson_interval([0, 5, 10], [10, 10, 10])
    assert np.all(lower >= 0) and np.all(upper <= 1) and np.all(lower <= upper)
    lower, upper = wilson_interval(0, 0)
    assert np.isnan(lower) and np.isnan(upper)


def test_team_go_over_expected_sums():
    plays = pd.DataFrame({"posteam": ["A", "A", "B", "B"], "decision": ["go_for_it", "punt", "punt", "punt"]})
    table = team_go_over_expected(plays, [0.5, 0.5, 0.5, 0.5])
    assert table.loc["A", "go_over_expected_pp"] == pytest.approx(0)
    assert table.loc["B", "go_over_expected_pp"] == pytest.approx(-50)


# --- Real data and fitted models ---------------------------------------------

@pytest.fixture(scope="module")
def plays():
    if not DATA.is_file():
        pytest.skip("Modeling dataset not built")
    return load_modeling_data(DATA)


@pytest.fixture(scope="module")
def bundle(plays):
    return fit_outcome_models(plays)


def test_dataset_labels_are_structurally_consistent(plays):
    go = plays["decision"].eq("go_for_it")
    fg = plays["decision"].eq("field_goal")
    punt = plays["decision"].eq("punt")
    assert plays["converted"].notna().equals(go)
    assert plays["fg_made"].notna().equals(fg)
    assert plays["punt_result"].notna().equals(punt)
    assert plays.loc[plays["punt_receiving_yardline_100"].notna(), "decision"].eq("punt").all()
    assert plays["yardline_100"].between(1, 99).all()
    assert not plays.duplicated(["game_id", "play_id"]).any()


def test_model_cohort_is_regulation_only(plays):
    cohort = model_cohort(plays)
    assert cohort["qtr"].between(1, 4).all()
    assert not ((cohort["score_differential"] <= -17) & (cohort["game_seconds_remaining"] <= 300)).any()


def test_training_never_uses_2025(bundle):
    assert set(bundle.training["season"]) == {2023, 2024}


def test_outcome_subsets_use_only_the_matching_action(plays):
    subsets = outcome_subsets(model_cohort(plays))
    assert subsets["conversion"][0]["decision"].eq("go_for_it").all()
    assert subsets["field_goal"][0]["decision"].eq("field_goal").all()
    assert subsets["punt_spot"][0]["decision"].eq("punt").all()


def test_predictions_are_bounded_and_combine_correctly(plays, bundle):
    sample = model_cohort(plays).sample(300, random_state=1)
    out = predict_actions(bundle, sample)
    for column in ("conversion_probability", "go_breakeven_probability"):
        assert out[column].between(0, 1).all()
    assert out["fg_probability"].dropna().between(0, 1).all()
    assert out["punt_spot"].between(1, 99).all()
    p = out["conversion_probability"]
    expected_go = p * out["epa_go_success"] + (1 - p) * out["epa_go_failure"]
    np.testing.assert_allclose(out["epa_go_for_it"], expected_go)
    shares = out[[c for c in out if c.startswith("historical_")]].sum(axis=1)
    np.testing.assert_allclose(shares, 1)
    assert set(EPA_COMPONENTS) <= {c.removeprefix("epa_") for c in out}


def test_field_goals_blank_beyond_observed_range(bundle):
    frame = Situation(ydstogo=5, yardline_100=70, qtr=2, quarter_seconds_remaining=500, score_differential=0).to_frame()
    out = predict_actions(bundle, frame).iloc[0]
    assert pd.isna(out["fg_probability"]) and pd.isna(out["epa_field_goal"])


def test_conversion_probability_falls_with_distance(bundle):
    frames = pd.concat([
        Situation(ydstogo=yards, yardline_100=50, qtr=2, quarter_seconds_remaining=500, score_differential=0).to_frame()
        for yards in (1, 2, 5, 10)
    ], ignore_index=True)
    probability = predict_actions(bundle, frames)["conversion_probability"].to_numpy()
    assert np.all(np.diff(probability) < 0)


def test_recommendation_requires_support_and_abstains_in_garbage_time(bundle):
    garbage = Situation(ydstogo=1, yardline_100=50, qtr=4, quarter_seconds_remaining=200, score_differential=-21)
    frame = garbage.to_frame()
    result = recommend(bundle, frame.iloc[0], predict_actions(bundle, frame).iloc[0])
    assert result["action"] is None

    usual = Situation(ydstogo=10, yardline_100=80, qtr=1, quarter_seconds_remaining=700, score_differential=0)
    frame = usual.to_frame()
    result = recommend(bundle, frame.iloc[0], predict_actions(bundle, frame).iloc[0])
    assert result["action"] in (None, *ACTIONS)
    assert all(result["support"][a] >= 10 for a in result["supported"])
    if result["action"] is not None:
        assert result["toss_up"] == (round(result["margin"], 2) < 0.2)


def test_field_figure_marks_scrimmage_and_line_to_gain():
    figure = football_field_figure(yardline_100=75, ydstogo=4, punt_spot=70, punt_range=(60, 80))
    lines = [s for s in figure.layout.shapes if s.type == "line" and s.line.width == 4]
    assert sorted(s.x0 for s in lines) == [35, 39]
