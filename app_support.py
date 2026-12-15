"""Cached data and model loaders shared by the Streamlit pages."""

from pathlib import Path

import pandas as pd
import streamlit as st

from fourth_down import fit_outcome_models, load_modeling_data
from fourth_down.models import out_of_season_decision_probabilities

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data/processed/fourth_down_modeling.parquet"
RATINGS_PATH = ROOT / "data/processed/team_strength.csv"
EMBEDDING_PATH = ROOT / "data/processed/rfphate_embedding.csv"
DEPLOYMENT_SEASONS = (2023, 2024, 2025)
BUILD_COMMAND = "uv run --locked python scripts/acquisition/build_modeling_data.py"


def require_data() -> None:
    """Stop the page with build instructions when the dataset is missing."""
    if not DATA_PATH.is_file():
        st.warning("Build the modeling dataset from the repository root, then reload this page.")
        st.code(BUILD_COMMAND, language="bash")
        st.stop()


@st.cache_data(show_spinner=False)
def plays() -> pd.DataFrame:
    """All eligible 2023–2025 regular-season fourth downs."""
    return load_modeling_data(DATA_PATH)


@st.cache_resource(show_spinner="Fitting outcome models (first load only)…")
def bundle():
    """Frozen outcome models refit on 2023–2025 after the 2025 evaluation."""
    return fit_outcome_models(plays(), seasons=DEPLOYMENT_SEASONS)


@st.cache_data(show_spinner="Estimating league-typical decisions (first load only)…")
def decision_probabilities() -> pd.DataFrame:
    """Out-of-season historical decision probabilities for every regulation play."""
    return out_of_season_decision_probabilities(plays())


@st.cache_data(show_spinner=False)
def latest_ratings() -> pd.DataFrame:
    """Each team's most recent pregame offense and defense EPA ratings."""
    ratings = pd.read_csv(RATINGS_PATH).dropna()
    latest = ratings.sort_values(["season", "week"]).groupby("team").tail(1)
    return latest.set_index("team").sort_index()


@st.cache_data(show_spinner=False)
def embedding() -> pd.DataFrame | None:
    """Precomputed RF-PHATE coordinates, or None when not generated."""
    return pd.read_csv(EMBEDDING_PATH) if EMBEDDING_PATH.is_file() else None
