"""Outcome models, expected-EPA action values, and model evaluation.

The decision aid combines three outcome models with realized-EPA regressions:

* ``conversion``: P(convert | go for it, pre-snap state), fit on actual attempts.
* ``field_goal``: P(make | field-goal attempt, kick distance), fit on actual kicks.
* ``punt_spot``: the receiving team's starting ``yardline_100`` after a punt.
* ``epa``: mean realized nflverse EPA within each outcome (go success, go
  failure, made field goal, missed or blocked field goal) and for punts overall.

Action values are expected EPA from the offense's perspective:

* go = p * E[EPA | converted] + (1 - p) * E[EPA | failed]
* field goal = q * E[EPA | made] + (1 - q) * E[EPA | missed]
* punt = E[EPA | punt], which averages over every recorded punt result,
  including touchbacks, returns, blocks, muffs, and return touchdowns.

nflverse EPA already subtracts the pre-snap expected points and adds any points
scored on the play, so the three values share one baseline and no points are
counted twice. Each regression only learns from plays where that action was
chosen, so values for rarely chosen actions rely on extrapolation; the support
counts returned by :func:`predict_actions` make that visible.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from fourth_down.features import (
    TEST_SEASONS,
    TRAIN_SEASONS,
    VALIDATION_SEASONS,
    is_garbage_time,
    model_cohort,
    temporal_split,
)
from fourth_down.modeling_data import PRE_PLAY_FEATURES

SEED = 42
ACTIONS = ("go_for_it", "field_goal", "punt")
ACTION_LABELS = {"go_for_it": "Go for it", "field_goal": "Field goal", "punt": "Punt"}
CONVERSION_FEATURES = tuple(PRE_PLAY_FEATURES)  # Bryson's twelve pre-snap features.
DECISION_FEATURES = (*PRE_PLAY_FEATURES, "half_seconds_remaining")
EPA_FEATURES = ("yardline_100", "ydstogo", "half_seconds_remaining")
EPA_COMPONENTS = ("go_success", "go_failure", "fg_made", "fg_missed", "punt")
MIN_SUPPORT = 10  # Comparable historical attempts needed before an action is recommended.
CLOSE_CALL_EPA = 0.2  # Gap (points) below which the top two actions are called a toss-up.


# ---------------------------------------------------------------------------
# Candidate model families
# ---------------------------------------------------------------------------

def _columns(columns, transformer="passthrough"):
    return ColumnTransformer([("x", transformer, list(columns))])


def _spline_then_scale(spline_col, linear_cols, n_knots=5):
    return ColumnTransformer([
        ("spline", SplineTransformer(n_knots=n_knots, degree=3), [spline_col]),
        ("linear", StandardScaler(), list(linear_cols)),
    ])


class MeanNetPunt(BaseEstimator, RegressorMixin):
    """Baseline punt model: every punt gains the training-sample mean net yards."""

    def fit(self, X, y):
        self.mean_net_ = float(np.mean(np.asarray(y) - (100 - X["yardline_100"].to_numpy())))
        return self

    def predict(self, X):
        return np.clip(100 - X["yardline_100"].to_numpy() + self.mean_net_, 1, 99)


def conversion_candidates(seed: int = SEED) -> dict:
    """Candidate classifiers for P(convert | attempt). All accept a full feature frame."""
    forest = dict(n_estimators=500, min_samples_leaf=20, max_features=0.6, random_state=seed, n_jobs=-1)
    return {
        "base_rate": Pipeline([("x", _columns(["ydstogo"])), ("m", DummyClassifier(strategy="prior"))]),
        "logistic_distance": Pipeline([
            ("x", ColumnTransformer([
                ("logyds", FunctionTransformer(np.log, feature_names_out="one-to-one"), ["ydstogo"]),
                ("lin", "passthrough", ["yardline_100", "goal_to_go"]),
            ])),
            ("scale", StandardScaler()),
            ("m", LogisticRegression(max_iter=1000)),
        ]),
        "logistic_all_features": Pipeline([
            ("x", ColumnTransformer([
                ("logyds", FunctionTransformer(np.log, feature_names_out="one-to-one"), ["ydstogo"]),
                ("lin", "passthrough", [c for c in CONVERSION_FEATURES if c != "ydstogo"]),
            ])),
            ("scale", StandardScaler()),
            ("m", LogisticRegression(max_iter=1000)),
        ]),
        "random_forest": Pipeline([
            ("x", _columns(CONVERSION_FEATURES)), ("m", RandomForestClassifier(**forest)),
        ]),
        "random_forest_balanced": Pipeline([
            ("x", _columns(CONVERSION_FEATURES)),
            ("m", RandomForestClassifier(**forest, class_weight="balanced")),
        ]),
    }


def field_goal_candidates(seed: int = SEED) -> dict:
    """Candidate classifiers for P(make | attempt) from kick distance."""
    return {
        "base_rate": Pipeline([("x", _columns(["kick_distance"])), ("m", DummyClassifier(strategy="prior"))]),
        "logistic_distance": Pipeline([
            ("x", _columns(["kick_distance"])), ("scale", StandardScaler()),
            ("m", LogisticRegression(max_iter=1000)),
        ]),
        "logistic_spline": Pipeline([
            ("x", ColumnTransformer([("s", SplineTransformer(n_knots=4, degree=3), ["kick_distance"])])),
            ("m", LogisticRegression(max_iter=1000)),
        ]),
    }


def punt_spot_candidates(seed: int = SEED) -> dict:
    """Candidate regressors for the receiving team's starting ``yardline_100``."""
    return {
        "mean_net_yards": MeanNetPunt(),
        "spline_field_position": Pipeline([
            ("x", ColumnTransformer([("s", SplineTransformer(n_knots=5, degree=3), ["yardline_100"])])),
            ("m", LinearRegression()),
        ]),
        "gradient_boosting": Pipeline([
            ("x", _columns(["yardline_100", "ydstogo", "half_seconds_remaining", "score_differential"])),
            ("m", HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40, random_state=seed,
            )),
        ]),
    }


def epa_candidates(seed: int = SEED) -> dict:
    """Candidate regressors for mean realized EPA within an outcome."""
    return {
        "mean": Pipeline([("x", _columns(["yardline_100"])), ("m", DummyRegressor())]),
        "spline_linear": Pipeline([
            ("x", _spline_then_scale("yardline_100", ["ydstogo", "half_seconds_remaining"])),
            ("m", LinearRegression()),
        ]),
        "gradient_boosting": Pipeline([
            ("x", _columns(EPA_FEATURES)),
            ("m", HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40, random_state=seed,
            )),
        ]),
    }


def decision_candidates(seed: int = SEED) -> dict:
    """Candidate three-class classifiers of the historical coaching decision."""
    return {
        "class_frequency": Pipeline([("x", _columns(["ydstogo"])), ("m", DummyClassifier(strategy="prior"))]),
        "multinomial_logistic": Pipeline([
            ("x", _spline_then_scale("yardline_100", [c for c in DECISION_FEATURES if c != "yardline_100"])),
            ("m", LogisticRegression(max_iter=2000)),
        ]),
        "random_forest": Pipeline([
            ("x", _columns(DECISION_FEATURES)),
            ("m", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1,
            )),
        ]),
    }


# Frozen after the 2023 -> 2024 comparison (scripts/analysis/evaluate_models.py).
# Each choice had the best 2024 log loss or RMSE, except field_goal, where the
# spline's 0.004 log-loss gain did not justify a non-monotone distance curve.
SELECTED_MODELS = {
    "conversion": "logistic_distance",
    "field_goal": "logistic_distance",
    "punt_spot": "spline_field_position",
    "decision": "random_forest",
    "epa": {
        "go_success": "gradient_boosting",
        "go_failure": "gradient_boosting",
        "fg_made": "spline_linear",
        "fg_missed": "mean",
        "punt": "spline_linear",
    },
}


# ---------------------------------------------------------------------------
# Training subsets
# ---------------------------------------------------------------------------

def outcome_subsets(cohort: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Return ``(X, y)`` for every outcome model from a model cohort."""
    go = cohort.loc[cohort["decision"].eq("go_for_it")]
    fg = cohort.loc[cohort["decision"].eq("field_goal")]
    punt = cohort.loc[cohort["decision"].eq("punt")]
    landed = punt.loc[punt["punt_receiving_yardline_100"].notna()]
    return {
        "conversion": (go, go["converted"].astype(int)),
        "field_goal": (fg, fg["fg_made"].astype(int)),
        "punt_spot": (landed, landed["punt_receiving_yardline_100"].astype(float)),
        "decision": (cohort, cohort["decision"].astype(str)),
        "go_success": (go.loc[go["converted"].eq(1)], go.loc[go["converted"].eq(1), "observed_epa"]),
        "go_failure": (go.loc[go["converted"].eq(0)], go.loc[go["converted"].eq(0), "observed_epa"]),
        "fg_made": (fg.loc[fg["fg_made"].eq(1)], fg.loc[fg["fg_made"].eq(1), "observed_epa"]),
        "fg_missed": (fg.loc[fg["fg_made"].eq(0)], fg.loc[fg["fg_made"].eq(0), "observed_epa"]),
        "punt": (punt, punt["observed_epa"]),
    }


CANDIDATES = {
    "conversion": conversion_candidates,
    "field_goal": field_goal_candidates,
    "punt_spot": punt_spot_candidates,
    "decision": decision_candidates,
    **{component: epa_candidates for component in EPA_COMPONENTS},
}
KIND = {
    "conversion": "binary", "field_goal": "binary", "decision": "multiclass",
    "punt_spot": "regression", **{component: "regression" for component in EPA_COMPONENTS},
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def probability_metrics(y_true, probability) -> dict:
    """Log loss, Brier score, ROC-AUC, and calibration-in-the-large for binary outcomes."""
    y_true = np.asarray(y_true, dtype=int)
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    both = len(np.unique(y_true)) == 2
    return {
        "n": len(y_true),
        "observed_rate": y_true.mean(),
        "mean_predicted": probability.mean(),
        "log_loss": log_loss(y_true, probability, labels=[0, 1]),
        "brier": brier_score_loss(y_true, probability),
        "roc_auc": roc_auc_score(y_true, probability) if both else np.nan,
    }


def multiclass_metrics(y_true, probabilities: np.ndarray, classes) -> dict:
    """Multiclass log loss and accuracy for decision models."""
    predicted = np.asarray(classes)[np.argmax(probabilities, axis=1)]
    return {
        "n": len(y_true),
        "log_loss": log_loss(y_true, probabilities, labels=list(classes)),
        "accuracy": accuracy_score(y_true, predicted),
    }


def regression_metrics(y_true, predicted) -> dict:
    """Mean absolute error, root mean squared error, and R² for continuous outcomes."""
    return {
        "n": len(y_true),
        "mae": mean_absolute_error(y_true, predicted),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predicted))),
        "r2": r2_score(y_true, predicted),
    }


def calibration_table(y_true, probability, n_bins: int = 10) -> pd.DataFrame:
    """Group predictions into quantile bins and compare mean predicted vs. observed rates."""
    frame = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(probability, dtype=float)})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), q=min(n_bins, len(frame)), labels=False)
    table = frame.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
    table["standard_error"] = np.sqrt(table["observed_rate"] * (1 - table["observed_rate"]) / table["n"])
    return table.reset_index(drop=True)


def _score(kind, model, X, y) -> dict:
    if kind == "binary":
        return probability_metrics(y, model.predict_proba(X)[:, 1])
    if kind == "multiclass":
        return multiclass_metrics(y, model.predict_proba(X), model.classes_)
    return regression_metrics(y, model.predict(X))


def compare_candidates(
    plays: pd.DataFrame,
    train_seasons=TRAIN_SEASONS,
    eval_seasons=VALIDATION_SEASONS,
    models=None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Fit every candidate on ``train_seasons`` and score it on ``eval_seasons``.

    ``plays`` is the modeling dataset; the regulation, non-garbage-time cohort is
    applied here. Returns one row per (model, candidate) with metrics. Use the
    default 2023 -> 2024 split for model selection; do not select on 2025.
    """
    cohort = model_cohort(plays)
    train = outcome_subsets(temporal_split(cohort, train_seasons))
    test = outcome_subsets(temporal_split(cohort, eval_seasons))
    rows = []
    for name in models or CANDIDATES:
        for candidate, estimator in CANDIDATES[name](seed).items():
            fitted = clone(estimator).fit(*train[name])
            rows.append({
                "model": name, "candidate": candidate, "n_train": len(train[name][1]),
                **_score(KIND[name], fitted, *test[name]),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fitted bundle and predictions
# ---------------------------------------------------------------------------

@dataclass
class FourthDownModels:
    """Fitted outcome models plus the training rows used for support counts."""

    models: dict
    training: pd.DataFrame
    seasons: tuple
    punt_residual_quantiles: dict = field(default_factory=dict)
    max_kick_distance: float = 0.0


def fit_outcome_models(
    plays: pd.DataFrame, seasons=(*TRAIN_SEASONS, *VALIDATION_SEASONS), selection=None, seed: int = SEED,
) -> FourthDownModels:
    """Fit the selected outcome, EPA, and decision models on ``seasons``.

    Defaults to 2023–2024, the development seasons, so 2025 remains an
    out-of-sample evaluation season. Pass ``seasons=(2023, 2024, 2025)`` to fit a
    deployment model on every season after evaluation.
    """
    selection = selection or SELECTED_MODELS
    cohort = temporal_split(model_cohort(plays), seasons)
    subsets = outcome_subsets(cohort)
    fitted = {}
    for name in ("conversion", "field_goal", "punt_spot", "decision", *EPA_COMPONENTS):
        choice = selection["epa"][name] if name in EPA_COMPONENTS else selection[name]
        fitted[name] = clone(CANDIDATES[name](seed)[choice]).fit(*subsets[name])
    X_punt, y_punt = subsets["punt_spot"]
    residuals = y_punt.to_numpy() - fitted["punt_spot"].predict(X_punt)
    return FourthDownModels(
        models=fitted,
        training=cohort[[
            "season", "yardline_100", "ydstogo", "decision", "converted", "fg_made", "kick_distance",
            "observed_epa",
        ]],
        seasons=tuple(seasons),
        punt_residual_quantiles={q: float(np.quantile(residuals, q)) for q in (0.1, 0.5, 0.9)},
        max_kick_distance=float(subsets["field_goal"][0]["kick_distance"].max()),
    )


def support_counts(training: pd.DataFrame, yardline_100: float, ydstogo: float) -> dict:
    """Count comparable historical plays for each action.

    Go for it: attempts within 10 yards of field position and a similar distance
    (exact for 1 yard, otherwise within 25% of the distance). Kicks: attempts
    within 5 yards of field position. Also returns the comparable go-for-it
    conversions and all comparable plays (used for historical choice rates).
    """
    near10 = (training["yardline_100"] - yardline_100).abs().le(10)
    near5 = (training["yardline_100"] - yardline_100).abs().le(5)
    tolerance = 0 if ydstogo <= 1 else max(1, round(0.25 * ydstogo))
    similar_distance = (training["ydstogo"] - ydstogo).abs().le(tolerance)
    go = training["decision"].eq("go_for_it") & near10 & similar_distance
    return {
        "go_for_it": int(go.sum()),
        "go_conversions": int(training.loc[go, "converted"].sum()),
        "field_goal": int((training["decision"].eq("field_goal") & near5).sum()),
        "punt": int((training["decision"].eq("punt") & near5).sum()),
        "comparable_plays": int((near5 & similar_distance).sum()),
    }


def predict_actions(bundle: FourthDownModels, situations: pd.DataFrame) -> pd.DataFrame:
    """Predict outcome probabilities and expected EPA of each action.

    ``situations`` needs the pre-snap features plus ``half_seconds_remaining``
    and ``kick_distance`` (see :func:`fourth_down.add_model_features`). Returns
    one row per situation. ``epa_*`` columns are expected EPA in points from the
    offense's perspective; ``fg`` values are missing beyond the longest kick in
    the training data. ``go_breakeven_probability`` is the conversion
    probability at which going for it ties the best kicking option.
    """
    m = bundle.models
    out = pd.DataFrame(index=situations.index)
    out["conversion_probability"] = m["conversion"].predict_proba(situations)[:, 1]
    out["fg_probability"] = m["field_goal"].predict_proba(situations)[:, 1]
    spot = m["punt_spot"].predict(situations)
    q = bundle.punt_residual_quantiles
    out["punt_spot"] = np.clip(spot, 1, 99)
    out["punt_spot_p10"] = np.clip(spot + q.get(0.1, 0), 1, 99)
    out["punt_spot_p90"] = np.clip(spot + q.get(0.9, 0), 1, 99)
    for component in EPA_COMPONENTS:
        out[f"epa_{component}"] = m[component].predict(situations)

    p, k = out["conversion_probability"], out["fg_probability"]
    out["epa_go_for_it"] = p * out["epa_go_success"] + (1 - p) * out["epa_go_failure"]
    out["epa_field_goal"] = k * out["epa_fg_made"] + (1 - k) * out["epa_fg_missed"]
    in_range = situations["kick_distance"].le(bundle.max_kick_distance)
    out.loc[~in_range, ["fg_probability", "epa_field_goal"]] = np.nan

    best_kick = out[["epa_field_goal", "epa_punt"]].max(axis=1)
    spread = out["epa_go_success"] - out["epa_go_failure"]
    out["go_breakeven_probability"] = ((best_kick - out["epa_go_failure"]) / spread).clip(0, 1)

    decision = m["decision"]
    for label, column in zip(decision.classes_, decision.predict_proba(situations).T):
        out[f"historical_{label}_share"] = column
    return out


def recommend(bundle: FourthDownModels, situation_row: pd.Series, prediction: pd.Series) -> dict:
    """Turn one prediction row into a recommendation with explicit caveats.

    Returns ``action`` (or ``None`` when the evidence is insufficient), the EPA
    ``margin`` over the next-best supported action, ``toss_up`` (margin, rounded
    to 0.01 points, below ``CLOSE_CALL_EPA``), ``go_breakeven`` (conversion
    probability at which going for it ties the best *supported* kick), ``support``
    counts, ``supported`` actions, and a list of ``notes`` explaining every caveat.
    """
    notes = []
    support = support_counts(bundle.training, situation_row["yardline_100"], situation_row["ydstogo"])
    values = {a: prediction[f"epa_{a}"] for a in ACTIONS}
    supported = [a for a in ACTIONS if pd.notna(values[a]) and support[a] >= MIN_SUPPORT]
    for action in ACTIONS:
        if pd.isna(values[action]):
            notes.append(f"{ACTION_LABELS[action]}: beyond the longest attempted kick in the training data.")
        elif support[action] < MIN_SUPPORT:
            notes.append(
                f"{ACTION_LABELS[action]}: only {support[action]} comparable historical attempts; "
                "its estimate is an extrapolation and is excluded from the recommendation."
            )
    garbage = bool(is_garbage_time(situation_row["score_differential"], situation_row["game_seconds_remaining"]))
    late_close = situation_row["game_seconds_remaining"] <= 300 and abs(situation_row["score_differential"]) <= 8
    if garbage:
        notes.append("Trailing by 17+ with five minutes or less: outside the model cohort, where points matter less than time.")
    if late_close:
        notes.append("Late, one-score game: win probability, not expected points, is the better objective here.")

    kicks = [values[a] for a in ("field_goal", "punt") if a in supported]
    spread = prediction["epa_go_success"] - prediction["epa_go_failure"]
    go_breakeven = (
        float(np.clip((max(kicks) - prediction["epa_go_failure"]) / spread, 0, 1)) if kicks and spread > 0 else np.nan
    )
    if garbage or "go_for_it" not in supported or len(supported) < 2:
        return {
            "action": None, "margin": np.nan, "toss_up": False, "go_breakeven": go_breakeven,
            "support": support, "supported": supported, "notes": notes,
        }
    ranked = sorted(supported, key=lambda a: values[a], reverse=True)
    margin = values[ranked[0]] - values[ranked[1]]
    toss_up = round(margin, 2) < CLOSE_CALL_EPA
    if toss_up:
        notes.append(
            f"Toss-up: the top two options differ by {margin:.2f} expected points, "
            f"less than the {CLOSE_CALL_EPA:.2f} threshold we treat as meaningful."
        )
    return {
        "action": ranked[0], "margin": margin, "toss_up": toss_up, "go_breakeven": go_breakeven,
        "support": support, "supported": supported, "notes": notes,
    }


def evaluate_action_values(bundle: FourthDownModels, plays: pd.DataFrame) -> pd.DataFrame:
    """Compare predicted EPA of the action actually taken with realized EPA.

    This checks only the factual action (the outcome of untaken actions is never
    observed). Returns per-action mean predicted and realized EPA and RMSE, with
    a mean-only baseline fit on the bundle's training seasons.
    """
    cohort = model_cohort(plays)
    predictions = predict_actions(bundle, cohort)
    rows = []
    for action in ACTIONS:
        taken = cohort["decision"].eq(action)
        if action == "field_goal":
            taken &= predictions["epa_field_goal"].notna()
        realized = cohort.loc[taken, "observed_epa"]
        predicted = predictions.loc[taken, f"epa_{action}"]
        baseline = bundle.training.loc[bundle.training["decision"].eq(action), "observed_epa"].mean()
        rows.append({
            "action": action, "n": int(taken.sum()),
            "mean_predicted_epa": predicted.mean(), "mean_realized_epa": realized.mean(),
            "rmse_model": float(np.sqrt(np.mean((realized - predicted) ** 2))),
            "rmse_action_mean": float(np.sqrt(np.mean((realized - baseline) ** 2))),
        })
    return pd.DataFrame(rows)


def out_of_season_decision_probabilities(plays: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Historical decision probabilities for each regulation play, fit without its season.

    For each season, the selected decision model is trained on the other seasons
    and predicts that season, so no play's own label informs its estimate. The
    model has no team identity, which makes it a league-typical benchmark for
    :func:`fourth_down.team_go_over_expected`. Returns the cohort rows with
    ``p_go_for_it``, ``p_field_goal``, and ``p_punt`` columns.
    """
    cohort = model_cohort(plays)
    parts = []
    for season in sorted(cohort["season"].unique()):
        train = cohort.loc[cohort["season"].ne(season)]
        test = cohort.loc[cohort["season"].eq(season)]
        model = clone(decision_candidates(seed)[SELECTED_MODELS["decision"]])
        model.fit(train, train["decision"].astype(str))
        probabilities = pd.DataFrame(
            model.predict_proba(test), index=test.index, columns=[f"p_{c}" for c in model.classes_]
        )
        parts.append(test.join(probabilities))
    return pd.concat(parts).loc[cohort.index]
