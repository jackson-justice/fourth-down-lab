"""Tune and evaluate a fourth-down conversion probability model.

Uses only actual go-for-it attempts. Entire games are assigned to either the
training/tuning set or the final holdout set to avoid within-game leakage.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

FEATURES = (
    "ydstogo", "yardline_100", "goal_to_go", "qtr", "quarter_seconds_remaining",
    "game_seconds_remaining", "score_differential", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "offense_is_home", "offensive_epa_per_play",
    "defensive_epa_allowed_per_play",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/fourth_down_modeling.parquet"))
    parser.add_argument("--holdout-size", type=float, default=0.2)
    parser.add_argument("--garbage-margin", type=int, default=17,
                        help="Exclude plays when the offense trails by this many points or more.")
    parser.add_argument("--garbage-seconds", type=int, default=300,
                        help="Apply the trailing-margin exclusion only inside this many game seconds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenarios", type=Path,
        help="Optional CSV of situations to score; include one row per scenario and all model feature columns.",
    )
    args = parser.parse_args()

    data = pd.read_parquet(args.data)
    data = data.loc[data["decision"].eq("go_for_it") & data["converted"].notna()].copy()
    # Obvious garbage time: a team trailing by 17+ with five minutes or less.
    garbage = (data["score_differential"] <= -args.garbage_margin) & (
        data["game_seconds_remaining"] <= args.garbage_seconds
    )
    data = data.loc[~garbage].copy()
    if data[list(FEATURES)].isna().any().any() or data["converted"].nunique() != 2:
        raise ValueError("Expected complete features and both conversion outcomes after filtering")

    X, y, games = data[list(FEATURES)], data["converted"].astype(int), data["game_id"]
    split = GroupShuffleSplit(n_splits=1, test_size=args.holdout_size, random_state=args.seed)
    train_idx, test_idx = next(split.split(X, y, groups=games))
    x_train, x_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = games.iloc[train_idx]

    model = RandomForestClassifier(random_state=args.seed, n_jobs=-1, class_weight="balanced")
    search = RandomizedSearchCV(
        model,
        {
            "n_estimators": [300, 500, 800],
            "max_depth": [None, 6, 10, 16],
            "min_samples_leaf": [5, 10, 20, 40],
            "max_features": [0.6, 0.8, 1.0],
        },
        n_iter=24,
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=5),
        random_state=args.seed,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train, groups=g_train)
    probabilities = search.best_estimator_.predict_proba(x_test)[:, 1]
    print(f"Rows retained: {len(data):,}; removed as garbage time: {int(garbage.sum()):,}")
    print(f"Training games: {games.iloc[train_idx].nunique():,}; holdout games: {games.iloc[test_idx].nunique():,}")
    print(f"Best tuning log loss: {-search.best_score_:.4f}")
    print(f"Holdout Brier score: {brier_score_loss(y_test, probabilities):.4f}")
    print(f"Holdout log loss: {log_loss(y_test, probabilities):.4f}")
    print(f"Holdout ROC AUC: {roc_auc_score(y_test, probabilities):.4f}")
    print(f"Best parameters: {search.best_params_}")
    if args.scenarios is not None:
        scenarios = pd.read_csv(args.scenarios)
        missing = sorted(set(FEATURES) - set(scenarios.columns))
        if missing:
            raise ValueError(f"Scenario CSV is missing feature columns: {missing}")
        if scenarios[list(FEATURES)].isna().any().any():
            raise ValueError("Scenario CSV has missing feature values")
        scenarios["predicted_conversion_probability"] = search.best_estimator_.predict_proba(
            scenarios[list(FEATURES)]
        )[:, 1]
        print("Scenario predictions:")
        print(scenarios.to_string(index=False))


if __name__ == "__main__":
    main()
