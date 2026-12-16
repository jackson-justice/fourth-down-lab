"""Select outcome models on 2024, then evaluate the frozen choices once on 2025.

Stage 1 fits every candidate on 2023 and scores it on 2024 (model selection).
Stage 2 refits the frozen selections in ``fourth_down.models.SELECTED_MODELS``
on 2023–2024 and scores them on 2025. Results are written to ``results/``.
"""

import argparse
from pathlib import Path

import pandas as pd

from fourth_down import (
    calibration_table,
    compare_candidates,
    evaluate_action_values,
    fit_outcome_models,
    model_cohort,
)
from fourth_down.features import TEST_SEASONS, TRAIN_SEASONS, VALIDATION_SEASONS
from fourth_down.models import SELECTED_MODELS, outcome_subsets


def selected_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the frozen candidate plus the baseline for every model."""
    def chosen(row):
        choice = SELECTED_MODELS["epa"].get(row["model"]) or SELECTED_MODELS.get(row["model"])
        return row["candidate"] == choice or row["candidate"] in {
            "base_rate", "mean_net_yards", "class_frequency", "mean",
        }
    return table.loc[table.apply(chosen, axis=1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/fourth_down_modeling.parquet"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plays = pd.read_parquet(args.data)
    pd.set_option("display.width", 160)

    validation = compare_candidates(plays, TRAIN_SEASONS, VALIDATION_SEASONS)
    validation.to_csv(args.output / "model_selection_2024.csv", index=False)
    print("Stage 1: train 2023, validate 2024 (all candidates)")
    print(validation.round(4).to_string(index=False))

    test = selected_rows(compare_candidates(plays, (*TRAIN_SEASONS, *VALIDATION_SEASONS), TEST_SEASONS))
    test.to_csv(args.output / "model_test_2025.csv", index=False)
    print("\nStage 2: train 2023–2024, evaluate 2025 (frozen choices and baselines)")
    print(test.round(4).to_string(index=False))

    bundle = fit_outcome_models(plays)
    actions = evaluate_action_values(bundle, plays.loc[plays["season"].isin(TEST_SEASONS)])
    actions.to_csv(args.output / "action_value_check_2025.csv", index=False)
    print("\nFactual action-value check on 2025 (predicted vs realized EPA of the action taken)")
    print(actions.round(3).to_string(index=False))

    cohort = outcome_subsets(model_cohort(plays.loc[plays["season"].isin(TEST_SEASONS)]))
    tables = []
    for name in ("conversion", "field_goal"):
        X, y = cohort[name]
        table = calibration_table(y, bundle.models[name].predict_proba(X)[:, 1], n_bins=8)
        tables.append(table.assign(model=name))
    pd.concat(tables).to_csv(args.output / "calibration_2025.csv", index=False)
    print(f"\nWrote results to {args.output}/")


if __name__ == "__main__":
    main()
