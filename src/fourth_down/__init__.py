"""Reusable code for the Fourth Down Lab NFL fourth-down analysis.

Main entry points, grouped by task:

* Data: ``load_modeling_data``, ``prepare_modeling_data``, ``PRE_PLAY_FEATURES``
* Field position: ``field_position_to_yardline_100``, ``yardline_100_to_field_position``
* Summaries: ``summarize_decision_rates``, ``group_field_position``, ``team_go_over_expected``
* Modeling: ``fit_outcome_models``, ``predict_actions``, ``recommend``, ``Situation``
* Evaluation: ``compare_candidates``, ``probability_metrics``, ``calibration_table``
* Visualization: ``football_field_figure``
"""

from fourth_down.decisions import (
    group_field_position,
    load_modeling_data,
    summarize_decision_rates,
    team_go_over_expected,
    wilson_interval,
)
from fourth_down.features import (
    Situation,
    add_model_features,
    field_position_to_yardline_100,
    model_cohort,
    yardline_100_to_field_position,
)
from fourth_down.field import football_field_figure
from fourth_down.modeling_data import (
    PRE_PLAY_FEATURES,
    audit_pff_crosswalk,
    prepare_modeling_data,
)
from fourth_down.models import (
    FourthDownModels,
    calibration_table,
    compare_candidates,
    evaluate_action_values,
    fit_outcome_models,
    predict_actions,
    probability_metrics,
    recommend,
    support_counts,
)

__all__ = [
    "PRE_PLAY_FEATURES", "FourthDownModels", "Situation", "add_model_features",
    "audit_pff_crosswalk", "calibration_table", "compare_candidates", "evaluate_action_values",
    "field_position_to_yardline_100", "fit_outcome_models", "football_field_figure",
    "group_field_position", "load_modeling_data", "model_cohort", "predict_actions",
    "prepare_modeling_data", "probability_metrics", "recommend", "summarize_decision_rates",
    "support_counts", "team_go_over_expected", "wilson_interval", "yardline_100_to_field_position",
]
