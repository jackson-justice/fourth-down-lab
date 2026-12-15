"""Embed fourth-down situations with RF-PHATE from a decision-trained random forest.

Requires the optional dependency group (pinned upstream commit):

    uv sync --locked --group rfphate
    uv run --locked --group rfphate python scripts/analysis/run_rfphate.py

The forest learns the historical decision (go for it, punt, field goal) from
pre-snap features on a fixed-seed sample of 2023–2024 regulation plays. RF-GAP
proximities from that forest define the RF-PHATE embedding. A 2025 sample is
projected with ``transform`` (features only, no labels). Because the decision
label shapes the geometry, separation by decision is expected by construction
and is not evidence of naturally occurring clusters.

Writes ``data/processed/rfphate_embedding.csv`` for the report and app, which
read the CSV and do not need the optional dependency.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors

from fourth_down import load_modeling_data, model_cohort
from fourth_down.models import DECISION_FEATURES

KEEP = [
    "game_id", "play_id", "season", "posteam", "decision", "converted", "ydstogo", "yardline_100",
    "score_differential", "qtr", "game_seconds_remaining", "half_seconds_remaining",
]


def neighborhood_agreement(embedding: np.ndarray, decisions: pd.Series, k: int) -> pd.DataFrame:
    """Share of each point's k nearest embedded neighbors that made each decision."""
    _, index = NearestNeighbors(n_neighbors=k + 1).fit(embedding).kneighbors(embedding)
    neighbor_labels = decisions.to_numpy()[index[:, 1:]]
    shares = {f"neighbor_share_{d}": (neighbor_labels == d).mean(axis=1) for d in ("go_for_it", "punt", "field_goal")}
    frame = pd.DataFrame(shares)
    frame["neighbor_majority_share"] = frame.max(axis=1)
    return frame


def main() -> None:
    from rfphate import RFPHATE  # Optional dependency.

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/processed/rfphate_embedding.csv"))
    parser.add_argument("--sample", type=int, default=3000, help="Development plays to embed")
    parser.add_argument("--projected", type=int, default=1000, help="2025 plays to project")
    parser.add_argument("--neighbors", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cohort = model_cohort(load_modeling_data(args.data))
    development = cohort.loc[cohort["season"].isin((2023, 2024))]
    # Stratify the sample by decision so its mix matches the development data.
    sample = development.groupby("decision", group_keys=False).sample(
        frac=args.sample / len(development), random_state=args.seed
    )
    projected = cohort.loc[cohort["season"].eq(2025)].sample(args.projected, random_state=args.seed)

    forest = RandomForestClassifier(
        n_estimators=500, min_samples_leaf=5, max_features="sqrt", random_state=args.seed, n_jobs=-1,
    )
    model = RFPHATE(
        forest=forest, random_state=args.seed, n_jobs=1,
        proximity_params={"weight_scheme": "gap"}, phate_params={"n_components": 2},
    )
    start = time.perf_counter()
    X = sample[list(DECISION_FEATURES)].to_numpy(dtype=float)
    embedding = model.fit_transform(X, sample["decision"].to_numpy(), force_symmetric=True, adjust_diagonal=True)
    projection = model.transform(projected[list(DECISION_FEATURES)].to_numpy(dtype=float))
    print(f"Embedded {len(sample):,} and projected {len(projected):,} plays in {time.perf_counter() - start:.0f}s")

    dev = sample[KEEP].reset_index(drop=True).assign(split="development 2023–2024")
    dev[["rfphate_1", "rfphate_2"]] = np.asarray(embedding)
    dev = dev.join(neighborhood_agreement(np.asarray(embedding), dev["decision"], args.neighbors))
    out = projected[KEEP].reset_index(drop=True).assign(split="projected 2025")
    out[["rfphate_1", "rfphate_2"]] = np.asarray(projection)
    result = pd.concat([dev, out], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")
    print(dev["neighbor_majority_share"].describe().round(3).to_string())


if __name__ == "__main__":
    main()
