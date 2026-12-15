# Final completion checklist (internal)

Internal resume file for the `final-project-completion` branch. Not part of the published site.
Due: December 16, 2026, 11:59 p.m. Update the status column as work is verified.

## Audit summary (Dec 15)

- Branch `final-project-completion` = `main` + Bryson's `6b9cdb3` (conversion RF script). All other branches are merged.
- Done before this pass: nflverse build (`scripts/acquisition/build_modeling_data.py`), team strength, PFF crosswalk audit, short-yardage comparison script, Streamlit EDA prototype, unittest-style tests.
- Bryson's `scripts/analysis/model_conversion_probability.py`: RF conversion model with a random 80/20 *game* split pooling 2023–2025 (so 2025 influenced his exploratory AUC of 0.67) and `class_weight="balanced"` (distorts calibrated probabilities). Kept as-is for history; the package reuses its feature list and forest design.
- No FG or punt model existed; dataset lacked FG result and punt landing spot.
- **Flag for Jackson:** `data/processed/data_complete.csv` (PFF-derived export) is tracked in the public repo. Confirm redistribution permission or `git rm --cached` it (history still contains it).

## Major decisions

| Decision | Rationale |
| --- | --- |
| Temporal split 2023 train / 2024 validate / refit 2023–24 / evaluate 2025 once | Agreed plan; 2025 not used for selection in this pass, but it was not untouched (data QA, Bryson's random split). |
| Action value = expected nflverse EPA from offense perspective; go = p·E[EPA|convert] + (1−p)·E[EPA|fail]; FG = q·E[EPA|make] + (1−q)·E[EPA|miss]; punt = E[EPA|punt] | EPA already nets out pre-snap EP and includes points scored, so no double counting. Punt regression of realized EPA averages over the punt outcome distribution (blocks, returns, touchbacks). |
| Models trained on regulation plays, excluding Bryson's garbage-time filter (trail by 17+ with ≤5 min left) | Regulation-only per plan; garbage-time decisions are EPA-irrelevant. |
| App trains frozen models at startup from the committed parquet (cached) | Avoids pickle/sklearn version issues on hosting. |
| Field convention: `yardline_100` = yards to opponent goal line everywhere; UI converts "Own/Opp N" | Matches nflverse. |

## Status

| Item | Status |
| --- | --- |
| Dataset extended with FG result and punt receiving spot | todo |
| Package: features, models, field figure, summaries | todo |
| Model evaluation (2024 select, 2025 final) | todo |
| Decision RF + RF-PHATE | todo |
| Streamlit decision assistant + explorer | todo |
| pytest tests | todo |
| Quarto site: home, report, reference, tutorial, data | todo |
| README + requirements for hosting | todo |
| Fresh-clone verification | todo |
| Deployment (needs Jackson: push, Pages, Streamlit Cloud) | blocked on approval |
