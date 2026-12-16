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
| Models trained on regulation plays with Bryson's garbage-time filter applied (drop trailing by 17+ with ≤5 min left) | Regulation-only per plan; garbage-time decisions are EPA-irrelevant. |
| App trains frozen models at startup from the committed parquet (cached) | Avoids pickle/sklearn version issues on hosting. |
| Field convention: `yardline_100` = yards to opponent goal line everywhere; UI converts "Own/Opp N" | Matches nflverse. |

## Key verified results (Dec 15)

- 2024 selection: conversion logistic (distance, field position, goal-to-go) log loss 0.639 beat Bryson's RF 0.659 and balanced RF 0.664; FG logistic in distance; punt spline; decision RF (acc 0.886).
- 2025 holdout (trained 2023–24): conversion log loss 0.646 vs base 0.685 (AUC 0.66); FG 0.357 vs 0.403 (AUC 0.75); punt MAE 6.5 vs 7.3 yd; decision acc 0.89 vs 0.49.
- Factual action-value check: mean predicted ≈ realized (within 0.07); play-level RMSE ≈ constant baseline (plays are very noisy).
- 4th&1 vs 4th&2: go rate 71% vs 42%, conversion 70% vs 61%; EPA advantage of going ≈ +0.50 vs +0.54 — EPA does not explain the gap.
- Team go-over-expected: DET +8.6 pp most aggressive; SEA −5.0 pp.
- RF-PHATE (3,000 dev + 1,000 projected 2025, 29 s): 8% of plays in contested neighborhoods (<60% agreement), around opp 35, ~3 yards.

## Status

| Item | Status |
| --- | --- |
| Dataset extended with FG result and punt receiving spot | done, verified (11,074 rows unchanged) |
| Package: features, models, field figure, summaries | done |
| Model evaluation (2024 select, 2025 final) | done (`results/`) |
| Decision RF + RF-PHATE | done (pinned commit, optional group) |
| Streamlit decision assistant + explorer + teams + map + methods | done; AppTest + live server checked |
| pytest tests | 32 passing |
| Quarto site: home, report, reference, tutorial, data | renders locally with live execution |
| README + requirements.txt for hosting | done |
| Fresh-clone verification | see final report |
| Deployment | PR #5 merged to main; Streamlit app live at https://fourth-down-lab-stat386.streamlit.app/; site publish pending |

## Final review (Dec 15, evening)

- Contributions and AI disclosure finalized with Jackson (both members used Claude Code, ChatGPT, and Codex; Bryson's provenance review, consultation, docs, and review added).
- PFF export `data_complete.csv` stays tracked; Jackson confirmed sharing permission. Public workflow verified without it (tests pass, identical dataset hash).
- Citations verified via Crossref/publisher: Romer 2006, PHATE 2019, RF-GAP 2023 (TPAMI 45(9)), RF-PHATE paper (Nat. Comput. Sci. 6(7):732–752, 2026).
- EPA check: nflverse nets out the post-score kickoff (made FG EPA + EP ≈ 2.05). Break-even now uses supported kicks only; EPA-gap analysis restricted to supported situations.
- Link check: internal links/anchors OK; GitHub raw/tree 404s resolve after merge to main; DOI links block bots; Streamlit app deployed at the `fourth-down-lab-stat386` subdomain; all links updated (Dec 15).

## Remaining (deployment, needs Jackson)

1. ~~Push branch, merge to main.~~ Done (PR #5).
2. ~~Streamlit Community Cloud.~~ Done: https://fourth-down-lab-stat386.streamlit.app/
3. Merge `update-app-url` (new app URL, AI disclosure naming Claude Code, ChatGPT, and Codex).
4. `uv run --locked quarto publish gh-pages website`; Pages source = gh-pages.
5. Tag final commit; submit Pages URL.
