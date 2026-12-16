# Fourth Down Lab

BYU STAT 386 final project by Jackson Justice and Bryson Evans. We built a custom dataset of every eligible NFL fourth down from the 2023–2025 regular seasons, studied how teams choose among going for it, punting, and kicking a field goal, and turned the results into a tablet-friendly decision-support app.

- **Project website (start here):** <https://jackson-justice.github.io/fourth-down-lab/>
- **Streamlit app:** <https://fourth-down-lab-stat386.streamlit.app>
- **Repository:** <https://github.com/jackson-justice/fourth-down-lab>

Research questions:

1. How do NFL fourth-down decisions change with yards to gain, field position, score, quarter, and team?
2. Which teams go for it more often in comparable situations?
3. How do fourth-down conversion rates differ across situations?

## Requirements

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12 or newer. uv installs Python 3.12 (pinned in `.python-version`) and the exact dependency versions in `uv.lock`.
- [Quarto](https://quarto.org/docs/get-started/) 1.10 or newer, only needed to render the website.
- Internet access, only needed to rebuild the data from nflverse or to install the optional RF-PHATE dependency. No credentials or environment variables are needed.

## Quick start

```sh
git clone https://github.com/jackson-justice/fourth-down-lab.git
cd fourth-down-lab
uv sync --locked
uv run --locked python -c "import fourth_down; print(fourth_down.__file__)"
uv run --locked python -m pytest -q
uv run --locked streamlit run streamlit_app.py
```

`uv sync` creates `.venv`, installs Python 3.12 if needed, and installs the `fourth_down` package in editable mode with the `dev` group (pytest and the Jupyter kernel Quarto uses). The import check should print a path ending in `src/fourth_down/__init__.py`. The test suite should report all tests passing. The app opens at <http://localhost:8501>. Press Ctrl+C to stop it.

## Package

`src/fourth_down/` is the installable package. The analysis scripts, the app, the tests, and the website import it.

| Module | Responsibility |
|---|---|
| `modeling_data.py` | Build and validate the analysis dataset from nflverse play-by-play. Includes the optional PFF audit. |
| `team_strength.py`, `join_team_strength.py` | Pregame team ratings from earlier weeks plus a previous-season prior. |
| `features.py` | Field-position convention, `Situation` input validation, model cohort, temporal splits. |
| `decisions.py` | Data loading, decision and conversion summaries, Wilson intervals, team go-over-expected. |
| `models.py` | Conversion, field-goal, punt-spot, EPA, and decision models. Also model selection, prediction, recommendation, and evaluation. |
| `field.py` | Plotly football-field diagram. |

Field position everywhere is `yardline_100`, the yards to the opponent's goal line (75 = own 25).

```python
from fourth_down import Situation, fit_outcome_models, load_modeling_data, predict_actions, recommend

plays = load_modeling_data()
models = fit_outcome_models(plays, seasons=(2023, 2024))
frame = Situation(ydstogo=2, yardline_100=38, qtr=3, quarter_seconds_remaining=390, score_differential=0).to_frame()
prediction = predict_actions(models, frame).iloc[0]
print(recommend(models, frame.iloc[0], prediction))
```

See the [package reference](https://jackson-justice.github.io/fourth-down-lab/reference.html) and the [tutorial](https://jackson-justice.github.io/fourth-down-lab/tutorial.html).

## Reproduce the results

Run every command from the repository root, in order. Steps 1–2 are optional, because their outputs are committed.

| Step | Command | Output |
|---|---|---|
| 1. Team ratings (downloads nflverse 2022–2025, ~2 min) | `uv run --locked python scripts/acquisition/build_team_strength.py` | `data/processed/team_strength.csv` |
| 2. Analysis dataset (downloads nflverse 2023–2025 snapshots into `data/raw/` on first run) | `uv run --locked python scripts/acquisition/build_modeling_data.py` | `data/processed/fourth_down_modeling.parquet` (11,074 plays from 816 games) |
| 3. Short-yardage comparison (2023–2024, game bootstrap) | `uv run --locked python scripts/analysis/compare_short_yardage.py` | Printed tables |
| 4. Model selection on 2024 and frozen evaluation on 2025 (~1 min) | `uv run --locked python scripts/analysis/evaluate_models.py` | `results/model_selection_2024.csv`, `results/model_test_2025.csv`, `results/calibration_2025.csv`, `results/action_value_check_2025.csv` |
| 5. RF-PHATE embedding (optional, ~1 min) | `uv sync --locked --group rfphate` then `uv run --locked --group rfphate python scripts/analysis/run_rfphate.py` | `data/processed/rfphate_embedding.csv` |
| 6. Tests | `uv run --locked python -m pytest -q` | All tests pass |
| 7. Website, with the report and tutorial executing live (~1 min) | `uv run --locked quarto render website` | `website/_site/` |
| 8. App | `uv run --locked streamlit run streamlit_app.py` | Local app |

**Versions and seeds.** The models use `random_state=42`. Splits are by season: train 2023, validate 2024, test 2025, and the app refits on all three. The nflverse snapshots were retrieved December 10, 2026; the build prints SHA-256 hashes so you can compare them with the [data page](https://jackson-justice.github.io/fourth-down-lab/data.html). If nflverse revises a release, rebuilt numbers can differ slightly.

**RF-PHATE.** The optional `rfphate` group installs the upstream package pinned to commit `461a8058` from GitHub. The website and app read the committed CSV, so they do not need it. After step 5, run `uv sync --locked` to return to the default environment. Re-running step 5 regenerates the embedding from the fixed seed, but the coordinates can differ slightly across platforms.

**Bryson's original model.** `scripts/analysis/model_conversion_probability.py` is the first tuned random-forest conversion experiment. It uses a random 80/20 game split across all seasons, so it is kept as history. The temporal comparison in step 4 supersedes it.

## Data

| Path | Contents | Status |
|---|---|---|
| `data/raw/` | nflverse play-by-play snapshots (`play_by_play_YYYY.parquet`), downloaded by step 2. The optional PFF audit writes its crosswalk here. | Raw, not committed |
| `data/processed/data_complete.csv` | Anonymized, trimmed PFF fourth-down export (shared with permission), used only by the optional audit | Source, committed |
| `data/processed/team_strength.csv` | Pregame team ratings | Prepared, committed |
| `data/processed/fourth_down_modeling.parquet` | **Main analysis dataset**, one row per eligible fourth-down snap | Prepared, committed |
| `data/processed/rfphate_embedding.csv` | RF-PHATE coordinates for a fixed-seed sample | Generated, committed |
| `results/` | Model selection and evaluation tables | Generated, committed |

The full data dictionary, exclusions, collection dates, and hashes are on the [data page](https://jackson-justice.github.io/fourth-down-lab/data.html). Sources: [nflverse play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp) under [CC BY 4.0](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md). `data/processed/data_complete.csv` is an anonymized, trimmed PFF export included with permission. It is used only by the optional audit below and is not needed by any public step.

<details>
<summary>Optional PFF audit</summary>

```sh
uv run --locked python scripts/acquisition/build_modeling_data.py --pff data/processed/data_complete.csv
uv run --locked python -m fourth_down.join_team_strength   # legacy PFF join; reads data/processed/data_complete.csv
```

The audit writes `data/raw/pff_nflverse_crosswalk.parquet`, which stays local.
</details>

## Website

The Quarto source is in `website/` (`index.qmd`, `report.qmd`, `tutorial.qmd`, `reference.qmd`, `data.qmd`). `uv run --locked quarto render website` executes the report and tutorial with the project environment. To publish to GitHub Pages from a clean, committed `main`:

```sh
uv run --locked quarto publish gh-pages website
```

This renders the site and pushes it to the `gh-pages` branch. In the repository's settings, under Pages, set the source to the `gh-pages` branch.

## Deploying the app

On [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository with:

- branch `main`
- main file `streamlit_app.py`
- Python 3.12 under Advanced settings
- custom subdomain `fourth-down-lab-stat386` (deployed at <https://fourth-down-lab-stat386.streamlit.app/>)

Dependencies come from `uv.lock`, with `requirements.txt` (exported by `uv export --no-dev`) as a fallback. That file installs the package with `-e .`. The app reads only committed files under `data/processed/` and `results/`, and it fits its models when it first starts (about 10 seconds).

## Repository layout

```
app_pages/, app_support.py, streamlit_app.py   Streamlit app (multipage)
data/processed/                                Prepared and generated data (committed)
docs/                                          Internal planning: proposal, meeting notes, plan, checklist
results/                                       Model evaluation tables
scripts/acquisition/, scripts/analysis/        Data-building and analysis commands
src/fourth_down/                               Python package
tests/                                         pytest suite
website/                                       Quarto website source
```

Internal planning documents in `docs/` are separate from the published website: the [proposal](docs/proposal.md), the [project description](docs/project-description.pdf), [meeting notes](docs/meeting-notes.md), the [implementation plan](docs/implementation-plan.md), and the [completion checklist](docs/completion-checklist.md).

## Known limitations

Expected points are not win probability, so treat late, close-game recommendations with caution. Each action's value is learned only from plays where teams chose that action, so options with few comparable attempts are not estimated. Full discussion is in the [technical report](https://jackson-justice.github.io/fourth-down-lab/report.html#limitations).
