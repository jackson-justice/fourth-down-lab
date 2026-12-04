# fourth-down-lab

BYU STAT 386 final project by Jackson Justice and Bryson Evans. We’re studying NFL fourth-down decisions using PFF play-by-play data from the 2023–2025 seasons and team-strength metrics built from nflverse data.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root. The project defaults to Python 3.12.

``` sh
uv sync --locked
uv run --locked python -c "import fourth_down; print(fourth_down.__file__)"
```

The second command should print a path ending in `src/fourth_down/__init__.py`. Use `uv add` to add dependencies as the project needs them, and commit `pyproject.toml` and `uv.lock` together when dependencies change.

## Repository structure

| Path | Contents |
|------------------------------------|------------------------------------|
| `data/raw/` | Local source files, including restricted PFF exports. Git ignores the contents. |
| `data/processed/` | Cleaned datasets and derived metrics that can be shared. |
| `scripts/acquisition/` | Scripts for obtaining source data, including nflverse inputs. |
| `notebooks/` | Exploratory data analysis. |
| `src/fourth_down/` | Reusable Python code, including team-strength calculations as they develop. |
| `tests/` | Tests for reusable code. |

Commit processed datasets only when their sources permit redistribution. Keep restricted PFF inputs and restricted derivatives local under `data/raw/`.

## Team strength

From the repository root, run `uv run --locked python scripts/acquisition/build_team_strength.py` to build `data/processed/team_strength.csv`.

The table has one row per `season`, `week`, and nflverse `team` for the 2023–2025 regular seasons, including bye weeks. Offensive EPA per play averages EPA on the team's runs and passes. Defensive EPA allowed per play averages EPA on opponents' runs and passes against the team.

Week 1 starts with each team's EPA per play from the previous regular season. For each rating, the calculation scales last season's total EPA and eligible play count to two average games for that team. It then adds plays from completed weeks of the current season and divides the combined EPA by the combined play count. The prior's weight falls as current-season plays accumulate. The 2022 nflverse data supplies the 2023 baseline.

Source data comes from the [nflverse play-by-play release](https://github.com/nflverse/nflverse-data/releases/tag/pbp) under [CC BY 4.0](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md). The table aggregates those plays into pregame team ratings.

## Join fourth-down plays with team strength

From the repository root, run `uv run --locked python -m fourth_down.join_team_strength`. This reads `data_complete.csv` and `team_strength.csv` in `data/processed/` and writes `fourth_down_with_team_strength.csv` there. The generated CSV stays local and can be rebuilt from the tracked inputs.

The join keeps regular-season plays and adds the offense's EPA per play and the opposing defense's EPA allowed per play. It matches on season, week, and team after normalizing zero-padded weeks and PFF's team codes for Arizona, Baltimore, Cleveland, and Houston. It preserves the original play fields in the output.

## Streamlit prototype

From the repository root, build the joined dataset and launch the app.

```sh
uv sync --locked
uv run --locked python -m fourth_down.join_team_strength
uv run --locked streamlit run streamlit_app.py
```

Filter by season or offense to see how often teams went for it at different distances. The prototype uses regular-season plays with no recorded penalty. Hover over the bars or open the counts table to see the sample sizes. Keep the terminal running while you use the app and press Ctrl+C there to stop it.

## Project planning and documentation

Internal planning and course reference materials live in `docs/`, separate from the future Quarto website.

- [Original submitted proposal](docs/proposal.md)
- [Official STAT 386 final project description (PDF)](docs/project-description.pdf)
- [Consultation notes with Dr. Kerby](docs/meeting-notes.md)
- [December 4 progress update](docs/progress-update.md)
