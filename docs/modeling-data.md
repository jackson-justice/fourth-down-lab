# Fourth-down modeling dataset

The published data dictionary is `website/data.qmd`; this file records build provenance.

The unit of observation is an eligible fourth-down snap in a 2023–2025 NFL regular-season game. The build uses nflverse play-by-play records and the repository's pregame EPA ratings. The optional PFF crosswalk audits source agreement and remains local. The public build uses the same eligibility rules and produces the same analysis rows with or without that audit.

## Reproduce the build

Run from the repository root.

```sh
uv sync --locked
uv run --locked python scripts/acquisition/build_modeling_data.py
```

The script downloads missing nflverse snapshots to `data/raw/`, reuses local copies on subsequent runs, and writes `data/processed/fourth_down_modeling.parquet`. The tracked `team_strength.csv` uses prior-season and completed-week nflverse records. See the [team-strength method and rebuild command](../README.md#team-strength). The play-by-play snapshots were retrieved December 10, 2026. The release assets can be revised upstream. Compare the hashes printed by the build to identify the inputs used here. [nflverse PBP release](https://github.com/nflverse/nflverse-data/releases/tag/pbp), [source license](https://github.com/nflverse/nflverse-data/blob/main/LICENSE.md), and [field definitions](https://nflfastr.com/reference/fast_scraper.html).

The app reads the [prepared Parquet snapshot](../data/processed/fourth_down_modeling.parquet) directly. The snapshot's SHA-256 is `569261e1cafaac4ffedb89b229b2e6dedc2870c31d7e7d5abdb31c37cac4cf78`.

| Build input | SHA-256 |
| --- | --- |
| `play_by_play_2023.parquet` | `110cff7521eb00d6c93b9b9fce34676687158b069e917b93943518fd8b0db053` |
| `play_by_play_2024.parquet` | `01c6467c21672ef192dcd1cff42604be378dcda4fa7476f3d0f7c0e509775a3f` |
| `play_by_play_2025.parquet` | `4137176d4fd558c95a9d857509452ac22c1b3d043a963471aff5fb66c666c7ce` |
| `team_strength.csv` | `fa19a433ab16309bf8e31d3359de5fc6a50c0dfac5453887efbb35bd8de9f3a5` |

Collaborators who have access to the PFF snapshot can run the additional check using the current repository path or a local copy.

```sh
uv run --locked python scripts/acquisition/build_modeling_data.py --pff data/processed/data_complete.csv
```

The script writes `data/raw/pff_nflverse_crosswalk.parquet` with source IDs, raw action codes, penalty flags, and the clock, distance, and field-position differences. It matches normalized season, week, home and away teams, and GSIS play ID. Date, quarter, possession, defense, and pre-play scores serve as independent match checks. Game IDs are one-to-one between sources. Matching all 12,259 regular-season PFF rows left 222 nflverse-only records, all coded as `no_play`. All 11,074 output rows have PFF matches and agree on the retained action. Clock differs on 1,383 matched rows, with a maximum absolute difference of 9 seconds. Distance and field position each differ on two rows. Keep the nflverse pre-play values consistently. PFF records a penalty on 116 retained rows, which supports a local sensitivity analysis. Keep the PFF snapshot and crosswalk out of the public data release unless redistribution permission is confirmed.

## Eligibility and label verification

Of 12,481 nflverse regular-season fourth-down records, the first filter removes 815 records with a different play type, including no-plays and kneels. It removes another 587 run, pass, punt, or field-goal records with a penalty, deleted play, or aborted snap. The build requires a positive distance. Three kick breakdowns and two intentional safeties remained coded as runs and were excluded after review. Preserve observed blocked kicks and misses when the kick was recorded as attempted. Intentional fakes that tried to gain a first down count as go-for-it plays. The clean-snap definition limits how broadly action-value estimates can be interpreted, especially if pre-kick breakdowns or late-game alternatives matter.

| Game and play ID | Reviewed exclusion |
| --- | --- |
| `2023_13_IND_TEN`, `3541` | Ryan Stonehouse was hit before punting and fumbled. [Colts recap](https://www.colts.com/news/titans-week-13-blocked-punts-gardner-minshew-will-levis-game-recap) |
| `2023_14_CAR_NO`, `1533` | Johnny Hekker was hit before punting and fumbled. [Panthers recap](https://www.panthers.com/news/punt-turned-touchdown-among-the-catastrophic-mistakes) |
| `2023_18_HOU_IND`, `4064` | Cameron Johnston deliberately took a safety in the final seconds. [Game recap](https://thecomeback.com/nfl/colts-dropped-fourth-down-pass-texans.html) |
| `2025_04_PHI_TB`, `4548` | Braden Mann deliberately took a safety as time expired. [Buccaneers recap](https://www.buccaneers.com/news/chase-mclaughlins-long-range-heroics-make-nfl-history-data-crunch) |
| `2025_13_NYG_NE`, `1460` | Younghoe Koo missed the ball and holder Jamie Gillan tried to salvage the play. [Giants recap](https://www.giants.com/news/instant-analysis-giants-fall-to-patriots-33-15) |

The action flags agree with the play-type classification throughout the retained cohort. For every go-for-it row, one of `fourth_down_converted` and `fourth_down_failed` is set, corroborated by the recorded first down or offensive touchdown. Two plays gained at least the listed distance but ended in a lost fumble (`2023_02_CLE_PIT`, `946`, and `2023_12_CLE_DEN`, `765`). Both correctly carry failure labels. No eligible rows have missing pre-play features or observed EPA in this snapshot. Conversion is structurally missing on the 8,695 kick rows.

| Season | Go for it | Punt | Field goal | Total |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 771 | 2,092 | 988 | 3,851 |
| 2024 | 751 | 1,870 | 1,013 | 3,634 |
| 2025 | 857 | 1,757 | 975 | 3,589 |
| All | 2,379 | 5,719 | 2,976 | 11,074 |

## Data dictionary

| Columns | Role and definition |
| --- | --- |
| `game_id`, `play_id` | Unique nflverse play key. `game_id` also groups rows for uncertainty estimates. |
| `season`, `week`, `game_date` | Season, regular-season week, and game date. Use season to define chronological splits. |
| `home_team`, `away_team`, `posteam`, `defteam` | nflverse team codes for host, visitor, offense, and defense. Use for descriptive comparisons. |
| `ydstogo`, `yardline_100`, `goal_to_go` | Yards to the line to gain, yards to the opponent's goal line, and the goal-to-go indicator. |
| `qtr`, `quarter_seconds_remaining`, `game_seconds_remaining` | Quarter (5 for overtime) and pre-play time remaining in seconds. In overtime `game_seconds_remaining` is the remaining overtime clock. |
| `score_differential` | Offense score minus defense score before the snap, in points. |
| `posteam_timeouts_remaining`, `defteam_timeouts_remaining` | Offense and defense timeouts remaining before the snap. |
| `offense_is_home` | 1 when the possession team is the designated home team, otherwise 0. |
| `offensive_epa_per_play`, `defensive_epa_allowed_per_play` | Pregame offense and opponent defense ratings, in points per run or pass, through the preceding completed week and with the prior-season prior. |
| `decision` | Historical action (`go_for_it`, `punt`, or `field_goal`). |
| `converted` | Nullable integer. `1` for a converted go-for-it play and `0` for a failed attempt. |
| `fg_made` | Nullable integer. `1` for a made field goal, `0` for missed or blocked; null otherwise. |
| `punt_result`, `punt_receiving_yardline_100` | Punt result from the next snap in the same half (`opponent_ball`, `return_touchdown`, `punting_team_ball`, `half_ended`) and the receiving team's `yardline_100` at its first snap. Added December 15, 2026. |
| `observed_epa` | nflverse EPA for the action taken, from the offense's perspective. Use as an outcome when evaluating action value. |

Use `from fourth_down import PRE_PLAY_FEATURES` to select the twelve eligible predictors. Identifiers, team codes, dates, decisions, conversion, and observed EPA sit outside this feature list. See the [validation and modeling plan](implementation-plan.md#temporal-validation).
