# AC-G13: Ice hockey data mining

Predicting, the day before an NHL season starts, three things about that season:

- **(a)** the final regular-season ranking (per division, per conference and for the whole league)
- **(b)** which teams will change coach during the season
- **(c)** the regular-season penalty minutes (PIM) of each player, reported for the Philadelphia Flyers

## Setup

```
pip install -r requirements.txt
```

If this command fails with an "externally-managed-environment" error (or if the `python` command is not found), use a virtual environment instead:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `python3 -m venv` fails (could occur in Ubuntu or Debian), try again after running the following command:

```
sudo apt install python3-venv
```
Then, the project's scripts should be run with `python` while the virtual environment is active.

## Data

- `input/training_data/`: the 22 provided CSV files (seasons 1909-2009); never modified
- `input/testing_data/`: the test season files (`Teams.csv`, `Coaches.csv`, `Scoring.csv`, `Goalies.csv`, `Master.csv`). Without them, task (c) cannot predict, because its players are only known from these files

## Running everything

From the project folder:

```
sh run-all.sh
```

All results (CSV files and plots) go to `output/`. To also keep the terminal output in a file:

```
sh run-all.sh 2>&1 | tee run.txt
```

## Running one step

Each script runs as a module from the project folder, in this order:

| Step | Command | Output |
|---|---|---|
| 1 | `python -m src.prep.create_db` | `output/database/`: the training database and the one with the test season |
| 2 | `python -m src.prep.build_analysis_tables` | `output/data_preparation/`: one row per team and season (tasks A, B) and per player and season (task c) |
| 3 | `python -m src.prep.eval_data_quality` | `output/data_quality/` |
| 4 | `python -m src.prep.eda` | `output/data_exploration/` |
| 5 | `python -m src.prep.clean_analysis_tables` | `output/data_preparation/team_seasons.csv` |
| 6 | `python -m src.model_comparison.compare_a` (also `compare_b`, `compare_c`) | `output/model_evaluation/compare_x/`: algorithms and preparation choices, on the seasons 1995 to 2003 |
| 7 | `python -m src.prep.select_features` | `output/data_preparation/feature_selection/` |
| 8 | `python -m src.predictions.results.eval_final_models` | `output/model_evaluation/final_models/`: the final models on the test seasons 2005 to 2009 |
| 9 | `python -m src.predictions.predict_a` (also `predict_b`, `predict_c`) | `output/prediction_x/`: the predictions for the test season |
| 10 | `python -m src.predictions.results.explain_final_models` | `output/model_evaluation/explain/`: importances, odds ratios and small trees |

Options:

- `predict_a` runs the three rankings by default; add `D`, `C` or `A` to run only per division, per conference or for all teams, and/or a season to predict another one (e.g. `python -m src.predictions.predict_a 2008 D`)
- `predict_b` and `predict_c` also accept a season (e.g. `python -m src.predictions.predict_b 2008`)
- `select_features` accepts the tasks to run (e.g. `python -m src.prep.select_features C`)

## AI usage declaration
Our group used generative AI models (Gemini, Claude) for assistance throughout the project, namely in brainstorming, debugging, help with SQL code, and in the creation of plots and tables.
