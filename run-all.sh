#!/usr/bin/env bash
set -e
export MPLBACKEND=Agg
export PYTHONWARNINGS=ignore

# Part I: setting up the database, performing data quality evaluation and exploratory data analysis, and preparing the data before modeling
python -m src.prep.create_db
python -m src.prep.build_analysis_tables
python -m src.prep.eval_data_quality
python -m src.prep.eda
python -m src.prep.clean_analysis_tables

# Part II: model comparison for the different tasks/prediction targets
python -m src.model_comparison.compare_a
python -m src.model_comparison.compare_b
python -m src.model_comparison.compare_c
python -m src.prep.select_features

# Part III: evaluating each selected model, and predicting the results upon provided test data
python -m src.predictions.results.eval_final_models
python -m src.predictions.predict_a DCA
python -m src.predictions.predict_b
python -m src.predictions.predict_c
python -m src.predictions.results.explain_final_models
