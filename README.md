# Explainable depression-risk prediction in university students - code to reproduce the paper

Python code that reproduces every table, figure and statistical result of the manuscript
*"An Explainable Machine Learning Approach for Depression Risk Prediction in University Students Using
Gradient-Boosting Models and Leakage-Aware Evaluation"*.

* Models: Random Forest (RF), XGBoost (XGB), linear SVM (Platt-calibrated), histogram gradient boosting (GBDT), CatBoost.
* Each model is run **untuned (default settings)** and **tuned (Optuna)**, with all 12 predictors (*full model*) and
  without the suicidal-thoughts item (11 predictors, *early-risk model*).
* All preprocessing (median imputation, standardisation) and tuning are fitted on the training set only; the
  held-out test set is used once.  One random seed (42) is used everywhere.

## Quick start

```bash
pip install -r requirements.txt
python src/run_all.py                      # everything (tunes all models; roughly 30-60 min on a free Colab CPU)
python src/run_all.py --use-paper-params   # 12-predictor set uses the hyper-parameters printed in Table 3 of the paper
```
Everything is written to `results/` (tables as CSV, figures as PNG).  Google Colab users: open
`notebooks/Run_in_Colab.ipynb` or follow `docs/COLAB_AND_GITHUB_GUIDE.md`.

## Which script produces what

| Script | Paper element |
|---|---|
| `src/00_environment_info.py` | Software versions, hardware (Section 3.8) |
| `src/01_eda_figures.py` | Table 2 (missing values), Figures 2-5, numbers quoted in Section 3.3 |
| `src/02_baseline_models.py` | Table 5 - untuned models |
| `src/03_tune_hyperparameters.py` | Table 3 - Optuna tuning (resumable), tuning time |
| `src/04_evaluate_tuned_models.py` | Tables 6 and 8, Figures 7-9, 95% CIs, exact McNemar + Holm, calibration intercept/slope, paired bootstrap AUC difference |
| `src/05_cross_validation.py` | Table 7 and Figure 6 (10-fold CV; a stability check, not independent of tuning) |
| `src/06_explainability_shap_lime.py` | Figures 10-12, SHAP importance and Spearman values (Section 4.4-4.5) |
| `src/07_leakage_check_synthetic_records.py` | Duplicate / near-duplicate check between training and test sets (Section 3.1) |
| `src/08_class_weight_sensitivity.py` | Class-imbalance sensitivity analysis (optional) |
| `src/09_nested_cv_optional.py` | Nested cross-validation (optional, slow) |
| `src/10_workflow_figure.py` | Figure 1 |
| `src/11_summary_for_paper.py` | `results/PAPER_VALUES_TO_FILL.md`: calibration, duplicates, tuning time, paper-vs-rerun table |

Figure 13 (conceptual future system) is a drawing, not an output of the code.

## Settings (as in the paper)

* Split: 80 % train / 20 % test, stratified, `random_state=42`.
* Tuning: Optuna TPE sampler (seed 42), 25 trials per model (20 for RF), objective = mean log-loss of stratified
  5-fold CV on the training set (search spaces in `src/03_tune_hyperparameters.py`).
* Decision threshold 0.5; 95 % CIs from 1,000 bootstrap resamples of the test set.
* `QUICK=1 python src/run_all.py` runs tiny settings (3 trials, 200 bootstrap resamples) only to check that the code
  runs - never report those numbers.

## Notes for reviewers and users

* `results_reference/` holds the outputs of one complete run (12-predictor set with the Table 3 hyper-parameters,
  11-predictor set tuned with 25 trials, 1 CPU).  Your own run may differ in the last decimals because of library
  versions and CPU count.
* The data file contains 27,855 students (test set 5,571); numbers obtained from it can differ slightly from numbers
  computed on an earlier version of the file.
* `Gender` is used exactly as coded in the CSV.
* Synthetic data, undocumented label, cross-sectional design: the results are exploratory and are not clinically validated.
