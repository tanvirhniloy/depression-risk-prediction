"""Runs the whole pipeline in order.   python src/run_all.py [options]

  --use-paper-params   use the Table 3 hyper-parameters for the 12-predictor set (the 11-predictor set is still tuned)
  --skip-tuning        do not run step 03 (use params already in results/params)
  --only 01,02         run only these steps          --skip 08   skip these steps
  --nested             also run the optional nested cross-validation (step 09, slow)
  QUICK=1 (environment variable) = tiny settings to test that everything runs (NOT for reporting results)
"""
import argparse, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
STEPS = [("00", "00_environment_info.py"), ("01", "01_eda_figures.py"), ("02", "02_baseline_models.py"),
         ("03", "03_tune_hyperparameters.py"), ("04", "04_evaluate_tuned_models.py"), ("05", "05_cross_validation.py"),
         ("06", "06_explainability_shap_lime.py"), ("07", "07_leakage_check_synthetic_records.py"),
         ("08", "08_class_weight_sensitivity.py"), ("09", "09_nested_cv_optional.py"), ("10", "10_workflow_figure.py"),
         ("11", "11_summary_for_paper.py")]
ap = argparse.ArgumentParser()
ap.add_argument("--use-paper-params", action="store_true")
ap.add_argument("--skip-tuning", action="store_true")
ap.add_argument("--nested", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--skip", default="")
a = ap.parse_args()
only = [s for s in a.only.split(",") if s]
skip = [s for s in a.skip.split(",") if s]
if a.skip_tuning: skip.append("03")
if not a.nested: skip.append("09")
t00 = time.time()
for sid, script in STEPS:
    if (only and sid not in only) or sid in skip:
        continue
    cmd = [sys.executable, str(HERE / script)]
    if sid == "03" and a.use_paper_params:
        cmd.append("--use-paper-params")
    print(f"\n{'=' * 78}\nSTEP {sid}: {script}\n{'=' * 78}", flush=True)
    t = time.time()
    rc = subprocess.call(cmd, env=os.environ.copy())
    if rc != 0:
        sys.exit(f"Step {sid} failed (exit code {rc}). Fix the error above, then re-run (finished steps can be skipped with --skip).")
    print(f"-- step {sid} finished in {(time.time() - t) / 60:.1f} min", flush=True)
print(f"\nALL DONE in {(time.time() - t00) / 60:.1f} min.  Results are in the 'results' folder.")
