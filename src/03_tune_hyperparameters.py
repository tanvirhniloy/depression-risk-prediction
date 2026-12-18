"""Optuna hyper-parameter tuning (Section 3.5, Table 3).

Objective: mean log-loss of stratified 5-fold cross-validation on the TRAINING set only; imputation and scaling are
refitted inside every fold (they are part of the pipeline).  TPE sampler, fixed seed, 25 trials per model (20 for RF).

The study is stored in an SQLite file, so the run is RESUMABLE: if Colab disconnects, run the same command again.

Usage
  python src/03_tune_hyperparameters.py                       # all 5 models x both predictor sets
  python src/03_tune_hyperparameters.py --model CatBoost --set full
  python src/03_tune_hyperparameters.py --use-paper-params    # skip tuning of the 12-predictor set; use Table 3 values
  python src/03_tune_hyperparameters.py --max-seconds 240     # stop after ~240 s per study, re-run to continue
"""
import argparse, json, time
import numpy as np, optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from common import *

optuna.logging.set_verbosity(optuna.logging.WARNING)
DEFAULTS_ENQUEUED = {"SVM": {"C": 1.0}}   


def suggest(trial, name):
    if name == "RF":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 400),
                    max_depth=trial.suggest_int("max_depth", 4, 20),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]))
    if name == "XGB":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 800),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    max_depth=trial.suggest_int("max_depth", 2, 8),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.01, 10, log=True))
    if name == "SVM":
        return dict(C=trial.suggest_float("C", 1e-3, 10, log=True))
    if name == "GBDT":
        return dict(max_iter=trial.suggest_int("max_iter", 100, 600),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    max_depth=trial.suggest_int("max_depth", 2, 8),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 100),
                    l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True))
    if name == "CatBoost":
        return dict(iterations=trial.suggest_int("iterations", 200, 1000),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    depth=trial.suggest_int("depth", 3, 8),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0))
    raise ValueError(name)


def tune(model, fset, n_trials, max_seconds, Xtr, ytr):
    cols = FEATURE_SETS[fset]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def objective(trial):
        params = suggest(trial, model)
        pipe = build_pipeline(model, params)
        return -cross_val_score(pipe, Xtr[cols], ytr, cv=cv, scoring="neg_log_loss", n_jobs=1).mean()

    db = OPTUNA_DIR / f"{model}_{fset}.db"
    study = optuna.create_study(study_name=f"{model}_{fset}", direction="minimize", storage=f"sqlite:///{db}",
                                sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)
    if not study.trials and model in DEFAULTS_ENQUEUED:
        study.enqueue_trial(DEFAULTS_ENQUEUED[model])
    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done, timeout=max_seconds)
    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    secs = sum(t.duration.total_seconds() for t in study.trials if t.duration is not None)
    return study, done, secs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default=None)
    ap.add_argument("--set", choices=["full", "early"], default=None)
    ap.add_argument("--use-paper-params", action="store_true",
                    help="use the Table 3 values of the paper for the 12-predictor set instead of tuning")
    ap.add_argument("--max-seconds", type=float, default=None, help="time limit per study (re-run to resume)")
    a = ap.parse_args()
    models = [a.model] if a.model else MODELS
    sets = [a.set] if a.set else ["full", "early"]
    Xtr, Xte, ytr, yte = get_split()

    for fset in sets:
        for m in models:
            if a.use_paper_params and fset == "full":
                paper = json.loads((Path(__file__).parent / "paper_params_table3.json").read_text())
                params_path(m, fset).write_text(json.dumps(
                    {"model": m, "set": fset, "source": "paper_table3", "params": paper[m]}, indent=2))
                print(f"[{fset}] {m}: using Table 3 values {paper[m]}")
                continue
            t0 = time.time()
            study, done, secs = tune(m, fset, N_TRIALS[m], a.max_seconds, Xtr, ytr)
            if done < N_TRIALS[m]:
                print(f"[{fset}] {m}: {done}/{N_TRIALS[m]} trials done - time limit reached, run the same command again to continue")
                continue
            params = dict(study.best_params)
            params_path(m, fset).write_text(json.dumps(
                {"model": m, "set": fset, "source": "optuna", "n_trials": done,
                 "best_cv_logloss": study.best_value, "tuning_seconds": secs, "params": params}, indent=2))
            print(f"[{fset}] {m}: best CV log-loss {study.best_value:.4f}  params {params}  ({secs/60:.1f} min total)")

    # Collect Table 3 (selected values) and the tuning-time table
    rows, times = [], []
    for fset in ("full", "early"):
        for m in MODELS:
            p = params_path(m, fset)
            if p.exists():
                j = json.loads(p.read_text())
                rows.append({"Set": fset, "Model": m, "Source": j["source"], "Selected values": json.dumps(j["params"])})
                if "tuning_seconds" in j:
                    times.append({"Set": fset, "Model": m, "Trials": j["n_trials"],
                                  "Tuning time (min)": j["tuning_seconds"] / 60, "Best CV log-loss": j["best_cv_logloss"]})
    if rows:
        save_table(pd.DataFrame(rows), "table3_selected_hyperparameters", index=False)
    if times:
        save_table(pd.DataFrame(times), "tuning_time", index=False, decimals=3)
