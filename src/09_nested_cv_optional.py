"""OPTIONAL - Reviewer 2, Comment 1: nested cross-validation (unbiased cross-validated estimate).

Outer loop: stratified k-fold on the training set.  Inner loop: Optuna tuning (5-fold, log-loss) on the outer-training part
only; the tuned model is then scored on the outer-test fold.  It is SLOW.  Defaults are reduced so that it finishes in
about 20-40 minutes on a free Colab CPU; raise --outer 10 --trials 25 for the full version.

  python src/09_nested_cv_optional.py --models XGB,GBDT,SVM --outer 5 --trials 10
"""
import argparse, time
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from common import *
import importlib
suggest = importlib.import_module("03_tune_hyperparameters").suggest
optuna.logging.set_verbosity(optuna.logging.WARNING)

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="XGB,GBDT,SVM,RF,CatBoost")
ap.add_argument("--set", choices=["full", "early"], default="full")
ap.add_argument("--outer", type=int, default=5)
ap.add_argument("--trials", type=int, default=3 if QUICK else 10)
a = ap.parse_args()
Xtr, Xte, ytr, yte = get_split()
cols = FEATURE_SETS[a.set]
outer = StratifiedKFold(a.outer, shuffle=True, random_state=SEED)
rows = []
for m in a.models.split(","):
    accs, aucs, t0 = [], [], time.time()
    for k, (tr, te) in enumerate(outer.split(Xtr, ytr)):
        Xa, ya = Xtr.iloc[tr][cols], ytr.iloc[tr]
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
        obj = lambda t: -cross_val_score(build_pipeline(m, suggest(t, m)), Xa, ya, cv=inner, scoring="neg_log_loss").mean()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(obj, n_trials=a.trials)
        pipe = build_pipeline(m, st.best_params).fit(Xa, ya)
        p = pipe.predict_proba(Xtr.iloc[te][cols])[:, 1]
        r = compute_metrics(ytr.iloc[te], p)
        accs.append(r["Accuracy (%)"]); aucs.append(r["AUC"])
        print(f"  {m} outer fold {k+1}/{a.outer}: acc {accs[-1]:.2f}  auc {aucs[-1]:.3f}")
    rows.append({"Model": m, "Nested-CV accuracy (%)": f"{np.mean(accs):.2f} ± {np.std(accs, ddof=1):.2f}",
                 "Nested-CV AUC": f"{np.mean(aucs):.4f} ± {np.std(aucs, ddof=1):.4f}",
                 "Outer folds": a.outer, "Inner trials": a.trials, "Minutes": round((time.time() - t0) / 60, 1)})
tab = pd.DataFrame(rows)
save_table(tab, f"nested_cv_{a.set}", index=False)
print(tab.to_string(index=False))
