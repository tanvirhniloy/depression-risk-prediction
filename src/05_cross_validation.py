"""Table 7 and Figure 6: stratified 10-fold cross-validation of the tuned pipelines on the TRAINING set.

IMPORTANT (Reviewer 2, Comment 1): the hyper-parameters were chosen on the same training data, so these numbers are a
*stability check* and are optimistic.  The unbiased estimates are the single test-set evaluations (Tables 6 and 8).
For an unbiased cross-validated estimate run  09_nested_cv.py.
"""
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from common import *

Xtr, Xte, ytr, yte = get_split()
cv = StratifiedKFold(10, shuffle=True, random_state=SEED)
scoring = {"Accuracy (%)": "accuracy", "Precision (%)": "precision", "Recall (%)": "recall",
           "Specificity (%)": make_scorer(recall_score, pos_label=0), "F1-score (%)": "f1", "AUC": "roc_auc"}
fold_acc = {}
for fset in ("full", "early"):
    rows = {}
    fold_acc[fset] = {}
    for m in MODELS:
        print(f"  10-fold CV  {fset:5s} {m}")
        res = cross_validate(build_pipeline(m, load_params(m, fset)), Xtr[FEATURE_SETS[fset]], ytr,
                             cv=cv, scoring=scoring, n_jobs=1)
        row = {}
        for k in scoring:
            v = res[f"test_{k}"] * (1 if k == "AUC" else 100)
            row[k] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if k == "AUC" else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"
        rows[m] = row
        fold_acc[fset][m] = res["test_Accuracy (%)"] * 100
    tab = pd.DataFrame(rows).T
    tab.index.name = "Model"
    save_table(tab, "table7_cv_tuned_full" if fset == "full" else "cv_tuned_early")
    print(tab.to_string(), "\n")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
for ax, fset, ttl in zip(axes, ("full", "early"), ("(a) All 12 predictors", "(b) Without the suicidal-ideation item")):
    data = [fold_acc[fset][m] for m in MODELS]
    bp = ax.boxplot(data, patch_artist=True, widths=.6, tick_labels=MODELS)
    for patch, m in zip(bp["boxes"], MODELS):
        patch.set_facecolor(MODEL_COLORS[m]); patch.set_alpha(.45)
    for i, d in enumerate(data, 1):
        ax.scatter(np.random.default_rng(SEED).normal(i, .05, len(d)), d, s=9, color="k", alpha=.6, zorder=3)
    ax.set_ylabel("Fold accuracy (%)"); ax.set_title(ttl)
fig.tight_layout(); save_fig(fig, "fig6_cv_fold_accuracy")
