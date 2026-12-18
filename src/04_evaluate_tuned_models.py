"""Tables 6 and 8, Figures 7-9, CIs, McNemar tests (Holm), calibration slope/intercept, paired bootstrap.

Every tuned pipeline is fitted on the training set and evaluated ONCE on the held-out test set.
Run 03_tune_hyperparameters.py (or add --use-paper-params there) before this script.
"""
import json
import numpy as np
import statsmodels.api as sm
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from common import *

split = get_split()
Xtr, Xte, ytr, yte = split
y = yte.values
n = len(y)
P = {}                       

# Fit + evaluate
for fset in ("full", "early"):
    rows = {}
    for m in MODELS:
        print(f"  tuned  {fset:5s} {m}")
        _, p = fit_and_predict(m, load_params(m, fset), fset, split)
        P[(fset, m)] = p
        save_preds(y, p, m, fset, "tuned", index=Xte.index)
        rows[m] = compute_metrics(y, p)
    tab = metrics_table(rows)
    save_table(tab, "table6_tuned_full" if fset == "full" else "table8_tuned_early", decimals=3)
    print(tab.drop(columns=["TP", "TN", "FP", "FN"]).round(3).to_string(), "\n")

# Effect of tuning (baseline -> tuned)
gain = []
for fset in ("full", "early"):
    for m in MODELS:
        b = compute_metrics(y, load_preds(m, fset, "baseline")["proba"].values)
        t = compute_metrics(y, P[(fset, m)])
        gain.append({"Set": fset, "Model": m, "Baseline accuracy (%)": b["Accuracy (%)"],
                     "Tuned accuracy (%)": t["Accuracy (%)"], "Change (points)": t["Accuracy (%)"] - b["Accuracy (%)"],
                     "Baseline AUC": b["AUC"], "Tuned AUC": t["AUC"]})
gain = pd.DataFrame(gain)
save_table(gain, "tuning_effect", index=False, decimals=3)

# Bootstrap CIs for CatBoost (and paired AUC difference)
rng = np.random.default_rng(SEED)
idx = rng.integers(0, n, size=(N_BOOT, n))
pf, pe = P[("full", "CatBoost")], P[("early", "CatBoost")]


def calib_slope_intercept(yy, pp):
    lp = logit(np.clip(pp, 1e-6, 1 - 1e-6))
    slope = sm.Logit(yy, sm.add_constant(lp)).fit(disp=0).params[1]                       
    inter = sm.GLM(yy, np.ones((len(yy), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]  
    return inter, slope


boot = {"full": [], "early": []}
auc_diff, cal = [], {"full": [], "early": []}
for b in range(N_BOOT):
    ii = idx[b]
    if y[ii].min() == y[ii].max():
        continue
    mf, me = compute_metrics(y[ii], pf[ii]), compute_metrics(y[ii], pe[ii])
    boot["full"].append(mf); boot["early"].append(me)
    auc_diff.append(mf["AUC"] - me["AUC"])
    cal["full"].append(calib_slope_intercept(y[ii], pf[ii]))
    cal["early"].append(calib_slope_intercept(y[ii], pe[ii]))

ci_rows, key = [], {}
for fset, p in (("full", pf), ("early", pe)):
    est = compute_metrics(y, p)
    bs = pd.DataFrame(boot[fset])
    for k in ["Accuracy (%)", "Precision (%)", "Recall (%)", "Specificity (%)", "F1-score (%)", "MCC", "AUC", "Brier"]:
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        ci_rows.append({"Set": fset, "Metric": k, "Estimate": est[k], "CI low": lo, "CI high": hi})
    i0, s0 = calib_slope_intercept(y, p)
    cb = np.array(cal[fset])
    ci_rows.append({"Set": fset, "Metric": "Calibration intercept", "Estimate": i0,
                    "CI low": np.percentile(cb[:, 0], 2.5), "CI high": np.percentile(cb[:, 0], 97.5)})
    ci_rows.append({"Set": fset, "Metric": "Calibration slope", "Estimate": s0,
                    "CI low": np.percentile(cb[:, 1], 2.5), "CI high": np.percentile(cb[:, 1], 97.5)})
ci = pd.DataFrame(ci_rows)
save_table(ci, "catboost_confidence_intervals", index=False, decimals=4)
d_est = compute_metrics(y, pf)["AUC"] - compute_metrics(y, pe)["AUC"]
d_lo, d_hi = np.percentile(auc_diff, [2.5, 97.5])
save_table(pd.DataFrame([{"AUC full - AUC early-risk": d_est, "CI low": d_lo, "CI high": d_hi}]),
           "paired_bootstrap_auc_difference", index=False, decimals=4)
print(ci.round(4).to_string(index=False))
print(f"\nPaired bootstrap AUC difference (full - early-risk): {d_est:.3f} (95% CI {d_lo:.3f}-{d_hi:.3f})")

# Exact McNemar tests + Holm correction
mc_rows = []
for fset in ("full", "early"):
    corr = {m: ((P[(fset, m)] >= .5).astype(int) == y) for m in MODELS}
    others = [m for m in MODELS if m != "CatBoost"]
    pv = []
    for m in others:
        a, bb = corr["CatBoost"], corr[m]
        t = [[int((a & bb).sum()), int((a & ~bb).sum())], [int((~a & bb).sum()), int((~a & ~bb).sum())]]
        p = mcnemar(t, exact=True).pvalue
        pv.append(p)
        mc_rows.append({"Set": fset, "Comparison": f"CatBoost vs {m}", "CatBoost right / other wrong": t[0][1],
                        "CatBoost wrong / other right": t[1][0], "p (exact McNemar)": p})
    adj = multipletests(pv, method="holm")[1]
    for k, a_ in enumerate(adj):
        mc_rows[len(mc_rows) - len(others) + k]["p (Holm-adjusted)"] = a_
mc = pd.DataFrame(mc_rows)
save_table(mc, "mcnemar_holm", index=False, decimals=4)
print("\n", mc.round(4).to_string(index=False))

# ROC curves
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, fset, ttl in zip(axes, ("full", "early"), ("(a) All 12 predictors", "(b) Without the suicidal-ideation item")):
    for m in MODELS:
        fpr, tpr, _ = roc_curve(y, P[(fset, m)])
        ax.plot(fpr, tpr, color=MODEL_COLORS[m], lw=2.2 if m == "CatBoost" else 1.3,
                label=f"{m} (AUC = {compute_metrics(y, P[(fset, m)])['AUC']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_title(ttl); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); save_fig(fig, "fig7_roc_curves")

# Confusion matrices (CatBoost)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, fset, ttl in zip(axes, ("full", "early"), ("(a) All 12 predictors", "(b) Without the suicidal-ideation item")):
    pred = (P[(fset, "CatBoost")] >= .5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({100*pct[i, j]:.1f}%)", ha="center", va="center",
                    color="white" if pct[i, j] > .5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No depression", "Depression"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No depression", "Depression"])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(ttl)
fig.tight_layout(); save_fig(fig, "fig8_confusion_matrices_catboost")

# Calibration plot
fig, ax = plt.subplots(figsize=(5, 4.6))
for fset, lab, c in (("full", "CatBoost full model", "#1f77b4"), ("early", "CatBoost early-risk model", "#ff7f0e")):
    p = P[(fset, "CatBoost")]
    fr, mp = calibration_curve(y, p, n_bins=10, strategy="uniform")
    ax.plot(mp, fr, "o-", color=c, ms=4, label=f"{lab} (Brier = {brier_score_loss(y, p):.3f})")
ax.plot([0, 1], [0, 1], ":", color="grey", label="Perfect calibration")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed proportion with depression")
ax.set_title("Calibration of CatBoost on the test set"); ax.legend(fontsize=8)
save_fig(fig, "fig9_calibration")

# Key numbers for the paper
cb = compute_metrics(y, pf)
k = {"n_test": n, "n_test_depressed": int(y.sum()),
     "catboost_full": {m_: float(v) for m_, v in cb.items()},
     "catboost_early": {m_: float(v) for m_, v in compute_metrics(y, pe).items()},
     "missed_depressed_pct": 100 * cb["FN"] / (cb["FN"] + cb["TP"]),
     "flagged_non_depressed_pct": 100 * cb["FP"] / (cb["FP"] + cb["TN"]),
     "auc_difference": [float(d_est), float(d_lo), float(d_hi)],
     "min_holm_p_full": float(mc[mc.Set == "full"]["p (Holm-adjusted)"].min())}
(RESULTS / "key_results.json").write_text(json.dumps(k, indent=2))
print(f"\nCatBoost full: {cb['FN']/(cb['FN']+cb['TP'])*100:.1f}% of depressed students missed, "
      f"{cb['FP']/(cb['FP']+cb['TN'])*100:.1f}% of non-depressed flagged")
