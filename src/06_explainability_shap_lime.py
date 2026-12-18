"""Section 3.7 / 4.4 / 4.5: TreeSHAP (Figures 10-11) and LIME (Figure 12) for the tuned CatBoost model.

SHAP is computed on the model's input space (imputed + standardised), plotted with the ORIGINAL feature values as colours.
SHAP and LIME explain the model; they do not show causal effects.
"""
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from common import *

split = get_split()
Xtr, Xte, ytr, yte = split


def shap_for(fset, tag):
    cols = FEATURE_SETS[fset]
    pipe, proba = fit_and_predict("CatBoost", load_params("CatBoost", fset), fset, split)
    sample = Xte[cols].sample(n=min(N_SHAP, len(Xte)), random_state=SEED)
    Z = pipe[:-1].transform(sample)                                   
    sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Z)  
    sv = sv[1] if isinstance(sv, list) else sv
    orig = sample.fillna(Xtr[cols].median())                           
    mean_abs = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
    rho = {c: spearmanr(orig[c], sv[:, i])[0] for i, c in enumerate(cols)}
    tab = pd.DataFrame({"Mean |SHAP| (log-odds)": mean_abs,
                        "Spearman rho (feature value vs SHAP value)": pd.Series(rho)}).loc[mean_abs.index]
    save_table(tab, f"shap_summary_{tag}", decimals=3)
    return pipe, sv, orig, mean_abs, tab


# Full model: Figures 10 and 11
pipe, sv, orig, mean_abs, tab = shap_for("full", "full")
print(tab.round(3).to_string())
plt.figure(figsize=(7.5, 5.2))
shap.summary_plot(sv, orig, plot_type="violin", show=False, max_display=12)
plt.xlabel("SHAP value (contribution to log-odds of depression)")
save_fig(plt.gcf(), "fig10_shap_summary_full")

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ma = mean_abs.sort_values()
ax.barh(ma.index, ma.values, color="#E8175D")
for i, v in enumerate(ma.values):
    ax.text(v, i, f" +{v:.2f}", va="center", fontsize=8)
ax.set_xlabel("mean |SHAP value| (log-odds)"); ax.set_xlim(0, ma.max() * 1.15)
save_fig(fig, "fig11_mean_abs_shap_full")

# Early-risk model: ranking without the suicidal-ideation item
_, sv_e, orig_e, mean_abs_e, tab_e = shap_for("early", "early")
print("\nEarly-risk model, top predictors:", list(mean_abs_e.index[:4]))
plt.figure(figsize=(7.5, 4.8))
shap.summary_plot(sv_e, orig_e, plot_type="violin", show=False, max_display=11)
plt.xlabel("SHAP value (contribution to log-odds of depression)")
save_fig(plt.gcf(), "shap_summary_early_risk_model")

# LIME (Figure 12): two test students
cols = FEATURES
proba = pipe.predict_proba(Xte[cols])[:, 1]
yv = yte.values
i_dep = int(np.argmin(np.where(yv == 1, np.abs(proba - 0.80), 9)))     
i_non = int(np.argmin(np.where(yv == 0, np.abs(proba - 0.25), 9)))     
train_imp = Xtr[cols].fillna(Xtr[cols].median())
cat_idx = [cols.index(c) for c in ("Gender", SI, "Family History")]
explainer = LimeTabularExplainer(train_imp.values, feature_names=cols, class_names=["No depression", "Depression"],
                                 categorical_features=cat_idx, discretize_continuous=True, random_state=SEED)
predict_fn = lambda a: pipe.predict_proba(pd.DataFrame(a, columns=cols))      
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, i, lab in zip(axes, (i_dep, i_non), ("(a) Student with depression", "(b) Student without depression")):
    row = Xte[cols].iloc[i].fillna(Xtr[cols].median())
    exp = explainer.explain_instance(row.values, predict_fn, num_features=10, num_samples=5000)
    items = sorted(exp.as_list(), key=lambda t: abs(t[1]))
    ax.barh([t[0] for t in items], [t[1] for t in items], color=[C_POS if t[1] > 0 else "#2C6FBB" for t in items])
    ax.axvline(0, color="k", lw=.6)
    ax.set_title(f"{lab}\ntest student #{Xte.index[i]}, P(depression) = {proba[i]:.2f}", fontsize=9)
    ax.set_xlabel("LIME weight (positive = towards depression)"); ax.tick_params(axis="y", labelsize=7.5)
fig.tight_layout(); save_fig(fig, "fig12_lime_two_students")
print(f"LIME students: depressed #{Xte.index[i_dep]} p={proba[i_dep]:.2f};  non-depressed #{Xte.index[i_non]} p={proba[i_non]:.2f}")
