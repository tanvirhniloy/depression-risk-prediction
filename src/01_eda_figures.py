"""Exploratory data analysis: Table 2 missing counts and Figures 2-5 of the paper."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import *

X, y = load_data()
n, n_dep = len(y), int(y.sum())
print(f"Students: {n}   depressed: {n_dep} ({100*n_dep/n:.1f}%)   not depressed: {n-n_dep} ({100*(n-n_dep)/n:.1f}%)")

# Table 2 (missing values per predictor after recoding invalid values)
miss = X.isna().sum().rename("Missing, n").to_frame()
save_table(miss, "table2_missing_values")

# Distributions by depression status
fig, axes = plt.subplots(3, 4, figsize=(13, 8.5))
for ax, col in zip(axes.ravel(), FEATURES):
    if col in CONTINUOUS:
        bins = np.histogram_bin_edges(X[col].dropna(), bins=20)
        for lab, c, nm in [(0, C_NEG, "No depression"), (1, C_POS, "Depression")]:
            ax.hist(X.loc[y == lab, col].dropna(), bins=bins, density=True, alpha=.6, color=c, label=nm)
        ax.set_ylabel("Density")
    else:
        tab = pd.crosstab(X[col], y, normalize="columns")
        xs = np.arange(len(tab))
        ax.bar(xs - .2, tab[0], .4, color=C_NEG, label="No depression")
        ax.bar(xs + .2, tab[1], .4, color=C_POS, label="Depression")
        ax.set_xticks(xs); ax.set_xticklabels([f"{v:g}" for v in tab.index])
        ax.set_ylabel("Proportion in class")
    ax.set_title(col, fontsize=9)
axes[0, 0].legend(fontsize=7)
fig.suptitle("Distributions of the 12 predictors by depression status", y=1.0)
fig.tight_layout(); save_fig(fig, "fig2_distributions_by_class")

# Box plots of the continuous predictors
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, col in zip(axes, CONTINUOUS):
    data = [X.loc[y == 0, col].dropna(), X.loc[y == 1, col].dropna()]
    bp = ax.boxplot(data, patch_artist=True, widths=.55, tick_labels=["No depression", "Depression"])
    for patch, c in zip(bp["boxes"], [C_NEG, C_POS]):
        patch.set_facecolor(c); patch.set_alpha(.7)
    ax.set_title(col)
fig.tight_layout(); save_fig(fig, "fig3_boxplots_continuous")

# Spearman correlation matrix
D = X.copy(); D["Depression"] = y
corr = D.corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, ax=ax, fraction=.046, label="Spearman rho")
ax.set_title("Spearman correlation matrix of the predictors and the depression label")
save_fig(fig, "fig4_spearman_matrix")
save_table(corr, "spearman_correlations", decimals=3)

# Class distribution
fig, ax = plt.subplots(figsize=(4, 3.4))
counts = [n - n_dep, n_dep]
ax.bar(["No depression", "Depression"], counts, color=[C_NEG, C_POS])
for i, c in enumerate(counts):
    ax.text(i, c, f"{c:,}\n({100*c/n:.1f}%)", ha="center", va="bottom")
ax.set_ylim(0, max(counts) * 1.18); ax.set_ylabel("Students")
ax.set_title("Class distribution")
save_fig(fig, "fig5_class_distribution")

# Numbers quoted in Section 3.3 of the paper
rows = []
for col in ["Academic Pressure", "Financial Stress", "Suicidal Thoughts", "Dietary Habits", "Study Satisfaction"]:
    for v, r in y.groupby(X[col]).mean().items():
        rows.append({"Predictor": col, "Value": v, "Depressed (%)": 100 * r})
age_grp = pd.cut(X["Age"], [17, 21, 25, 30, 100], labels=["18-21", "22-25", "26-30", ">30"])
for v, r in y.groupby(age_grp, observed=True).mean().items():
    rows.append({"Predictor": "Age group", "Value": v, "Depressed (%)": 100 * r})
save_table(pd.DataFrame(rows), "eda_depression_rate_by_level", index=False, decimals=1)
print("Spearman with depression:\n", corr["Depression"].drop("Depression").round(2).sort_values().to_string())
