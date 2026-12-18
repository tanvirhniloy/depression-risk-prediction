"""Figure 1 - workflow of the study (drawn with matplotlib)."""
from matplotlib.patches import FancyBboxPatch
from common import *

fig, ax = plt.subplots(figsize=(11, 4.4))
ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 4.4)
boxes = [(0.1, 1.6, "Student Depression\nDataset\n(27,855 students)"),
         (2.1, 1.6, "Cleaning and\nrecoding\n(12 predictors)"),
         (4.1, 1.6, "Stratified split\n80% train / 20% test\n(seed 42)"),
         (6.3, 2.7, "TRAINING SET ONLY\nImputation + scaling\nOptuna tuning (5-fold CV)\n10-fold CV stability check"),
         (6.3, 0.4, "TEST SET (used once)\nMetrics, CIs, McNemar-Holm,\ncalibration"),
         (9.0, 1.6, "SHAP + LIME\nexplanations\n(CatBoost)")]
for x, y0, t in boxes:
    w = 1.8 if x < 6 or x > 8 else 2.4
    ax.add_patch(FancyBboxPatch((x, y0), w, 1.2, boxstyle="round,pad=0.05", fc="#EAF1FB", ec="#4C78A8"))
    ax.text(x + w / 2, y0 + .6, t, ha="center", va="center", fontsize=8)
arrow = dict(arrowstyle="->", color="#444", lw=1.3)
for a_, b_ in (((1.9, 2.2), (2.1, 2.2)), ((3.9, 2.2), (4.1, 2.2)), ((5.9, 2.4), (6.3, 3.2)),
               ((5.9, 2.0), (6.3, 1.0)), ((7.5, 2.7), (7.5, 1.6)), ((8.7, 1.0), (9.0, 2.0))):
    ax.annotate("", xy=b_, xytext=a_, arrowprops=arrow)
ax.text(7.7, 2.15, "fitted\npipelines", fontsize=7, color="#444")
ax.set_title("Workflow of the study (Figure 1)")
save_fig(fig, "fig1_workflow")
