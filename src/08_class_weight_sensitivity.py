"""Reviewer 1, Comment 2 (optional): does handling class imbalance change the results?
Compares the tuned CatBoost with the same model trained with balanced class weights (training data only)."""
from common import *

split = get_split()
yte = split[3].values
rows = []
for fset in ("full", "early"):
    params = load_params("CatBoost", fset)
    for lab, extra in (("No class weights (used in the paper)", {}), ("Balanced class weights", {"auto_class_weights": "Balanced"})):
        _, p = fit_and_predict("CatBoost", params, fset, split, **extra)
        rows.append({"Set": fset, "Variant": lab, **compute_metrics(yte, p)})
tab = pd.DataFrame(rows).drop(columns=["TP", "TN", "FP", "FN"])
save_table(tab, "sensitivity_class_weights", index=False, decimals=3)
print(tab.round(3).to_string(index=False))
