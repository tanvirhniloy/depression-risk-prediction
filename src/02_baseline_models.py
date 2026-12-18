"""Table 5 - baseline (default hyper-parameters) test-set performance, 12 predictors.
Also runs the 11-predictor (early-risk) set so that the tuned/untuned comparison is complete."""
from common import *

split = get_split()
Xtr, Xte, ytr, yte = split
print(f"train n={len(Xtr)}  test n={len(Xte)}  (test depressed={int(yte.sum())}, not depressed={int((1-yte).sum())})")
pd.DataFrame({"index": Xte.index}).to_csv(RESULTS / "test_set_row_index.csv", index=False)

for fset in ("full", "early"):
    rows = {}
    for m in MODELS:
        print(f"  baseline  {fset:5s} {m}")
        _, p = fit_and_predict(m, None, fset, split)
        save_preds(yte, p, m, fset, "baseline", index=Xte.index)
        rows[m] = compute_metrics(yte, p)
    tab = metrics_table(rows)
    save_table(tab, f"table5_baseline_{fset}", decimals=3)
    print(tab.drop(columns=["TP", "TN", "FP", "FN"]).round(3).to_string(), "\n")
