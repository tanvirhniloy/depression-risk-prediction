"""Reviewer 3, Comment 2: are related / duplicate synthetic records present in both the training and the test set?

(1) exact duplicates of a test record's 12 predictor values in the training set;
(2) nearest-neighbour distances (standardised predictors) test->train compared with train->train;
(3) CatBoost performance after removing test records that have an identical training record.
"""
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import json
from common import *

Xtr, Xte, ytr, yte = get_split()
key = lambda df: df.fillna(-999).astype(float).round(4).apply(tuple, axis=1)
train_keys = set(key(Xtr))
has_twin = key(Xte).isin(train_keys).values
n_twin = int(has_twin.sum())
print(f"Test records with an identical predictor vector in the training set: {n_twin} ({100*n_twin/len(Xte):.2f}%)")

imp = SimpleImputer(strategy="median").fit(Xtr)
sc = StandardScaler().fit(imp.transform(Xtr))
A, B = sc.transform(imp.transform(Xtr)), sc.transform(imp.transform(Xte))
d_te = NearestNeighbors(n_neighbors=1).fit(A).kneighbors(B)[0][:, 0]
d_tr = NearestNeighbors(n_neighbors=2).fit(A).kneighbors(A)[0][:, 1]
dist = pd.DataFrame({"Test -> nearest training record": pd.Series(d_te).describe(percentiles=[.05, .5, .95]),
                     "Training -> nearest other training record": pd.Series(d_tr).describe(percentiles=[.05, .5, .95])})
save_table(dist, "leakage_nearest_neighbour_distances", decimals=3)
print(dist.round(3).to_string())

pr = load_preds("CatBoost", "full", "tuned")["proba"].values
y = yte.values
all_ = compute_metrics(y, pr)
keep = ~has_twin
sub = compute_metrics(y[keep], pr[keep])
out = pd.DataFrame([{"Evaluation": "All test records", "n": len(y), "Accuracy (%)": all_["Accuracy (%)"], "AUC": all_["AUC"]},
                    {"Evaluation": "Test records WITHOUT an identical training record", "n": int(keep.sum()),
                     "Accuracy (%)": sub["Accuracy (%)"], "AUC": sub["AUC"]}])
save_table(out, "leakage_reevaluation_catboost", index=False, decimals=4)
print(out.round(4).to_string(index=False))
(RESULTS / "leakage_summary.json").write_text(json.dumps(
    {"n_test": len(y), "n_identical_to_train": n_twin, "pct_identical": 100 * n_twin / len(y),
     "acc_all": all_["Accuracy (%)"], "auc_all": all_["AUC"], "acc_without_twins": sub["Accuracy (%)"],
     "auc_without_twins": sub["AUC"]}, indent=2))
