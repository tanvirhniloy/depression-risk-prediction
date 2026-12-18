"""Shared helpers: data loading, preprocessing, pipelines, metrics and file I/O.

Every script in src/ imports this module.  Nothing here runs an experiment.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")


# Paths and global settings

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.environ.get("DATA_PATH", ROOT / "data" / "Mental_Health_Dataset.csv"))
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"
PARAMS, PREDS, OPTUNA_DIR = RESULTS / "params", RESULTS / "predictions", RESULTS / "optuna"
for _d in (TABLES, FIGURES, PARAMS, PREDS, OPTUNA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42                                   
QUICK = os.environ.get("QUICK", "0") == "1"  
N_BOOT = 200 if QUICK else 1000              
MODELS = ["RF", "XGB", "SVM", "GBDT", "CatBoost"]
N_TRIALS = {m: (3 if QUICK else (20 if m == "RF" else 25)) for m in MODELS}   
N_SHAP = 500 if QUICK else 2000              

FEATURES = ["Gender", "Age", "Academic Pressure", "CGPA", "Study Satisfaction",
            "Sleep Duration", "Dietary Habits", "Degree Level", "Suicidal Thoughts",
            "Work/Study Hours", "Financial Stress", "Family History"]
SI = "Suicidal Thoughts"
FEATURE_SETS = {"full": FEATURES, "early": [f for f in FEATURES if f != SI]}
SET_LABEL = {"full": "Full model (12 predictors)", "early": "Early-risk model (11 predictors)"}
CONTINUOUS = ["Age", "CGPA", "Work/Study Hours"]

C_NEG, C_POS = "#4C78A8", "#E4572E"          
MODEL_COLORS = {"RF": "#59A14F", "XGB": "#F28E2B", "SVM": "#B07AA1", "GBDT": "#4E79A7", "CatBoost": "#222222"}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


# Data

SLEEP_MAP = {"less than 5 hours": 0, "5-6 hours": 1, "7-8 hours": 2, "more than 8 hours": 3}
DIET_MAP = {"unhealthy": 0, "moderate": 1, "healthy": 2}

DEGREE_LEVEL = {
    "class 12": 0,
    **{k.lower(): 1 for k in ["B.Ed", "B.Com", "B.Arch", "BCA", "B.Tech", "BHM", "BSc", "B.Pharm",
                              "MBBS", "BBA", "LLB", "BE", "BA"]},
    **{k.lower(): 2 for k in ["MSc", "MCA", "M.Tech", "M.Ed", "M.Com", "M.Pharm", "MBA", "MA",
                              "LLM", "MHM", "ME"]},
    **{k.lower(): 3 for k in ["PhD", "MD"]},
}
RENAME = {"Have you ever had suicidal thoughts ?": SI, "Study Hours": "Work/Study Hours",
          "Work/Study Hours": "Work/Study Hours", "Family History of Mental Illness": "Family History",
          "Degree": "Degree Level"}


def _clean(s: pd.Series) -> pd.Series:
    """lower-case text without surrounding spaces or quotes (the raw Kaggle file stores values like \'5-6 hours\')."""
    return s.astype(str).str.strip().str.strip("'\"").str.strip().str.lower()


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or str(s.dtype).startswith("str")


def _yes_no(s: pd.Series) -> pd.Series:
    if _is_text(s):
        return _clean(s).map({"yes": 1, "no": 0, "1": 1, "0": 0})
    return pd.to_numeric(s, errors="coerce")


def load_data(path: Path | str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Read the CSV and return (X, y). X has the 12 predictors of Table 2 (numeric, may contain NaN)."""
    df = pd.read_csv(path or DATA_PATH)
    df = df.rename(columns=RENAME)
    # Keep only students if a Profession column exists in the raw Kaggle file
    if "Profession" in df.columns:
        df = df[_clean(df["Profession"]) == "student"]

    X = pd.DataFrame(index=df.index)
    g = df["Gender"]
    X["Gender"] = _clean(g).map({"male": 1, "female": 0}) if _is_text(g) else g
    X["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    X["Academic Pressure"] = pd.to_numeric(df["Academic Pressure"], errors="coerce").replace(0, np.nan)
    X["CGPA"] = pd.to_numeric(df["CGPA"], errors="coerce").replace(0, np.nan)
    X["Study Satisfaction"] = pd.to_numeric(df["Study Satisfaction"], errors="coerce").replace(0, np.nan)
    X["Sleep Duration"] = _clean(df["Sleep Duration"]).map(SLEEP_MAP)
    d = df["Dietary Habits"]
    X["Dietary Habits"] = (_clean(d).map(DIET_MAP) if _is_text(d)
                           else pd.to_numeric(d, errors="coerce").where(lambda s: s.isin([0, 1, 2])))
    X["Degree Level"] = _clean(df["Degree Level"]).map(DEGREE_LEVEL)
    X[SI] = _yes_no(df[SI])
    X["Work/Study Hours"] = pd.to_numeric(df["Work/Study Hours"], errors="coerce")
    X["Financial Stress"] = pd.to_numeric(df["Financial Stress"], errors="coerce")
    X["Family History"] = _yes_no(df["Family History"])
    X = X[FEATURES]
    y = pd.to_numeric(df["Depression"], errors="coerce").astype(int)
    return X, y


def get_split():
    """Single stratified 80/20 split (seed 42).  Returns X_train, X_test, y_train, y_test."""
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)



# Models and pipelines

def build_model(name: str, params: dict | None = None, **extra):
    p = dict(params or {})
    p.update(extra)
    if name == "RF":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **p)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=SEED, eval_metric="logloss", tree_method="hist", n_jobs=-1, **p)
    if name == "SVM":   
        return CalibratedClassifierCV(LinearSVC(random_state=SEED, max_iter=20000, **p), cv=3, method="sigmoid")
    if name == "GBDT":  
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=SEED, verbose=0, allow_writing_files=False, **p)
    raise ValueError(name)


def build_pipeline(name: str, params: dict | None = None, **extra) -> Pipeline:
    """Imputation (median) + standardisation + classifier, all fitted on training folds only."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()),
                     ("model", build_model(name, params, **extra))])



# Metrics

def compute_metrics(y_true, proba, thr: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"Accuracy (%)": 100 * accuracy_score(y_true, pred),
            "Precision (%)": 100 * precision_score(y_true, pred, zero_division=0),
            "Recall (%)": 100 * recall_score(y_true, pred),
            "Specificity (%)": 100 * tn / (tn + fp),
            "F1-score (%)": 100 * f1_score(y_true, pred),
            "MCC": matthews_corrcoef(y_true, pred),
            "AUC": roc_auc_score(y_true, proba),
            "Brier": brier_score_loss(y_true, proba),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}


def metrics_table(rows: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).T
    cols = ["Accuracy (%)", "Precision (%)", "Recall (%)", "Specificity (%)", "F1-score (%)", "MCC", "AUC", "Brier",
            "TP", "TN", "FP", "FN"]
    df = df[cols]
    df.index.name = "Model"
    return df


def save_table(df: pd.DataFrame, name: str, index: bool = True, decimals: int | None = None) -> Path:
    path = TABLES / f"{name}.csv"
    (df.round(decimals) if decimals is not None else df).to_csv(path, index=index)
    print(f"  saved table  -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def save_fig(fig, name: str) -> Path:
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path



# Tuned hyper-parameters and cached predictions

def params_path(model: str, fset: str) -> Path:
    return PARAMS / f"{model}_{fset}.json"


def load_params(model: str, fset: str) -> dict:
    p = params_path(model, fset)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run  python src/03_tune_hyperparameters.py  first "
                                f"(or add --use-paper-params for the 12-predictor set).")
    return json.loads(p.read_text())["params"]


def save_preds(y_true, proba, model: str, fset: str, stage: str, index=None) -> None:
    df = pd.DataFrame({"y_true": np.asarray(y_true), "proba": np.asarray(proba)}, index=index)
    df.to_csv(PREDS / f"{fset}_{model}_{stage}.csv")


def load_preds(model: str, fset: str, stage: str) -> pd.DataFrame:
    p = PREDS / f"{fset}_{model}_{stage}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run the earlier scripts first (see README).")
    return pd.read_csv(p, index_col=0)


def fit_and_predict(model: str, params: dict | None, fset: str, split=None, **extra):
    """Fit the pipeline on the training set and return (fitted pipeline, test probabilities)."""
    Xtr, Xte, ytr, yte = split or get_split()
    cols = FEATURE_SETS[fset]
    pipe = build_pipeline(model, params, **extra).fit(Xtr[cols], ytr)
    return pipe, pipe.predict_proba(Xte[cols])[:, 1]
