"""Data preparation, descriptive helpers, supervised models, and forecasts
for the Registered Live Births (Philippines, 2020-2024) analytics app."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

TARGET = "Total Both Sexes"
MALE, FEMALE = "Total Male", "Total Female"
MARITAL, NONMARITAL = "Marital Both Sexes", "Non-marital Both Sexes"
NUMERIC_COLS = [TARGET, MALE, FEMALE, MARITAL, "Marital Male", "Marital Female",
                NONMARITAL, "Non-marital Male", "Non-marital Female"]
RAW_REQUIRED = ["Region_ID", "Region", "Year", *NUMERIC_COLS]
ML_REQUIRED = ["Region_ID", "Region", "Year", TARGET, MALE, FEMALE]
LABELS = ["Low births", "High births"]
MODEL_NAMES = ["Naive Bayes", "Logistic Regression", "Decision Tree", "Random Forest"]
FORECAST_METHODS = ["Random Forest", "Linear trend"]

# Rows that are not regions: the national total (1) and Foreign Country (20).
NON_REGION_IDS = [1, 20]
# Negros Island Region only appears in 2024, and Regions VI and VII drop sharply in
# the same year, which suggests a boundary change. Comparisons across 2023->2024 for
# these three are therefore not like-for-like.
BOUNDARY_IDS = [10, 11, 12]
SHORT = {2: "NCR", 3: "CAR", 4: "Region I", 5: "Region II", 6: "Region III", 7: "CALABARZON",
         8: "MIMAROPA", 9: "Region V", 10: "Region VI", 11: "NIR", 12: "Region VII",
         13: "Region VIII", 14: "Region IX", 15: "Region X", 16: "Region XI",
         17: "Region XII", 18: "Caraga", 19: "BARMM", 1: "Philippines", 20: "Foreign"}


def short_name(region_id):
    return SHORT.get(int(region_id), str(region_id))


def _read(path, required, label):
    d = pd.read_csv(path)
    d.columns = d.columns.str.strip()
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}. Found: {d.columns.tolist()}")
    return d


def load_raw(path):
    """Descriptive dataset, kept 'as published' (includes the national total row)."""
    d = _read(path, RAW_REQUIRED, "Raw dataset")
    d["Year"] = pd.to_numeric(d["Year"], errors="coerce").astype("Int64")
    d["Region_ID"] = pd.to_numeric(d["Region_ID"], errors="coerce").astype("Int64")
    for c in NUMERIC_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["Region_Short"] = d["Region_ID"].map(short_name)
    return d


def regional(d):
    """Regions only: drops the national total and Foreign Country, plus unpublished rows."""
    out = d[~d["Region_ID"].isin(NON_REGION_IDS)].dropna(subset=[TARGET]).copy()
    out["Year"] = out["Year"].astype(int)
    out["Region_ID"] = out["Region_ID"].astype(int)
    return out.reset_index(drop=True)


def load_ml(path):
    """Structured dataset for modelling. Adds the High/Low label (median split)."""
    d = _read(path, ML_REQUIRED, "Structured dataset")
    d = d.dropna(subset=ML_REQUIRED).copy()
    d = d[~pd.to_numeric(d["Region_ID"], errors="coerce").isin(NON_REGION_IDS)].copy()
    for c in ["Region_ID", "Year"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(int)
    for c in [TARGET, MALE, FEMALE]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=[TARGET, MALE, FEMALE]).reset_index(drop=True)
    median = float(d[TARGET].median())
    d["HighBirths"] = (d[TARGET] > median).astype(int)
    return d, median


# ----------------------------------------------------------------- supervised models
def feature_frame(df, use_sex_totals=True):
    codes = {rid: i for i, rid in enumerate(sorted(df["Region_ID"].unique()))}
    X = pd.DataFrame({"Region_Code": df["Region_ID"].map(codes),
                      "Year_Index": df["Year"] - df["Year"].min()}, index=df.index)
    if use_sex_totals:
        X[MALE] = df[MALE]
        X[FEMALE] = df[FEMALE]
    return X


def _discretize(Xtr, Xte, cols, n_year, n_region):
    """Quantile bins learned from training rows only (needed by CategoricalNB)."""
    tr, te, n_cats = Xtr.copy(), Xte.copy(), [n_region, n_year]
    for col in cols:
        _, edges = pd.qcut(Xtr[col], q=5, retbins=True, duplicates="drop")
        edges = np.unique(edges)
        edges = np.array([-np.inf, np.inf]) if len(edges) < 3 else np.r_[-np.inf, edges[1:-1], np.inf]
        tr[col] = np.digitize(Xtr[col], edges[1:-1], right=True)
        te[col] = np.digitize(Xte[col], edges[1:-1], right=True)
        n_cats.append(len(edges) - 1)
    return tr.astype(int), te.astype(int), n_cats


def _fit_all(df, tr_idx, te_idx, use_sex_totals, seed):
    X = feature_frame(df, use_sex_totals)
    y = df["HighBirths"]
    Xtr, Xte, ytr, yte = X.loc[tr_idx], X.loc[te_idx], y.loc[tr_idx], y.loc[te_idx]
    sex_cols = [c for c in (MALE, FEMALE) if c in X.columns]
    configs = {}

    n_region, n_year = int(X["Region_Code"].max()) + 1, int(X["Year_Index"].max()) + 1
    cat_tr, cat_te, n_cats = _discretize(Xtr, Xte, sex_cols, n_year, n_region)
    configs["Naive Bayes"] = (CategoricalNB(min_categories=np.array(n_cats)).fit(cat_tr, ytr), cat_te, yte)

    numeric = ["Year_Index", *sex_cols]
    lr = Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), numeric),
                                    ("cat", OneHotEncoder(handle_unknown="ignore"), ["Region_Code"])])),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
    ]).fit(Xtr, ytr)
    configs["Logistic Regression"] = (lr, Xte, yte)
    configs["Decision Tree"] = (DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr), Xte, yte)
    configs["Random Forest"] = (RandomForestClassifier(n_estimators=100, random_state=seed).fit(Xtr, ytr), Xte, yte)
    return configs


def train_models(df, test_size=0.25, seed=42, use_sex_totals=True):
    """Stratified hold-out split, then fit all four classifiers."""
    tr_idx, te_idx = train_test_split(df.index, test_size=test_size, random_state=seed,
                                      stratify=df["HighBirths"])
    return _fit_all(df, tr_idx, te_idx, use_sex_totals, seed)


def cross_validate(df, folds=5, seed=42, use_sex_totals=True):
    """5-fold stratified accuracy. With ~86 rows a single hold-out is noisy, so this is a sanity check."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = {n: [] for n in MODEL_NAMES}
    for tr, te in skf.split(df, df["HighBirths"]):
        for name, (m, xt, yt) in _fit_all(df, df.index[tr], df.index[te], use_sex_totals, seed).items():
            scores[name].append(accuracy_score(yt, m.predict(xt)))
    return pd.DataFrame({"Algorithm": MODEL_NAMES,
                         "Mean CV accuracy (%)": [np.mean(scores[n]) * 100 for n in MODEL_NAMES],
                         "Std (pp)": [np.std(scores[n]) * 100 for n in MODEL_NAMES]})


def accuracy_of(configs):
    return {n: accuracy_score(yt, m.predict(Xt)) for n, (m, Xt, yt) in configs.items()}


def macro_metrics(model, xt, yt):
    pred = model.predict(xt)
    p, r, f, _ = precision_recall_fscore_support(yt, pred, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(yt, pred), "Precision": p, "Recall": r, "F1-score": f}


def report_table(model, xt, yt):
    pred = model.predict(xt)
    p, r, f, support = precision_recall_fscore_support(yt, pred, labels=[0, 1], zero_division=0)
    out = pd.DataFrame({"Class": LABELS, "Precision": p.round(4), "Recall": r.round(4),
                        "F1-score": f.round(4), "Support": support})
    m = macro_metrics(model, xt, yt)
    out.loc[len(out)] = ["Macro average", round(m["Precision"], 4), round(m["Recall"], 4),
                         round(m["F1-score"], 4), int(support.sum())]
    return out


def roc_for(model, xt, yt):
    probs = model.predict_proba(xt)[:, 1]
    fpr, tpr, _ = roc_curve(yt, probs)
    return fpr, tpr, roc_auc_score(yt, probs)


def confusion_for(model, xt, yt):
    return confusion_matrix(yt, model.predict(xt), labels=[0, 1])


def test_predictions(df, model, xt, yt):
    out = df.loc[xt.index, ["Region", "Year", TARGET, MALE, FEMALE]].copy()
    out["Actual"] = yt.map({0: "Low", 1: "High"})
    out["Predicted"] = pd.Series(model.predict(xt), index=xt.index).map({0: "Low", 1: "High"})
    out["Probability high"] = model.predict_proba(xt)[:, 1].round(4)
    out["Correct"] = np.where(out["Actual"] == out["Predicted"], "Yes", "No")
    return out.sort_index()


# ------------------------------------------------------------------------ forecasting
def _fit_predict(train, targets, method, seed=42):
    """Predict births for `targets` (Region_ID, Year) using only `train` rows."""
    out = targets.copy()
    if method == "Random Forest":
        # Same idea as the notebook: Random Forest on region + year.
        rf = RandomForestRegressor(n_estimators=100, random_state=seed)
        rf.fit(train[["Region_ID", "Year"]], train[TARGET])
        out["Forecast"] = rf.predict(out[["Region_ID", "Year"]])
    else:
        preds = np.zeros(len(out))
        for rid, grp in train.groupby("Region_ID"):
            mask = (out["Region_ID"] == rid).to_numpy()
            if not mask.any():
                continue
            if grp["Year"].nunique() < 2:
                preds[mask] = grp[TARGET].iloc[-1]
            else:
                lr = LinearRegression().fit(grp[["Year"]], grp[TARGET])
                preds[mask] = lr.predict(out.loc[mask, ["Year"]])
        out["Forecast"] = preds
    out["Forecast"] = out["Forecast"].clip(lower=0).round().astype(int)
    return out


def forecast_births(df, method, years=5):
    regions = df[["Region_ID", "Region"]].drop_duplicates()
    start = int(df["Year"].max()) + 1
    future = pd.DataFrame([{"Region_ID": r.Region_ID, "Year": y}
                           for r in regions.itertuples() for y in range(start, start + years)])
    out = _fit_predict(df, future, method)
    out = out.merge(regions, on="Region_ID")
    out["Method"] = method
    return out[["Region_ID", "Region", "Year", "Forecast", "Method"]]


def national_by_year(df, value=TARGET):
    return df.groupby("Year", as_index=False)[value].sum()


def backtest(df):
    """Train on every year except the last, predict the last, compare with actual."""
    last = int(df["Year"].max())
    train, test = df[df["Year"] < last], df[df["Year"] == last]
    test = test[test["Region_ID"].isin(train["Region_ID"].unique())]   # NIR has no earlier data
    targets = test[["Region_ID", "Year"]]
    rows = test[["Region_ID", "Region", TARGET]].rename(columns={TARGET: "Actual"}).reset_index(drop=True)
    for m in FORECAST_METHODS:
        rows[m] = _fit_predict(train, targets, m)["Forecast"].to_numpy()
        rows[f"{m} error (%)"] = (rows[m] - rows["Actual"]) / rows["Actual"] * 100
    rows["Boundary-affected"] = rows["Region_ID"].isin(BOUNDARY_IDS)
    comparable = rows[~rows["Boundary-affected"]]
    summary = pd.DataFrame({
        "Method": FORECAST_METHODS,
        "MAPE (%) · comparable regions": [comparable[f"{m} error (%)"].abs().mean() for m in FORECAST_METHODS],
        "MAPE (%) · all regions": [rows[f"{m} error (%)"].abs().mean() for m in FORECAST_METHODS],
    })
    return last, rows, summary
