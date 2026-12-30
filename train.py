"""Mini Project End-to-End ML: prediksi customer churn (CRISP-DM).

Jalankan: python train.py
Keluaran: models/churn_pipeline.joblib, figures/*.png, reports/metrics.json
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
SEED = 42
for d in ("models", "figures", "reports"):
    (ROOT / d).mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / name, dpi=150)
    plt.close()


# 1. Data understanding
df = pd.read_csv(ROOT / "data" / "telco.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
X = df.drop(columns=["customerID", "Churn"])
X["SeniorCitizen"] = X["SeniorCitizen"].map({0: "No", 1: "Yes"})
y = (df["Churn"] == "Yes").astype(int)

eda = {
    "rows": len(df), "columns": df.shape[1],
    "missing_total_charges": int(df["TotalCharges"].isna().sum()),
    "duplicates": int(df.drop(columns="customerID").duplicated().sum()),
    "churn_count": int(y.sum()), "churn_rate": float(y.mean()),
    "churn_by": {c: y.groupby(X[c]).mean().round(4).to_dict()
                 for c in ["Contract", "InternetService", "PaymentMethod"]},
    "median_tenure": {str(k): float(v) for k, v in X.groupby(y)["tenure"].median().items()},
    "median_monthly": {str(k): float(v) for k, v in X.groupby(y)["MonthlyCharges"].median().items()},
}

df["Churn"].value_counts().plot.bar(rot=0, title="Distribusi target (Churn)")
save("eda_target.png")
fig, ax = plt.subplots(figsize=(7, 4))
y.groupby(X["Contract"]).mean().plot.bar(ax=ax, rot=0, title="Proporsi churn per jenis kontrak")
save("eda_contract.png")
fig, ax = plt.subplots(figsize=(7, 4))
for label, name in [(0, "Tidak churn"), (1, "Churn")]:
    ax.hist(X.loc[y == label, "tenure"], bins=24, alpha=.6, label=name)
ax.set(xlabel="tenure (bulan)", ylabel="jumlah pelanggan", title="Lama berlangganan")
ax.legend()
save("eda_tenure.png")

# 2. Data preparation (dipelajari hanya dari data latih, di dalam pipeline)
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat),
])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# 3. Modeling
models = {
    "Logistic Regression": (LogisticRegression(max_iter=3000), {
        "clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED), {
        "clf__n_estimators": [200, 400], "clf__max_depth": [6, 10, None],
        "clf__min_samples_leaf": [1, 5, 10], "clf__class_weight": [None, "balanced"]}),
    "SVM (RBF)": (SVC(), {
        "clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01],
        "clf__class_weight": [None, "balanced"]}),
}
scoring = ["roc_auc", "average_precision", "f1", "recall", "precision", "accuracy"]
fitted, results = {}, {}
for name, (clf, grid) in models.items():
    gs = GridSearchCV(Pipeline([("prep", prep), ("clf", clf)]), grid, cv=cv,
                      scoring=scoring, refit="roc_auc", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    i = gs.best_index_
    results[name] = {
        "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
        "cv": {s: float(gs.cv_results_[f"mean_test_{s}"][i]) for s in scoring},
        "cv_std_auc": float(gs.cv_results_["std_test_roc_auc"][i]),
    }
    fitted[name] = gs.best_estimator_
    print(name, results[name], flush=True)

# Model dipilih dari skor CV, bukan dari data uji.
best = max(results, key=lambda n: results[n]["cv"]["roc_auc"])

# Threshold dipilih dari prediksi out-of-fold data latih (maksimum F1).
from sklearn.model_selection import cross_val_predict
method = "predict_proba" if hasattr(fitted[best], "predict_proba") else "decision_function"
oof = cross_val_predict(fitted[best], X_tr, y_tr, cv=cv, method=method)
if oof.ndim == 2:
    oof = oof[:, 1]
grid_t = np.quantile(oof, np.linspace(.05, .95, 181))
threshold = float(grid_t[np.argmax([f1_score(y_tr, oof >= t) for t in grid_t])])


def scores(model):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_te)[:, 1]
    return model.decision_function(X_te)


def metrics(pred, s):
    return {"roc_auc": roc_auc_score(y_te, s), "average_precision": average_precision_score(y_te, s),
            "f1": f1_score(y_te, pred), "recall": recall_score(y_te, pred),
            "precision": precision_score(y_te, pred), "accuracy": accuracy_score(y_te, pred)}


# 4. Evaluation
for name, m in fitted.items():
    results[name]["test"] = metrics(m.predict(X_te), scores(m))
pred_t = (scores(fitted[best]) >= threshold).astype(int)

fig, ax = plt.subplots(figsize=(8, 4.5))
pd.DataFrame({n: {k: r["cv"][k] for k in ["roc_auc", "f1", "recall", "precision", "accuracy"]}
              for n, r in results.items()}).plot.bar(ax=ax, rot=0)
ax.set(ylim=(0, 1), title="Perbandingan performa (rata-rata 5-fold CV)")
ax.legend(loc="lower right")
save("model_comparison.png")
for disp, fname, title in [(RocCurveDisplay, "roc.png", "Kurva ROC (data uji)"),
                           (PrecisionRecallDisplay, "pr.png", "Kurva Precision-Recall (data uji)")]:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in fitted.items():
        disp.from_estimator(m, X_te, y_te, ax=ax, name=name)
    ax.set_title(title)
    save(fname)
ConfusionMatrixDisplay(confusion_matrix(y_te, pred_t), display_labels=["Tidak", "Churn"]).plot(cmap="Blues")
plt.title(f"{best}, threshold {threshold:.2f}")
save("confusion_matrix.png")

imp = permutation_importance(fitted[best], X_te, y_te, scoring="roc_auc", n_repeats=20,
                             random_state=SEED, n_jobs=-1)
top = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(10)
top[::-1].plot.barh(figsize=(7, 5), title="Permutation importance (penurunan ROC-AUC)")
save("feature_importance.png")

# 5. Simpan pipeline lengkap
joblib.dump({"pipeline": fitted[best], "threshold": threshold, "model_name": best},
            ROOT / "models" / "churn_pipeline.joblib", compress=3)
json.dump({"eda": eda, "n_train": len(X_tr), "n_test": len(X_te), "best": best,
           "threshold": threshold, "results": results,
           "test_at_threshold": metrics(pred_t, scores(fitted[best])),
           "confusion": confusion_matrix(y_te, pred_t).tolist(),
           "importance": top.to_dict()},
          open(ROOT / "reports" / "metrics.json", "w"), indent=2)
print("BEST", best, threshold)
