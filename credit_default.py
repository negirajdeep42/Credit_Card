"""
Credit Card Default Risk Prediction
-----------------------------------
Dataset : UCI "Default of Credit Card Clients" (Taiwan, 2005) - 30,000 customers
Target  : default.payment.next.month  (1 = default, 0 = no default)

Pipeline:
    1. Load data
    2. Data cleaning
    3. EDA (plots saved to outputs/)
    4. Feature engineering
    5. Train/test split + scaling
    6. Models: Logistic Regression, Decision Tree, Random Forest, SVM
    7. Evaluation + comparison (accuracy, precision, recall, F1, ROC-AUC)

Run:  python credit_default.py
"""

import json
import os
import warnings

import joblib

import matplotlib
matplotlib.use("Agg")  # save plots to files, no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)

from features import clean, engineer, NEW_FEATURES

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATA_PATH = os.path.join("data", "default of credit card clients.xls")
OUT_DIR = "outputs"
MODEL_DIR = "models"
RANDOM_STATE = 42
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def save(fig_name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, fig_name), dpi=110)
    plt.close()


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. LOADING DATA")
print("=" * 70)
df = pd.read_excel(DATA_PATH, header=1)          # first row is a title row
df = df.rename(columns={"default payment next month": "DEFAULT",
                        "PAY_0": "PAY_1"})       # make PAY_* names consistent
df = df.drop(columns=["ID"])
print("Shape:", df.shape)
print(df.head())

# ---------------------------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. DATA CLEANING")
print("=" * 70)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

df = clean(df)   # see features.py
print("EDUCATION values:", sorted(df["EDUCATION"].unique()))
print("MARRIAGE values :", sorted(df["MARRIAGE"].unique()))

# ---------------------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. EDA")
print("=" * 70)
print(df.describe().T[["mean", "std", "min", "max"]])

rate = df["DEFAULT"].mean()
print(f"\nDefault rate: {rate:.2%}  -> imbalanced dataset (handled with class_weight)")

# 3a. Target distribution
plt.figure(figsize=(5, 4))
ax = sns.countplot(x="DEFAULT", data=df, palette=["#4C72B0", "#DD8452"])
ax.set_xticklabels(["No default (0)", "Default (1)"])
ax.set_title("Target distribution")
save("01_target_distribution.png")

# 3b. Default rate by categorical features
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
labels = {"SEX": {1: "Male", 2: "Female"},
          "EDUCATION": {1: "Grad", 2: "Univ", 3: "HighSch", 4: "Other"},
          "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"}}
for ax, col in zip(axes, labels):
    r = df.groupby(col)["DEFAULT"].mean().rename(index=labels[col])
    r.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_title(f"Default rate by {col}")
    ax.set_ylabel("Default rate")
    ax.tick_params(axis="x", rotation=0)
save("02_default_rate_by_category.png")

# 3c. Numeric distributions by target
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x="LIMIT_BAL", hue="DEFAULT", bins=50, ax=axes[0], stat="density", common_norm=False)
axes[0].set_title("Credit limit by default status")
sns.histplot(data=df, x="AGE", hue="DEFAULT", bins=40, ax=axes[1], stat="density", common_norm=False)
axes[1].set_title("Age by default status")
save("03_limit_age_distribution.png")

# 3d. Most recent repayment status vs default
plt.figure(figsize=(8, 4))
df.groupby("PAY_1")["DEFAULT"].mean().plot(kind="bar", color="#DD8452")
plt.title("Default rate by last month's repayment status (PAY_1)\n(-2/-1/0 = paid on time, 1..8 = months delayed)")
plt.ylabel("Default rate")
save("04_default_by_pay_status.png")

# 3e. Correlation heatmap
plt.figure(figsize=(14, 11))
sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation matrix")
save("05_correlation_heatmap.png")

print("\nCorrelation with DEFAULT (top 10):")
print(df.corr()["DEFAULT"].drop("DEFAULT").sort_values(key=abs, ascending=False).head(10))

# ---------------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. FEATURE ENGINEERING")
print("=" * 70)
df = engineer(df)   # see features.py
new_feats = NEW_FEATURES
print("New features:", new_feats)
print("Correlation of new features with DEFAULT:")
print(df[new_feats + ["DEFAULT"]].corr()["DEFAULT"].drop("DEFAULT").sort_values(ascending=False))
print("Final shape:", df.shape)

# ---------------------------------------------------------------------------
# 5. TRAIN / TEST SPLIT + SCALING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. SPLIT & SCALE")
print("=" * 70)
X = df.drop(columns=["DEFAULT"])
y = df["DEFAULT"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# Fit scaler on TRAIN only (avoid data leakage), then transform both
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
print("Train:", X_train.shape, " Test:", X_test.shape)

# ---------------------------------------------------------------------------
# 6. MODELS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("6. TRAINING MODELS")
print("=" * 70)
# class_weight="balanced" makes the models pay more attention to the
# minority (default) class instead of just predicting "no default".
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                              random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                            class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10,
                                            class_weight="balanced", n_jobs=-1,
                                            random_state=RANDOM_STATE),
    "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced",
                     random_state=RANDOM_STATE),
}

# SVM is O(n^2) - train it on a 10k stratified sample to keep runtime reasonable
SVM_SAMPLE = 10000
svm_idx, _ = train_test_split(np.arange(len(y_train)), train_size=SVM_SAMPLE,
                              stratify=y_train, random_state=RANDOM_STATE)

results, probas = [], {}
for name, model in models.items():
    print(f"Training {name} ...")
    if name.startswith("SVM"):
        model.fit(X_train_s[svm_idx], y_train.iloc[svm_idx])
    else:
        model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    probas[name] = y_prob
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
    })
    print(classification_report(y_test, y_pred, target_names=["No default", "Default"], digits=3))

# ---------------------------------------------------------------------------
# 7. EVALUATION & COMPARISON
# ---------------------------------------------------------------------------
print("=" * 70)
print("7. MODEL COMPARISON")
print("=" * 70)
res = pd.DataFrame(results).set_index("Model").sort_values("ROC_AUC", ascending=False)
print(res.round(4))
res.round(4).to_csv(os.path.join(OUT_DIR, "model_comparison.csv"))

# ROC curves
plt.figure(figsize=(7, 6))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate (recall)")
plt.title("ROC curves")
plt.legend()
save("06_roc_curves.png")

# Confusion matrices
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, (name, model) in zip(axes, models.items()):
    cm = confusion_matrix(y_test, model.predict(X_test_s))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No def", "Default"], yticklabels=["No def", "Default"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
save("07_confusion_matrices.png")

# Metric comparison bar chart
res.plot(kind="bar", figsize=(11, 5))
plt.title("Model comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.legend(loc="lower right")
save("08_model_comparison.png")

# Feature importance (Random Forest)
rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
plt.figure(figsize=(8, 6))
imp[::-1].plot(kind="barh", color="#55A868")
plt.title("Top 15 feature importances (Random Forest)")
save("09_feature_importance.png")
print("\nTop 10 features (Random Forest):")
print(imp.head(10).round(4))

best = res.index[0]
print(f"\nBest model by ROC-AUC: {best}  (AUC = {res.loc[best, 'ROC_AUC']:.4f})")
print(f"All plots and model_comparison.csv saved to '{OUT_DIR}/'")

# ---------------------------------------------------------------------------
# 8. SAVE MODEL FOR THE WEBSITE
# ---------------------------------------------------------------------------
joblib.dump({"model": models[best], "scaler": scaler, "columns": list(X.columns),
             "model_name": best}, os.path.join(MODEL_DIR, "model.joblib"))
summary = {
    "best_model": best,
    "n_customers": int(len(df)),
    "default_rate": float(y.mean()),
    "metrics": res.round(4).reset_index().to_dict(orient="records"),
    "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in imp.head(10).items()],
}
with open(os.path.join(MODEL_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved {best} model to '{MODEL_DIR}/model.joblib' and metrics to '{MODEL_DIR}/summary.json'")
