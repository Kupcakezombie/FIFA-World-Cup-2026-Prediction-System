"""
Phase 3: Train 5 models with time-based split
Models: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import os, json, pickle

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

BASE = "File Path"
OUTPUT = os.path.join(BASE, "output")
PARQUET = os.path.join(OUTPUT, "training_dataset_v2.parquet")
MODELS_DIR = os.path.join(OUTPUT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 70)
print("PHASE 3: TRAIN MODELS")
print("=" * 70)

# 1. Load data

print("\n1. Loading dataset...")
df = pd.read_parquet(PARQUET)
print(f"   Shape: {df.shape}")

# Capture target
y = df["target"].values

# Feature columns (exclude target)
feature_cols = [c for c in df.columns if c != "target"]
X = df[feature_cols].copy()

# 2. Handle missing values

print("2. Handling missing values...")
squad_cols = [c for c in feature_cols if "squad" in c or "mv" in c or "top5" in c]
print(f"   Filling {len(squad_cols)} squad columns with 0")
for c in squad_cols:
    X[c] = X[c].fillna(0)

rank_cols = [c for c in feature_cols if "fifa_rank" in c or "fifa_points" in c or "rank_diff" in c or "points_diff" in c]
print(f"   Filling {len(rank_cols)} FIFA columns with median")
for c in rank_cols:
    X[c] = X[c].fillna(X[c].median())

print(f"   Remaining NaNs: {X.isnull().sum().sum()}")

# 3. Time-based split

print("3. Time-based split...")
# Re-read match dates, sort to match parquet ordering
matches = pd.read_excel(os.path.join(BASE, "Master Data.xlsx"), 
                        sheet_name="All International Matches")
matches["date"] = pd.to_datetime(matches["date"])
matches_sorted = matches.sort_values("date").reset_index(drop=True)
train_end_idx = matches_sorted[matches_sorted["date"] <= pd.Timestamp("2022-12-31")].shape[0]

print(f"   Train: rows 0 to {train_end_idx}")
print(f"   Val: rows {train_end_idx} to {len(X)}")

X_train, X_val = X.iloc[:train_end_idx], X.iloc[train_end_idx:]
y_train, y_val = y[:train_end_idx], y[train_end_idx:]

# Scale features for LR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print(f"   Train: {X_train.shape[0]} rows, Val: {X_val.shape[0]} rows")
print(f"   Train target distribution: {np.bincount(y_train.astype(int))}")
print(f"   Val target distribution: {np.bincount(y_val.astype(int))}")

# 4. Train models

print("\n4. Training models...")

results = {}
models = {}

# Logistic Regression
print("\n   [1/5] Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_val_scaled)
acc_lr = accuracy_score(y_val, y_pred_lr)
results["Logistic Regression"] = {
    "accuracy": acc_lr,
    "classification_report": classification_report(y_val, y_pred_lr, output_dict=True,
                                                     target_names=["Away Win", "Draw", "Home Win"])
}
models["Logistic Regression"] = lr
print(f"      Accuracy: {acc_lr:.4f}")

# Random Forest
print("\n   [2/5] Random Forest...")
rf = RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=5,
                             random_state=42, n_jobs=-1, verbose=0)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_val)
acc_rf = accuracy_score(y_val, y_pred_rf)
results["Random Forest"] = {
    "accuracy": acc_rf,
    "classification_report": classification_report(y_val, y_pred_rf, output_dict=True,
                                                     target_names=["Away Win", "Draw", "Home Win"])
}
models["Random Forest"] = rf
print(f"      Accuracy: {acc_rf:.4f}")

# XGBoost
print("\n   [3/5] XGBoost...")
xgb_model = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
    colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
    random_state=42, n_jobs=-1, verbosity=0
)
xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
y_pred_xgb = xgb_model.predict(X_val)
acc_xgb = accuracy_score(y_val, y_pred_xgb)
results["XGBoost"] = {
    "accuracy": acc_xgb,
    "classification_report": classification_report(y_val, y_pred_xgb, output_dict=True,
                                                     target_names=["Away Win", "Draw", "Home Win"])
}
models["XGBoost"] = xgb_model
print(f"      Accuracy: {acc_xgb:.4f}")

# LightGBM
print("\n   [4/5] LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
    colsample_bytree=0.8, class_weight="balanced",
    random_state=42, n_jobs=-1, verbose=-1
)
lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="multi_logloss")
y_pred_lgb = lgb_model.predict(X_val)
acc_lgb = accuracy_score(y_val, y_pred_lgb)
results["LightGBM"] = {
    "accuracy": acc_lgb,
    "classification_report": classification_report(y_val, y_pred_lgb, output_dict=True,
                                                     target_names=["Away Win", "Draw", "Home Win"])
}
models["LightGBM"] = lgb_model
print(f"      Accuracy: {acc_lgb:.4f}")

# CatBoost
print("\n   [5/5] CatBoost...")
cat_model = CatBoostClassifier(
    iterations=300, depth=6, learning_rate=0.1, verbose=0, random_seed=42
)
cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
y_pred_cat = cat_model.predict(X_val)
acc_cat = accuracy_score(y_val, y_pred_cat)
results["CatBoost"] = {
    "accuracy": acc_cat,
    "classification_report": classification_report(y_val, y_pred_cat, output_dict=True,
                                                     target_names=["Away Win", "Draw", "Home Win"])
}
models["CatBoost"] = cat_model
print(f"      Accuracy: {acc_cat:.4f}")

# 5. Results summary

print("\n" + "=" * 70)
print("MODEL PERFORMANCE SUMMARY (Validation 2023-2026)")
print("=" * 70)
for name, res in sorted(results.items(), key=lambda x: x[1]["accuracy"], reverse=True):
    cr = res["classification_report"]
    print(f"\n  {name:25s}  Accuracy: {res['accuracy']:.4f}")
    print(f"  {'':25s}  Away Win: prec={cr['Away Win']['precision']:.3f} rec={cr['Away Win']['recall']:.3f} f1={cr['Away Win']['f1-score']:.3f}")
    print(f"  {'':25s}  Draw:     prec={cr['Draw']['precision']:.3f} rec={cr['Draw']['recall']:.3f} f1={cr['Draw']['f1-score']:.3f}")
    print(f"  {'':25s}  Home Win: prec={cr['Home Win']['precision']:.3f} rec={cr['Home Win']['recall']:.3f} f1={cr['Home Win']['f1-score']:.3f}")

# 6. Save models, scaler, results

print("\n6. Saving models...")
for name, model in models.items():
    fname = name.lower().replace(" ", "_") + ".pkl"
    path = os.path.join(MODELS_DIR, fname)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"   Saved: {fname}")

with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)
print("   Saved: scaler.pkl")

with open(os.path.join(MODELS_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)
print("   Saved: results.json")

# Save feature names
with open(os.path.join(MODELS_DIR, "feature_names.json"), "w") as f:
    json.dump(feature_cols, f)
print("   Saved: feature_names.json")

print(f"\n   All models saved to: {MODELS_DIR}")
print("\n" + "=" * 70)
print("PHASE 3 COMPLETE")
print("=" * 70)
