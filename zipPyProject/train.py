"""Train and evaluate the drowsiness model on all_windows.csv.

Usage: py train.py
Needs: pip install matplotlib joblib
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GroupKFold, cross_val_predict

FEATURES = ["ear_mean", "ear_std", "perclos", "blink_count", "blink_dur_mean",
            "microsleep_count", "max_closure_s", "mar_mean", "yawn_frac",
            "pitch_mean", "pitch_std"]
EYE_ONLY = ["ear_mean", "ear_std", "perclos", "blink_count", "blink_dur_mean",
            "microsleep_count", "max_closure_s"]
EYE_MOUTH = EYE_ONLY + ["mar_mean", "yawn_frac"]
DROWSY = {"tired", "falling_asleep", "fixed_stare"}   # used for the binary comparison

data = pd.read_csv("all_windows.csv")
data = data[(data["label"] != "unlabeled") & (data["face_frac"] >= 0.8)].copy()
data[FEATURES] = data[FEATURES].fillna(0)
print(f"{len(data)} usable windows from {data['session'].nunique()} sessions")
print(data["label"].value_counts(), "\n")

X, y, groups = data[FEATURES], data["label"], data["session"]
n_splits = min(5, groups.nunique())
cv = GroupKFold(n_splits=n_splits)   # whole sessions are held out: no leakage


def rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0)


# ---- 1. Multi-class model, session-wise cross-validation
pred = cross_val_predict(rf(), X, y, cv=cv, groups=groups)
print("=== Random forest, all states (session-wise CV) ===")
print(f"accuracy: {accuracy_score(y, pred):.3f} | macro F1: {f1_score(y, pred, average='macro'):.3f}")
print(classification_report(y, pred, zero_division=0))

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, xticks_rotation=30, cmap="Blues")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# ---- 2. Binary baseline vs model (drowsy-type vs not)
yb = y.isin(DROWSY).astype(int)
base_pred = (data["perclos"] > 0.15).astype(int)          # simple rule
model_pred = cross_val_predict(rf(), X, yb, cv=cv, groups=groups)
print("=== Binary: drowsy-type vs normal ===")
print(f"PERCLOS rule  (perclos > 0.15): accuracy {accuracy_score(yb, base_pred):.3f}, "
      f"F1 {f1_score(yb, base_pred):.3f}")
print(f"Random forest                 : accuracy {accuracy_score(yb, model_pred):.3f}, "
      f"F1 {f1_score(yb, model_pred):.3f}\n")

# ---- 3. Ablation: which feature groups matter?
print("=== Ablation (multi-class macro F1, session-wise CV) ===")
for name, cols in [("eyes only", EYE_ONLY), ("eyes + mouth", EYE_MOUTH), ("eyes + mouth + head", FEATURES)]:
    p = cross_val_predict(rf(), data[cols], y, cv=cv, groups=groups)
    print(f"{name:22s} {f1_score(y, p, average='macro'):.3f}")

# ---- 4. Final model on all data + feature importance
final = rf().fit(X, y)
joblib.dump(final, "model.joblib")
imp = pd.Series(final.feature_importances_, index=FEATURES).sort_values()
imp.plot.barh(figsize=(7, 5), title="Feature importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("\nSaved: confusion_matrix.png, feature_importance.png, model.joblib")