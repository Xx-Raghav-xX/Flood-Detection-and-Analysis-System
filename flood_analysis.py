"""
Flood Detection System — AI Analysis & Model Training
Author: Raghav Chhabra
Trains a Random Forest Classifier to predict flood risk categories
from water level and temperature data. Generates evaluation reports
and visualizations.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib.pyplot as plt
plt.switch_backend("Agg")  # Non-interactive backend (no GUI needed)
import seaborn as sns
import joblib
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

# Fix Windows terminal encoding for emoji/unicode support
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# ─── CONFIG ──────────────────────────────────────────────
MODEL_DIR   = "model"
CSV_FILE    = "flood_data.csv"
RISK_LABELS = ["Low", "Medium", "High", "Critical"]
RISK_COLORS = ["#34d399", "#fbbf24", "#fb923c", "#f87171"]

os.makedirs(MODEL_DIR, exist_ok=True)

# ─── 1. LOAD DATA ───────────────────────────────────────
print("=" * 55)
print("  🤖 FLOOD RISK AI — Training Pipeline")
print("=" * 55)

try:
    df = pd.read_csv(CSV_FILE)
    print(f"\n  📊 Loaded {len(df)} records from {CSV_FILE}")
except FileNotFoundError:
    print(f"\n  ❌ {CSV_FILE} not found! Run generate_data.py first.")
    exit(1)

# Quick data summary
print(f"  📈 Temperature : {df['temperature'].min():.1f}°C → {df['temperature'].max():.1f}°C")
print(f"  📈 Water Level : {df['water_level'].min():.1f}cm → {df['water_level'].max():.1f}cm")
print(f"  📈 Flood Risk  : {df['flood_risk'].min():.2f}   → {df['flood_risk'].max():.2f}")


# ─── 2. FEATURE ENGINEERING ─────────────────────────────
def classify_risk(r):
    if r < 0.3:  return 0   # Low
    elif r < 0.6: return 1  # Medium
    elif r < 0.8: return 2  # High
    else:          return 3  # Critical

df["risk_category"] = df["flood_risk"].apply(classify_risk)

cat_counts = df["risk_category"].value_counts().sort_index()
print("\n  Risk Distribution:")
for i, label in enumerate(RISK_LABELS):
    count = cat_counts.get(i, 0)
    bar = "█" * (count // 5)
    print(f"    {label:>8}: {count:>4}  {bar}")


# ─── 3. PREPARE FEATURES ────────────────────────────────
feature_cols = ["water_level", "temperature"]
X = df[feature_cols]
y = df["risk_category"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n  🔀 Train: {len(X_train)} samples | Test: {len(X_test)} samples")


# ─── 4. TRAIN MODEL ─────────────────────────────────────
print("\n  ⏳ Training Random Forest (100 trees)...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

train_acc = model.score(X_train, y_train)
test_acc  = model.score(X_test, y_test)
print(f"  ✅ Training Accuracy : {train_acc:.3f}")
print(f"  ✅ Testing Accuracy  : {test_acc:.3f}")


# ─── 5. EVALUATION ──────────────────────────────────────
y_pred = model.predict(X_test)

report_str = classification_report(y_test, y_pred, target_names=RISK_LABELS, zero_division=0)
print(f"\n  📋 Classification Report:\n")
for line in report_str.split("\n"):
    print(f"    {line}")

# Cross-validation
cv_scores = cross_val_score(model, X_scaled, y, cv=5)
print(f"\n  🔄 5-Fold Cross-Validation: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")


# ─── 6. SAVE MODEL & SCALER ─────────────────────────────
joblib.dump(model, os.path.join(MODEL_DIR, "flood_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# Save metadata
metadata = {
    "features": feature_cols,
    "labels": RISK_LABELS,
    "train_accuracy": round(train_acc, 4),
    "test_accuracy": round(test_acc, 4),
    "cv_mean": round(cv_scores.mean(), 4),
    "cv_std": round(cv_scores.std(), 4),
    "n_estimators": 100,
    "total_samples": len(df),
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n  💾 Model saved to {MODEL_DIR}/flood_model.pkl")
print(f"  💾 Scaler saved to {MODEL_DIR}/scaler.pkl")


# ─── 7. VISUALIZATIONS ──────────────────────────────────
print("\n  🎨 Generating visualizations...")
plt.style.use("dark_background")
fig_params = {"facecolor": "#0a0e17", "edgecolor": "none"}

# ---- Plot 1: Confusion Matrix ----
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 5.5), facecolor="#0a0e17")
ax.set_facecolor("#0a0e17")
sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
            xticklabels=RISK_LABELS, yticklabels=RISK_LABELS,
            linewidths=0.5, linecolor="#1e293b", ax=ax,
            annot_kws={"size": 14, "weight": "bold"})
ax.set_xlabel("Predicted", fontsize=12, color="#94a3b8")
ax.set_ylabel("Actual", fontsize=12, color="#94a3b8")
ax.set_title("Confusion Matrix", fontsize=14, color="#e2e8f0", pad=15)
ax.tick_params(colors="#94a3b8")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150, **fig_params)
plt.close()

# ---- Plot 2: Feature Importance ----
importances = model.feature_importances_
fig, ax = plt.subplots(figsize=(7, 4), facecolor="#0a0e17")
ax.set_facecolor("#0a0e17")
bars = ax.barh(feature_cols, importances, color=["#22d3ee", "#fbbf24"], height=0.5,
               edgecolor="none")
ax.set_xlabel("Importance", fontsize=12, color="#94a3b8")
ax.set_title("Feature Importance", fontsize=14, color="#e2e8f0", pad=15)
ax.tick_params(colors="#94a3b8")
for bar, val in zip(bars, importances):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", color="#e2e8f0", fontsize=12)
ax.set_xlim(0, max(importances) * 1.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_color("#1e293b")
ax.spines["left"].set_color("#1e293b")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "feature_importance.png"), dpi=150, **fig_params)
plt.close()

# ---- Plot 3: Water Level vs Risk Scatter ----
fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0a0e17")
ax.set_facecolor("#0a0e17")
scatter = ax.scatter(df["water_level"], df["flood_risk"],
                     c=df["risk_category"], cmap="RdYlGn_r",
                     alpha=0.7, s=20, edgecolors="none")
ax.set_xlabel("Water Level (cm)", fontsize=12, color="#94a3b8")
ax.set_ylabel("Flood Risk", fontsize=12, color="#94a3b8")
ax.set_title("Water Level vs. Flood Risk", fontsize=14, color="#e2e8f0", pad=15)
ax.tick_params(colors="#94a3b8")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_color("#1e293b")
ax.spines["left"].set_color("#1e293b")
cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1, 2, 3])
cbar.ax.set_yticklabels(RISK_LABELS)
cbar.ax.tick_params(colors="#94a3b8")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "water_vs_risk.png"), dpi=150, **fig_params)
plt.close()

# ---- Plot 4: Risk Distribution ----
fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="#0a0e17")
ax.set_facecolor("#0a0e17")
ax.hist(df["flood_risk"], bins=30, color="#22d3ee", edgecolor="#0e7490", alpha=0.85)
ax.axvline(0.3, color="#34d399", linestyle="--", linewidth=1.5, label="Low/Medium (0.3)")
ax.axvline(0.6, color="#fbbf24", linestyle="--", linewidth=1.5, label="Medium/High (0.6)")
ax.axvline(0.8, color="#f87171", linestyle="--", linewidth=1.5, label="High/Critical (0.8)")
ax.set_xlabel("Flood Risk Score", fontsize=12, color="#94a3b8")
ax.set_ylabel("Frequency", fontsize=12, color="#94a3b8")
ax.set_title("Flood Risk Distribution", fontsize=14, color="#e2e8f0", pad=15)
ax.legend(fontsize=9, facecolor="#111827", edgecolor="#1e293b", labelcolor="#e2e8f0")
ax.tick_params(colors="#94a3b8")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_color("#1e293b")
ax.spines["left"].set_color("#1e293b")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "risk_distribution.png"), dpi=150, **fig_params)
plt.close()

print("  ✅ Saved 4 plots to model/ directory")


# ─── 8. SAMPLE PREDICTION ───────────────────────────────
print("\n  🔮 Sample Predictions:")
samples = [
    [10.0, 28.0],   # Low water
    [45.0, 32.0],   # Medium water
    [72.0, 35.0],   # High water
    [90.0, 30.0],   # Critical water
]
for water, temp in samples:
    scaled = scaler.transform([[water, temp]])
    pred = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]
    conf = proba[pred] * 100
    print(f"    Water: {water:>5.1f}cm | Temp: {temp:.1f}°C → {RISK_LABELS[pred]:>8} ({conf:.0f}% confidence)")

print("\n" + "=" * 55)
print("  ✅ Analysis Complete!")
print("=" * 55)