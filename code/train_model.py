import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# CREATE REQUIRED FOLDERS
# =====================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# =====================================================
# LOAD DATASET
# =====================================================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

df = pd.read_excel("dataset/flood dataset.xlsx")

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# =====================================================
# HANDLE MISSING VALUES
# =====================================================

df.fillna(df.mean(numeric_only=True), inplace=True)

# =====================================================
# FEATURES & TARGET
# =====================================================

X = df.drop("flood", axis=1)
y = df["flood"]

feature_names = X.columns.tolist()

print("\nFlood Distribution")
print(df["flood"].value_counts())

print("\nFlood Distribution (%)")
print(df["flood"].value_counts(normalize=True) * 100)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================================
# FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# STORE RESULTS
# =====================================================

results = {}

def evaluate_model(name, model, scaled=False):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if scaled:
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy*100:.2f}%")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    results[name] = {
        "accuracy": accuracy,
        "model": model
    }
    # =====================================================
# DECISION TREE
# =====================================================

decision_tree = DecisionTreeClassifier(
    random_state=42
)

evaluate_model(
    "Decision Tree",
    decision_tree,
    scaled=False
)

# =====================================================
# RANDOM FOREST
# =====================================================

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

evaluate_model(
    "Random Forest",
    random_forest,
    scaled=False
)

# =====================================================
# KNN
# =====================================================

knn = KNeighborsClassifier(
    n_neighbors=5
)

evaluate_model(
    "KNN",
    knn,
    scaled=True
)

# =====================================================
# XGBOOST
# =====================================================

xgboost = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

evaluate_model(
    "XGBoost",
    xgboost,
    scaled=True
)
# =====================================================
# MODEL COMPARISON
# =====================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

comparison = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": [
        results[model]["accuracy"] for model in results
    ]
})

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
).reset_index(drop=True)

comparison["Accuracy (%)"] = comparison["Accuracy"] * 100

print(comparison[["Model", "Accuracy (%)"]])

# =====================================================
# SAVE MODEL COMPARISON GRAPH
# =====================================================

plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy (%)"]
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")

plt.tight_layout()

plt.savefig("results/model_comparison.png")

plt.close()

print("\nAccuracy graph saved successfully!")
# =====================================================
# SAVE BEST MODEL
# =====================================================

best_model_name = comparison.iloc[0]["Model"]

print("\n" + "=" * 60)
print(f"BEST MODEL : {best_model_name}")
print("=" * 60)

best_model = results[best_model_name]["model"]

# Train the best model on the COMPLETE dataset
if best_model_name in ["KNN", "XGBoost"]:
    best_model.fit(scaler.transform(X), y)
else:
    best_model.fit(X, y)

# =====================================================
# SAVE FILES
# =====================================================

joblib.dump(best_model, "models/floods.save")
joblib.dump(scaler, "models/transform.save")
joblib.dump(feature_names, "models/feature_names.pkl")

print("\nFiles saved successfully.")

print("\nModel Saved Successfully!")
print("✓ models/floods.save")
print("✓ models/transform.save")
print("✓ models/feature_names.pkl")

print("\nAccuracy Graph Saved!")
print("✓ results/model_comparison.png")

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)