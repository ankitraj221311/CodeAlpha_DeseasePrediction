# train.py

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


# ==========================
# LOAD DATASET
# ==========================

print("Loading dataset...")

df = pd.read_csv("data/diabetes.csv")

print("\nDataset Shape:", df.shape)
print(df.head())


# ==========================
# DATA CLEANING
# ==========================

columns_with_zero_values = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for col in columns_with_zero_values:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================
# FEATURES & TARGET
# ==========================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]


# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ==========================
# FEATURE SCALING
# ==========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================
# MODEL 1
# LOGISTIC REGRESSION
# ==========================

print("\nTraining Logistic Regression...")

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)

lr_acc = accuracy_score(y_test, lr_pred)

print("Logistic Regression Accuracy:", round(lr_acc * 100, 2), "%")


# ==========================
# MODEL 2
# RANDOM FOREST
# ==========================

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train_scaled, y_train)

rf_pred = rf.predict(X_test_scaled)

rf_acc = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", round(rf_acc * 100, 2), "%")


# ==========================
# MODEL 3
# SVM
# ==========================

print("\nTraining SVM...")

svm = SVC(
    probability=True
)

svm.fit(X_train_scaled, y_train)

svm_pred = svm.predict(X_test_scaled)

svm_acc = accuracy_score(y_test, svm_pred)

print("SVM Accuracy:", round(svm_acc * 100, 2), "%")


# ==========================
# MODEL COMPARISON
# ==========================

scores = {
    "Logistic Regression": lr_acc,
    "Random Forest": rf_acc,
    "SVM": svm_acc
}

best_model_name = max(scores, key=scores.get)

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

for name, score in scores.items():
    print(f"{name}: {score*100:.2f}%")

print("\nBest Model:", best_model_name)


# ==========================
# SELECT BEST MODEL
# ==========================

if best_model_name == "Logistic Regression":
    best_model = lr
    predictions = lr_pred

elif best_model_name == "Random Forest":
    best_model = rf
    predictions = rf_pred

else:
    best_model = svm
    predictions = svm_pred


# ==========================
# CLASSIFICATION REPORT
# ==========================

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    predictions
))


# ==========================
# CREATE MODELS FOLDER
# ==========================

os.makedirs("models", exist_ok=True)


# ==========================
# SAVE MODEL
# ==========================

joblib.dump(
    best_model,
    "models/disease_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("\nModel saved successfully!")

print("models/disease_model.pkl")
print("models/scaler.pkl")

print("\nProject training completed successfully!")