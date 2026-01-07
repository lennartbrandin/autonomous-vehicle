## we have two class 0 and 1. 
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib


# ---------- LOAD DATA ----------
data = pd.read_csv("train_data.csv")

X = data[["pupil_h_ratio", "head_yaw"]]
y = data["label"]


# ---------- SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ---------- SCALE ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------- TRAIN ----------
model = LogisticRegression(
    class_weight="balanced",
    solver="lbfgs"
)
model.fit(X_train_scaled, y_train)


# ---------- EVALUATE ----------
y_pred = model.predict(X_test_scaled)

print("\nClassification report:")
print(classification_report(y_test, y_pred))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))


# ---------- INSPECT ----------
print("\nModel coefficients:")
print(f"pupil_h_ratio: {model.coef_[0][0]:.3f}")
print(f"head_yaw     : {model.coef_[0][1]:.3f}")
print(f"bias         : {model.intercept_[0]:.3f}")


# ---------- SAVE ----------
joblib.dump(model, "turn_classifier.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel + scaler saved.")
