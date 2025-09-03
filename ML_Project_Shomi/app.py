# app.py
# Student Semester Marks Prediction (BSCS style)
# Author: Shumaila Abid (BSCS - 4th Semester)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Optional LSTM (if tensorflow installed)
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from sklearn.preprocessing import MinMaxScaler
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# Paths
DATA_PATH = os.path.join("data", "student_marks.csv")
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load Dataset
df = pd.read_csv(DATA_PATH)
print("\nDataset Preview:\n", df.head())
print("\nShape:", df.shape)

FEATURES = ["Programming","DataStructures","Algorithms","Database","OperatingSystems","SoftwareEngineering","Attendance","GPA_Last"]
TARGET = "Final_Percentage"

X = df[FEATURES]
y = df[TARGET]

# 2. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 3. Random Forest
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("\nRandom Forest → MSE:", mean_squared_error(y_test, y_pred_rf), " R2:", r2_score(y_test, y_pred_rf))
joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.pkl"))

# 4. SVM
svm = SVR(kernel="rbf")
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)
print("\nSVM → MSE:", mean_squared_error(y_test, y_pred_svm), " R2:", r2_score(y_test, y_pred_svm))
joblib.dump(svm, os.path.join(MODELS_DIR, "svm.pkl"))

# 5. Optional LSTM
if TF_AVAILABLE:
    print("\nRunning LSTM...")
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_scaled, y, test_size=0.20, random_state=42)

    X_train_lstm = X_train_s.reshape((X_train_s.shape[0], X_train_s.shape[1], 1))
    X_test_lstm = X_test_s.reshape((X_test_s.shape[0], X_test_s.shape[1], 1))

    lstm = Sequential()
    lstm.add(LSTM(64, input_shape=(X_train_lstm.shape[1], 1)))
    lstm.add(Dense(1))
    lstm.compile(optimizer="adam", loss="mse")
    lstm.fit(X_train_lstm, y_train_s, epochs=30, batch_size=4, verbose=0)

    y_pred_lstm = lstm.predict(X_test_lstm).flatten()
    print("LSTM → MSE:", mean_squared_error(y_test_s, y_pred_lstm), " R2:", r2_score(y_test_s, y_pred_lstm))

# 6. Feature Importance (RF)
fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature Importance:\n", fi)

# 7. Visualizations
plt.figure(figsize=(10,6))
plt.scatter(range(len(y_test)), y_test, label="Actual")
plt.scatter(range(len(y_test)), y_pred_rf, label="Random Forest")
plt.scatter(range(len(y_test)), y_pred_svm, label="SVM")
plt.title("Actual vs Predicted (Test Data)")
plt.xlabel("Sample Index")
plt.ylabel("Final Percentage")
plt.legend()
plt.savefig("results_comparison.png")
plt.show()

plt.figure(figsize=(8,4))
fi.plot(kind="bar")
plt.title("Feature Importance (Random Forest)")
plt.savefig("feature_importance.png")
plt.show()

# 8. Interactive Prediction
print("\n--- Predict New Student ---")
sample = []
defaults = [85,80,82,78,80,81,90,3.2]
for i, col in enumerate(FEATURES):
    val = input(f"{col} (default {defaults[i]}): ")
    if val.strip() == "":
        sample.append(defaults[i])
    else:
        sample.append(float(val))

row = pd.DataFrame([sample], columns=FEATURES)
print("\nPrediction → RF:", rf.predict(row)[0], " SVM:", svm.predict(row)[0])
