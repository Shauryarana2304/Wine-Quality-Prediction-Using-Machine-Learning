import pandas as pd
import matplotlib

# Fix Matplotlib display error
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor

import joblib
import os

# Step 1: Load dataset
df = pd.read_csv("data/winequality-red.csv", sep=";")

# Step 2: Check original dataset
print("Original Dataset Shape:", df.shape)

# Step 3: Remove duplicate records
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)
print("Remaining Duplicates:", df.duplicated().sum())

# Step 4: Count wine quality scores
print("\nWine Quality Distribution:")
print(df["quality"].value_counts().sort_index())

# Step 5: Create count plot
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="quality")

plt.title("Wine Quality Distribution")
plt.xlabel("Wine Quality")
plt.ylabel("Number of Wines")

# Step 6: Save graph
plt.savefig("quality_distribution.png")

print("\nGraph saved successfully!")

plt.close()

# Step 7: Feature Distribution

df.hist(figsize=(12, 10), bins=20)

plt.tight_layout()

plt.savefig("feature_distribution.png")

print("Feature distribution graph saved successfully!")

plt.close()

# Step 8: Correlation Heatmap

plt.figure(figsize=(12, 8))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Wine Quality Correlation Heatmap")

plt.tight_layout()

plt.savefig("correlation_heatmap.png")

print("Correlation heatmap saved successfully!")

plt.close()

# Step 9: Separate Features and Target

X = df.drop("quality", axis=1)

y = df["quality"]

print("\nFeatures Shape:", X.shape)

print("Target Shape:", y.shape)

print("\nFeature Names:")
print(X.columns.tolist())

print("\nTarget Values:")
print(y.head())

# Step 10: Split Dataset into Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

# Step 11: Train Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# Step 12: Make Predictions

y_pred = model.predict(X_test)

print("\nActual Wine Quality:")
print(y_test.head(10).values)

print("\nPredicted Wine Quality:")
print(y_pred[:10].round(2))

# Step 13: Model Evaluation

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")

print("Mean Absolute Error (MAE):", round(mae, 3))

print("Mean Squared Error (MSE):", round(mse, 3))

print("Root Mean Squared Error (RMSE):", round(rmse, 3))

print("R2 Score:", round(r2, 3))

# Step 14: Random Forest Model

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Make Predictions
rf_pred = rf_model.predict(X_test)

# Evaluate Random Forest
rf_mae = mean_absolute_error(y_test, rf_pred)

rf_mse = mean_squared_error(y_test, rf_pred)

rf_rmse = rf_mse ** 0.5

rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Evaluation Results:")

print("MAE:", round(rf_mae, 3))
print("MSE:", round(rf_mse, 3))
print("RMSE:", round(rf_rmse, 3))
print("R2 Score:", round(rf_r2, 3))

# Step 15: Compare Models

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae, rf_mae],
    "MSE": [mse, rf_mse],
    "RMSE": [rmse, rf_rmse],
    "R2 Score": [r2, rf_r2]
})

print("\nModel Comparison:")
print(comparison)

# Select Best Model

if rf_r2 > r2:
    best_model = rf_model
    best_model_name = "Random Forest"
else:
    best_model = model
    best_model_name = "Linear Regression"

print("\nBest Model:", best_model_name)

# Step 16: Save Best Model

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/wine_quality_model.pkl")

print("\nBest Model Saved Successfully!")

print("Model Name:", best_model_name)

print("Model Location: models/wine_quality_model.pkl")

# Step 17: Load Saved Model

loaded_model = joblib.load("models/wine_quality_model.pkl")

print("\nSaved Model Loaded Successfully!")

# Test one sample
sample_data = X_test.iloc[[0]]

# Predict wine quality
sample_prediction = loaded_model.predict(sample_data)

print("\nPredicted Wine Quality:", round(sample_prediction[0], 2))
print("Actual Wine Quality:", y_test.iloc[0])