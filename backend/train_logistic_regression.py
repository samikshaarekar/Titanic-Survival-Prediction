import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

#project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

#load final dataset
train_data = pd.read_csv(DATA_DIR / "train_final.csv")
validation_data = pd.read_csv(DATA_DIR / "validation_final.csv")

#Separate features and target
X_train = train_data.drop(columns=["Survived"])
y_train = train_data["Survived"]

X_validation = validation_data.drop(columns=["Survived"])
y_validation = validation_data["Survived"]

#Check Feature Columns
if list(X_train.columns) != list(X_validation.columns):
    raise ValueError("Training and validation Features do not match.")

print("--- DATASET INFORMATION ---")
print("Training Features:", X_train.shape)
print("Validation Features:", X_validation.shape)

#Create Logistic Regression Model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

#Train the model
model.fit(X_train, y_train)

print("\nLogistic Regression model training completed!")

#Make predictions
y_pred = model.predict(X_validation)

#Evaluate the model
accuracy = accuracy_score(y_validation, y_pred)

print("\nClassification Report:")
print(classification_report(y_validation, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_validation, y_pred))

#save trained model
model_path = MODEL_DIR / "logistic_regression.pkl"
joblib.dump(model, model_path)

print("\nModel saved successfully at:", model_path)