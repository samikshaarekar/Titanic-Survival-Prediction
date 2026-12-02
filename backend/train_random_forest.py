import pandas as pd
import joblib

from pathlib import Path 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import(
    accuracy_score,
    classification_report,
    confusion_matrix
)

#Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

#Load dataset
train_data = pd.read_csv(DATA_DIR / "train_final.csv")
validation_data = pd.read_csv(DATA_DIR / "validation_final.csv")

#Deparate feature & target 
X_train = train_data.drop(columns=["Survived"])
y_train = train_data["Survived"]

X_validation = validation_data.drop(columns=["Survived"])
y_validation = validation_data["Survived"]

#Check feature Columns
if list(X_train.columns) != list(X_validation.columns):
    raise ValueError("Training and validation features do not match")

print("--- DATASET INFORMATION ---")
print("Training features:", X_train.shape)
print("Validation features:", X_validation.shape)

#Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    min_samples_split=5,
    random_state=42
)

#Train model
model.fit(X_train, y_train)
print("\nRandom forest Model training completed!")

#make prediction 
y_pred = model.predict(X_validation)

#Evaluate the model
accuracy = accuracy_score(y_validation, y_pred)

print("\n--- MODEL EVALUATION ---")
print("Accuracy:",round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_validation,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_validation, y_pred))

#Save model
model_path = MODEL_DIR / "random_forest.pkl"
joblib.dump(model, model_path)

print("\nModel saved successfully at:", model_path)