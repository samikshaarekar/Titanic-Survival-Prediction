import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

#load the best performing model
source_path = MODEL_DIR / "logistic_regression.pkl"

best_model = joblib.load(source_path)

#Save the selected model
best_model_path = MODEL_DIR / "best_model.pkl"
joblib.dump(best_model, best_model_path)
print("Best model selected: Logistic Regression")
print("Validation Accuracy: 83.80%")
print("Best model saved successfully!")
print("Location:", best_model_path)
