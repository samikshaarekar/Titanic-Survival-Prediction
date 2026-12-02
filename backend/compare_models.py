import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

# Load validation dataset
validation_data = pd.read_csv(DATA_DIR / "validation_final.csv")

X_validation = validation_data.drop(columns=["Survived"])
y_validation = validation_data["Survived"]

#Load Trained models
models = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl"
}
results = []

#Evaluate each model
for model_name, file_name in models.items():
    model_path = MODEL_DIR / file_name
    model = joblib.load(model_path)
    prediction = model.predict(X_validation)

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_validation, prediction) * 100, 2),
        "Precision": round(precision_score(y_validation, prediction, zero_division=0), 3),
        "Recall": round(recall_score(y_validation, prediction, zero_division=0), 3),
        "F1 Score": round(f1_score(y_validation, prediction, zero_division=0), 3)
    })

    #create comparisom table
    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values(
        by="Accuracy",
        ascending=False
    )

    print("\n--- MODEL PERFORMANCE COMPARISON ---")
    print(comparison.to_string(index=False))

    #Save comparsion Result
    comparison.to_csv(
        DATA_DIR / "model_comparsion.csv",
        index=False
    )

    print("\nComparsion saved successfully!")
    print("File: backend/data/model_comparsion.csv")