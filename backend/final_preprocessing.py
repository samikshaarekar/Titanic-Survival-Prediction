import pandas as pd
import json
from pathlib import Path

#Project stetup
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

#Load scaled datasets
X_train = pd.read_csv(DATA_DIR / "train_scaled.csv")
X_validation = pd.read_csv(DATA_DIR / "validation_scaled.csv")
X_test = pd.read_csv(DATA_DIR / "test_scaled.csv")

#LOAD TARGET LABELS
y_train = pd.read_csv(DATA_DIR / "train_target.csv")
y_validation = pd.read_csv(DATA_DIR / "validation_target.csv")

#check features col
if list(X_train.columns) != list(X_validation.columns) or list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and validation columns do not match.")

if list(X_train.columns) != list(X_test.columns) or list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing columns do not match.")

#combine features and target labels
train_final = X_train.copy()
train_final["Survived"] = y_train["Survived"].values

validation_final = X_validation.copy()
validation_final["Survived"] = y_validation["Survived"].values

#save final datasets
train_final.to_csv(DATA_DIR / "train_final.csv", index=False)
validation_final.to_csv(DATA_DIR / "validation_final.csv", index=False)
X_test.to_csv(DATA_DIR / "test_final.csv", index=False)

#SAVE FEATURE NAMES FOR FUTURE model
feature_columns = list(X_train.columns)

with open(DATA_DIR / "feature_columns.json", "w") as file:
    json.dump(feature_columns, file, indent=4)

#Display results
print("\n--- Final dataset shape ---")
print("Training:", train_final.shape)
print("Validation:", validation_final.shape)
print("Testing:", X_test.shape)

print("/n--- Saved files ---")
print("train_final.csv")
print("validation_final.csv")
print("test_final.csv")
print("feature_columns.json")

print("\n Phase 3 preprocessing completed successfully!")