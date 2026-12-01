
import pandas as pd
from pathlib import Path

# 1. Set dataset paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# 2. Load treated datasets
train = pd.read_csv(DATA_DIR / "train_imputed.csv")
validation = pd.read_csv(DATA_DIR / "validation_imputed.csv")
test = pd.read_csv(DATA_DIR / "test_imputed.csv")

# 3. Separate PassengerId
train_ids = train["PassengerId"].copy()
validation_ids = validation["PassengerId"].copy()
test_ids = test["PassengerId"].copy()

# 4. Remove unnecessary columns
columns_to_remove = ["PassengerId", "Title:"]

train = train.drop(columns=columns_to_remove, errors="ignore")
validation = validation.drop(columns=columns_to_remove, errors="ignore")
test = test.drop(columns=columns_to_remove, errors="ignore")

# 5. Save cleaned datasets
train.to_csv(DATA_DIR / "train_cleaned.csv", index=False)
validation.to_csv(DATA_DIR / "validation_cleaned.csv", index=False)
test.to_csv(DATA_DIR / "test_cleaned.csv", index=False)

# 6. Save passenger IDs separately
train_ids.to_csv(DATA_DIR / "train_ids.csv", index=False)
validation_ids.to_csv(DATA_DIR / "validation_ids.csv", index=False)
test_ids.to_csv(DATA_DIR / "test_ids.csv", index=False)

# 7. Display results
print("Unnecessary columns removed successfully!")

print("\nCleaned Dataset Shapes:")
print("Training:", train.shape)
print("Validation:", validation.shape)
print("Testing:", test.shape)

print("\nRemaining Columns:")
print(train.columns.tolist())

print("\nPassenger IDs saved separately.")
