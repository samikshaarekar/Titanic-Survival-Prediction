import pandas as pd
from pathlib import Path

#project path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

#load processed data
train = pd.read_csv(DATA_DIR / "train_scaled.csv")
validation = pd.read_csv(DATA_DIR / "validation_scaled.csv")
test = pd.read_csv(DATA_DIR / "test_scaled.csv")

#load target labels
y_train = pd.read_csv(DATA_DIR / "train_target.csv")
y_validation = pd.read_csv(DATA_DIR / "validation_target.csv")

datasets = {
    "Training": train,
    "Validation": validation,
    "Testing": test
    }

#1. display dataset shapes
print("\n----  DATASET SHAPES ----")

for name, df in datasets.items():
    print(f"{name}: {df.shape}")

#2.check missing value
print("\n--- MISSIN VALUES ---")

for name, df in datasets.items():
    print(f"\n{name}:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    if df.isnull().sum().sum() == 0:
        print("No missing values found.")

# 3. check target labels
print("\n--- TARGET LABELS ---")
print("Training target shape:",y_train.shape)
print("Validation target shape:",y_validation.shape)

print("\nTraining survival distribution:")
print(y_train["Survived"].value_counts())

print("\nValidation survival distribution:")
print(y_validation["Survived"].value_counts())

#4. check remaining categorical values
print("\n---- DATA TYPES ----")
print("Training data types:")
print(train.dtypes)

#5. cHECK sCALED NUMERICAL VALUES
numerical_features = [
    "Age", "Fare", "FarePerPerson", "SibSp", "Parch", "FamilySize"
]

print("\n----SCALED FEATURE MEANS ----")
print(train[numerical_features].mean().round(3))

print("\n----SCALED FEATURE STANDARD DEVIATIONS ----")
print(train[numerical_features].std().round(3))

# 6. Verify row alignment
print("\n--- ROW ALIGNMENT ---")
print("Training features:", len(train))
print("Training targets:", len(y_train))
print("Validation features:", len(validation))
print("Validation targets:", len(y_validation))

if len(train) == len(y_train) and len(validation) == len(y_validation):
    print("Feature and target row counts match.")
else:
    print("WARNING: Feature and target row counts do not match.")

print("\nPreprocessing validation completed.")