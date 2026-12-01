import pandas as pd
from pathlib import Path 
#Dataset Paths 
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

#load feature_engineered dataset
train = pd.read_csv(DATA_DIR / "train_engineered.csv")
test = pd.read_csv(DATA_DIR / "test_engineered.csv")

#Function on the check missing values
def check_missing_values(df, dataset_name):

    print(f"\n{dataset_name} Missing values")
    print("-"*40)

    missing = df.isnull().sum()
    percentage = (missing / len(df)) * 100

    result = pd.DataFrame({
        "Missing Values": missing,
        "Percentage": percentage.round(2)
    })
    result = result[result["Missing Values"] > 0]

    if result.empty:
        print("No Missing values found.")
    else:
        print(result)
        
#check training dataset
check_missing_values(train, "Training Dataset")

#check testing dataset
check_missing_values(test, "Testing Dataset")

#Display dataset Shapes
print("\nDataset Shapes:")
print("Train:", train.shape)
print("Test:", test.shape)