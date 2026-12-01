import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Set paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# 2. Load feature-engineered datasets
train = pd.read_csv(DATA_DIR / "train_engineered.csv")
test = pd.read_csv(DATA_DIR / "test_engineered.csv")

# 3. Separate target variable
X = train.drop(columns=["Survived"])
y = train["Survived"]

# 4. Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", test.shape)

# 5. Calculate imputation values using training data only
age_median = X_train["Age"].median()
fare_median = X_train["Fare"].median()
embarked_mode = X_train["Embarked"].mode()[0]

print("\nCalculated Imputation Values")
print("Age Median:", age_median)
print("Fare Median:", fare_median)
print("Embarked Mode:", embarked_mode)

#6. Create a function to handle missing values
def handle_missing_values(df):
    df = df.copy()

    #Fill missing Age
    df["Age"] = df["Age"].fillna(age_median)

    #Fill missing Fare
    df["Fare"] = df["Fare"].fillna(fare_median)

    #Fill missing Embarked
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)

    #Recalculate FarePerPerson after filling Fare
    df["FarePerPErson"] = df["Fare"] / df["FamilySize"]

    return df

# 7. Apply treatment to all datasets
X_train = handle_missing_values(X_train)
X_val = handle_missing_values(X_val)
test = handle_missing_values(test)

# 8. Check missing values after treatment
print("\nMissing Values After Treatment")

print("\nTraining:")
print(X_train.isnull().sum()[X_train.isnull().sum() > 0])

print("\nValidation:")
print(X_val.isnull().sum()[X_val.isnull().sum() > 0])

print("\nTesting:")
print(test.isnull().sum()[test.isnull().sum() > 0])

# 9. Save treated datasets
X_train.to_csv(DATA_DIR / "train_imputed.csv", index=False)
X_val.to_csv(DATA_DIR / "validation_imputed.csv", index=False)
y_train.to_csv(DATA_DIR / "train_target.csv", index=False)
y_val.to_csv(DATA_DIR / "validation_target.csv", index=False)
test.to_csv(DATA_DIR / "test_imputed.csv", index=False)

print("\nMissing value treatment completed!")
print("All treated datasets saved successfully.")