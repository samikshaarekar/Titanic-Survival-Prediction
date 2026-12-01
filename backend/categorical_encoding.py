import pandas as pd
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

#1. set datadet paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

#2. load cleaned dataset
train = pd.read_csv(DATA_DIR / "train_cleaned.csv")
validation = pd.read_csv(DATA_DIR / "validation_cleaned.csv")
test = pd.read_csv(DATA_DIR / "test_cleaned.csv")

# Remove incorrectly spelled duplicate column
for df in [train, validation, test]:

    if "FarePerPErson" in df.columns:
        df.drop(columns=["FarePerPErson"], inplace=True)

    # Recalculate FarePerPerson after missing value treatment
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

    # Handle any remaining missing values
    df["FarePerPerson"] = df["FarePerPerson"].fillna(
        train["FarePerPerson"].median()
    )

#3. Identify categorical columns
categorical_features = ["Sex", "Embarked", "Title", "Deck"]

#4. separate categorical and  numerical columns
numerical_features = [
    col for col in train.columns
    if col not in categorical_features
]

#5. Create onehotencoder
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

#6. Fit encoder only on training data
train_encoded = encoder.fit_transform(
    train[categorical_features]
)

#7. Transform validation and testing data
validation_encoded = encoder.transform(
    validation[categorical_features]
)

test_encoded = encoder.transform(
    test[categorical_features]
)

#8. get encode column mane
encoded_columns = encoder.get_feature_names_out(
    categorical_features
)

#9. create functionto combine numerical and  encoded col
def combine_features(df, encoded_data):
    numerical_data = df[numerical_features].reset_index(drop=True)
    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoded_columns
    )
    return pd.concat(
        [numerical_data, encoded_df],
        axis=1
    )

#10. combine  features
train_final = combine_features(train, train_encoded)
validation_final = combine_features(validation, validation_encoded)
test_final = combine_features(test, test_encoded)

# 11. Save encoded datasets
train_final.to_csv(DATA_DIR / "train_encoded.csv", index=False)
validation_final.to_csv(DATA_DIR / "validation_encoded.csv", index=False)
test_final.to_csv(DATA_DIR / "test_encoded.csv", index=False)

# 12. Display results
print("Categorical encoding completed!")

print("\nEncoded Dataset Shapes:")
print("Training:", train_final.shape)
print("Validation:", validation_final.shape)
print("Testing:", test_final.shape)

print("\nEncoded Columns:")
print(encoded_columns.tolist())

print("\nRemaining Missing Values:")
print("Training:", train_final.isnull().sum().sum())
print("Validation:", validation_final.isnull().sum().sum())
print("Testing:", test_final.isnull().sum().sum())

print("\nAll encoded datasets saved successfully!")