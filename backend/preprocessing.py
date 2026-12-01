import pandas as pd
from pathlib import Path    

#1. Set Dataset Path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR =BASE_DIR / "data"

train_path = DATA_DIR / "train.csv"
test_path = DATA_DIR / "test.csv"

# 2. Load Dataset
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("Original dataset shapes:")
print("Train:", train.shape)
print("Test:", test.shape)

#3. Feature Engineering
def feature_engineering(df):
    df = df.copy()

    #Extract passenger title from name
    df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")
    
    #Combine uncommon titles into rare
    df["Title"] = df["Title"].replace(
        ["Lady", "Countess", "Capt", "Col", "Don", "Dr",
        "Major", "Rev", "Sir", "Jonkheer", "Dona"],
        "Rare"
    )
    #Standardize similar titles
    df["Title"] = df ["Title"].replace({
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs"
    })
    #Create FamilySize feature
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

    #Crete IsAlone feature
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    #Check whether cabin information is available
    df["HasCabin"] = df["Cabin"].notna().astype(int)

    #Extract deck from cabin
    df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

    #Calcculated Fare per family menber
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

    #Remove colums that we don't need as moadel features
    df = df.drop(
        columns=["Name", "Ticket", "Cabin"],
        errors="ignore"
    )

    return df

#4. Apply Feature Engineering to both datasets
train_engineered = feature_engineering(train)
test_engineered = feature_engineering(test)

#5. Save the feature engineered dataset
train_output = DATA_DIR / "train_engineered.csv"
test_output = DATA_DIR / "test_engineered.csv"

train_engineered.to_csv(train_output,  index=False)
test_engineered.to_csv(test_output, index=False)

#6. Display results
print("\nFeature Engineering Completed!")

print("\nNew training dataset shape:", train_engineered.shape)
print("New testing dataset shape:", test_engineered.shape)

print("\nNew Columns:")
print(train_engineered.columns.tolist())

print("\ntraining dataset preview:")
print(train_engineered.head())

print("\nFiles saved successfully:")
print(train_output)
print(test_output)

