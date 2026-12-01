
import pandas as pd

# Load datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("FIRST FIVE RECORDS:")
print(train.head())

print("\nTRAINING DATASET SHAPE:")
print(train.shape)

print("\nTESTING DATASET SHAPE:")
print(test.shape)

print("\nDATASET COLUMNS:")
print(train.columns.tolist())

print("\nMISSING VALUES:")
print(train.isnull().sum())

print("\nSURVIVAL DISTRIBUTION:")
print(train["Survived"].value_counts())

print("\nDATASET INFORMATION:")
train.info()
