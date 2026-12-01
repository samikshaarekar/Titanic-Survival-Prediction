import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

#1. Set dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

#Load encoded darasets
train = pd.read_csv(DATA_DIR / "train_encoded.csv")
validation = pd.read_csv(DATA_DIR / "validation_encoded.csv")
test = pd.read_csv(DATA_DIR / "test_encoded.csv")

#3. Select numerical col for scaling
numerical_features = [
    "Age",
    "Fare",
    "FarePerPerson",
    "SibSp",
    "Parch",
    "FamilySize"
]
#4. create StandardScaler
scaler = StandardScaler()

#5. Fit on training data
train[numerical_features] = scaler.fit_transform(train[numerical_features])

#6. Transform validation and testing data
validation[numerical_features] = scaler.transform(validation[numerical_features])

test[numerical_features] = scaler.transform(test[numerical_features])

#7. save the scaler model
joblib.dump(scaler, MODEL_DIR / "standard_scaler.pkl")

#8. save scaled dataset
train.to_csv(DATA_DIR / "train_scaled.csv", index=False)
validation.to_csv(DATA_DIR / "validation_scaled.csv", index=False)
test.to_csv(DATA_DIR / "test_scaled.csv", index=False)

#9. Display results
print("Feature scaling completed!")

print("\nScaled Dataset Shapes:")
print("Training:", train.shape)
print("Validation:", validation.shape)
print("Testing:", test.shape)

print("\nTraining Feature Means:")
print(train[numerical_features].mean().round(2))

print("\nTraining Feature Standard Deviations:")
print(train[numerical_features].std().round(2))

print("\nSaved scaler successfully!")
print("All scaled datasets saved successfully!")