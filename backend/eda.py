import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load training dataset
df = pd.read_csv("data/train.csv")

#Display First five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

#Display dataset shapeDATASET INFORMATION
print("\nDATASET INFORMATION:")
print(df.info())

#Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

#Check missing vakue
print("\nMISSING VALUES:")
print(df.isnull().sum())

#Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

#Survival count
print("\nSURVIVAL COUNT:")
print(df["Survived"].value_counts())

#Survival Percentage
print("\nSURVIVAL PERCENTAGE:")
print(df["Survived"].value_counts(normalize=True) * 100)

#$Visualization1 = Overall Survival Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Survived")

plt.title("Titanic Survival Distribution")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()

#Visualization2 = Gender vs survival
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival Based on Gender")
plt.xlabel("Gender")
plt.ylabel("Number of passengers")
plt.show()

#Visualization3 = Passenger Class vs Survival
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival Based on Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.show()

#Visualization4 = Age distribution of passengers
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="Age", bins=30, kde=True)
plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.show()

#Visualization5 = Fare vs survival
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Survived", y="Fare")
plt.title("Ticket Fare vs Survival")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Ticket Fare")
plt.show()