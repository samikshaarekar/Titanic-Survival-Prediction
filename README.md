## Titanic-Survival-Prediction
# About the Project

Titanic Survival Prediction is a Machine Learning project that predicts whether a passenger would have survived the Titanic disaster based on passenger information such as age, gender, ticket class, and fare.

The project aims to develop a full-stack web application using Machine Learning, FastAPI, and React.js.

# Technologies Used

1.Language: Python 3.12

2.Data Analysis: Pandas, NumPy

3.Visualization: Matplotlib, Seaborn

4.Machine Learning: Scikit-learn

5.Backend: FastAPI

6.Frontend: React.js, Vite

7.Database: PostgreSQL

8.Deployment: Vercel, Render

9.Version Control: Git and GitHub

# Dataset
The project uses the Titanic dataset from Kaggle:
train.csv – 891 records, 12 columns.
test.csv – 418 records, 11 columns.

Project Workflow

1.Dataset Collection

2.Exploratory Data Analysis (EDA)

3.Data Preprocessing

4.Feature Engineering

5.Machine Learning Model Development

6.FastAPI Backend Development

7.React.js Frontend Development

8.Database Integration

9.Deployment

# Current Progress

# Project Progress

# Phase 1 – Project Setup

Project folder structure created.

Python virtual environment configured.

Dependencies installed.

GitHub repository created.

Titanic dataset downloaded and organized.

# Phase 2 – Exploratory Data Analysis (EDA)

Survival distribution analysis.

Gender and survival analysis.

Passenger class and survival analysis.

Age and fare distribution.

Missing values and duplicate analysis.

Descriptive statistics.

# Phase 3 – Data Preprocessing and Feature Engineering

Created new features: Title, FamilySize, IsAlone, HasCabin, Deck and FarePerPerson.

Identified and treated missing values.

Separated PassengerId from model features.

Applied One-Hot Encoding.

Applied StandardScaler.

Validated processed datasets.

Prepared final training, validation and testing datasets.

# Phase 4 – Machine Learning Model Development

Completed training and evaluation of three classification models:

- Logistic Regression – 83.80% accuracy
- Random Forest – 82.12% accuracy
- Decision Tree – 77.65% accuracy

**Best Performing Model:** Logistic Regression

The Logistic Regression model was selected based on its validation accuracy.

Trained models and the selected best model are saved using Joblib in the `backend/model/` directory.

Model performance comparison is saved in `backend/data/model_comparison.csv`.

Status: Completed

# Current Dataset Preparation Results

Dataset      Rows   Features

Training     712       35

Validation   179       35 

Testing      418       35

The training and validation datasets also contain the Survived target column.

# Upcoming Phases

Phase 5: FastAPI Backend Development

Phase 6: React.js Frontend Development

Phase 7: PostgreSQL Database Integration

Phase 8: Deployment

# Project Goal

To develop an interactive web application that accepts passenger details and predicts the probability of survival using a trained machine learning model.
