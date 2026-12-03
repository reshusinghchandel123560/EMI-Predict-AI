# EMIPredict AI

## Intelligent Financial Risk Assessment Platform

EMIPredict AI is a machine learning-based financial risk assessment platform that predicts:

1. **EMI Eligibility** — Classification problem
2. **Maximum Recommended Monthly EMI** — Regression problem

The project uses multiple machine learning algorithms, MLflow for experiment tracking and model management, and Streamlit for an interactive web application.

---

## Project Objectives

The main objectives of EMIPredict AI are to:

- Assess whether a customer is eligible for EMI financing.
- Classify customers into:
  - Eligible
  - High Risk
  - Not Eligible
- Predict the maximum recommended monthly EMI amount.
- Compare multiple machine learning models.
- Track experiments and metrics using MLflow.
- Provide an interactive Streamlit application for predictions, EDA, model comparison, MLflow monitoring, and data management.

---

## Machine Learning Problems

### 1. Classification

The classification model predicts:

```text
Eligible
High_Risk
Not_Eligible
```

Models used:
Logistic Regression
Random Forest Classifier
XGBoost Classifier

Evaluation metrics:
Accuracy
Precision
Recall
F1 Score
2. Regression

The regression model predicts:
Maximum Monthly EMI

Models used:
Linear Regression
Random Forest Regressor
XGBoost Regressor

Evaluation metrics:
MAE
RMSE
R²
MAPE
Dataset

The project uses financial and customer information including:
Age
Gender
Marital Status
Education
Monthly Salary
Employment Type
Years of Employment
Company Type
House Type
Monthly Rent
Family Size
Dependents
School Fees
College Fees
Travel Expenses
Groceries & Utilities
Other Monthly Expenses
Existing Loans
Current EMI Amount
Credit Score
Bank Balance
Emergency Fund
EMI Scenario
Requested Loan Amount
Requested Tenure

Target variables:
emi_eligibility
max_monthly_emi


Project Architecture:

                    EMI Dataset
                         |
                         v
               Data Preprocessing
                         |
                         v
                Feature Engineering
                         |
             +-----------+-----------+
             |                       |
             v                       v
       Classification            Regression
             |                       |
      +------+------+          +-----+------+
      |      |      |          |     |      |
   Logistic Random XGBoost    Linear Random XGBoost
   Regression Forest         Regression Forest
      |      |      |          |     |      |
      +------+------+          +-----+------+
             |                       |
             +-----------+-----------+
                         |
                         v
                       MLflow
                         |
                         v
                  Model Registry
                         |
                         v
                    Streamlit App


Project Structure:

EMI Predict/
│
├── app/
│   └── app.py
│
├── data/
│   ├── cleaned_EMI_dataset.csv
│   ├── emi_prediction_dataset.csv
│   └── engineered_EMI_dataset.csv
│
├── artifacts/
│   ├── classification_results.csv
│   ├── regression_results.csv
│   ├── classification/
│   └── regression/
│
├── models/
│   ├── classification/
│   │   ├── logistic_regression.joblib
│   │   ├── random_forest.joblib
│   │   └── xgboost.joblib
│   │
│   └── regression/
│       ├── linear_regression.joblib
│       ├── random_forest.joblib
│       └── xgboost.joblib
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── prediction.py
│   ├── register_models.py
│   ├── train_classification.py
│   └── train_regression.py
│
├── requirements.txt
├── mlflow.db
└── README.md
Streamlit Application

The Streamlit application provides the following sections:
EMI Prediction

Users can enter customer and financial information to receive:

EMI eligibility prediction
Maximum recommended monthly EMI
EDA

The application provides interactive exploration of:

Dataset overview
EMI eligibility distribution
EMI scenario distribution
Salary and EMI relationship
Credit score distribution
Financial feature correlations
Model Performance

Classification and regression models can be compared using their evaluation metrics.

MLflow

The application displays:

MLflow experiments
Classification runs
Regression runs
Registered models
Data Management

The application provides CRUD functionality:

Create records
Read/view records
Update records
Delete records
MLflow

MLflow is used for:

Experiment tracking
Parameter logging
Metric logging
Artifact logging
Model tracking
Model registration

Experiments:
EMIPredict - Classification
EMIPredict - Regression

Registered models:

EMIPredict_Classification
EMIPredict_Regression
Installation
1. Clone the repository
git clone <YOUR_GITHUB_REPOSITORY_URL>

Navigate into the project:

cd "EMI Predict"
2. Install dependencies
pip install -r requirements.txt
Running the Project
Run the Streamlit application

From the project root:

streamlit run app/app.py

The application will open in the browser.

Running the ML Pipeline
Step 1 — Data preprocessing
python src/data_preprocessing.py
Step 2 — Feature engineering
python src/feature_engineering.py
Step 3 — Classification training
python src/train_classification.py
Step 4 — Regression training
python src/train_regression.py
Step 5 — Register models
python src/register_models.py
MLflow UI

Start MLflow using:

mlflow ui --backend-store-uri sqlite:///mlflow.db

Open:

http://127.0.0.1:5000

The MLflow dashboard allows comparison of model experiments and metrics.

Model Selection:
For classification, the best model is selected based primarily on:

F1 Score

For regression, the best model is selected based primarily on:

RMSE

Lower RMSE indicates lower prediction error.

Current Classification Results:
The classification models achieved the following results during development:

Model	Accuracy	F1 Score
Logistic Regression	89.93%	0.8801
Random Forest	94.48%	0.9268
XGBoost	95.39%	0.9380

Based on F1 Score, XGBoost was the best-performing classification model.

Technologies Used: 
Python
Pandas
NumPy
Scikit-learn
XGBoost
MLflow
Streamlit
Joblib
Key Features
Data preprocessing
Feature engineering
Exploratory Data Analysis
Classification modeling
Regression modeling
Model comparison
MLflow experiment tracking
MLflow model registry
Real-time predictions
Interactive Streamlit dashboard
Financial data CRUD operations
Future Deployment

The application can be deployed using Streamlit Cloud.

Deployment flow:

GitHub Repository
       |
       v
Streamlit Cloud
       |
       v
Public EMIPredict AI Application


Author : Reshu - EMI Predict project 
