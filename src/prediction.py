import pandas as pd
import joblib


# ============================================================
# MODEL PATHS
# ============================================================

CLASSIFICATION_MODEL = (
    "models/classification/xgboost.joblib"
)

REGRESSION_MODEL = (
    "models/regression/xgboost.joblib"
)


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    classification_model = joblib.load(
        CLASSIFICATION_MODEL
    )

    regression_model = joblib.load(
        REGRESSION_MODEL
    )

    return (
        classification_model,
        regression_model
    )


# ============================================================
# CREATE FINANCIAL FEATURES
# ============================================================

def create_features(data):

    data = data.copy()

    data["total_monthly_expenses"] = (
        data["monthly_rent"]
        + data["school_fees"]
        + data["college_fees"]
        + data["travel_expenses"]
        + data["groceries_utilities"]
        + data["other_monthly_expenses"]
    )

    data["total_monthly_debt"] = (
        data["current_emi_amount"]
        + data["total_monthly_expenses"]
    )

    data["debt_to_income_ratio"] = (
        data["total_monthly_debt"]
        / data["monthly_salary"].replace(
            0,
            1
        )
    )

    data["expense_to_income_ratio"] = (
        data["total_monthly_expenses"]
        / data["monthly_salary"].replace(
            0,
            1
        )
    )

    data["emi_to_income_ratio"] = (
        data["current_emi_amount"]
        / data["monthly_salary"].replace(
            0,
            1
        )
    )

    data["disposable_income"] = (
        data["monthly_salary"]
        - data["total_monthly_debt"]
    )

    data["emergency_fund_months"] = (
        data["emergency_fund"]
        / data["total_monthly_expenses"].replace(
            0,
            1
        )
    )

    data["loan_to_annual_income_ratio"] = (
        data["requested_amount"]
        / (
            data["monthly_salary"] * 12
        ).replace(
            0,
            1
        )
    )

    data["requested_tenure_years"] = (
        data["requested_tenure"] / 12
    )

    data["age_group"] = pd.cut(
        data["age"],
        bins=[
            0,
            30,
            40,
            50,
            60,
            100
        ],
        labels=[
            "18-30",
            "31-40",
            "41-50",
            "51-60",
            "60+"
        ]
    )

    data["employment_stability"] = pd.cut(
        data["years_of_employment"],
        bins=[
            -1,
            2,
            5,
            10,
            float("inf")
        ],
        labels=[
            "Low",
            "Moderate",
            "High",
            "Very High"
        ]
    )

    data["credit_score_category"] = pd.cut(
        data["credit_score"],
        bins=[
            0,
            580,
            670,
            740,
            800,
            900
        ],
        labels=[
            "Poor",
            "Fair",
            "Good",
            "Very Good",
            "Excellent"
        ]
    )

    return data


# ============================================================
# PREDICT
# ============================================================

def predict(customer_data):

    classification_model, regression_model = (
        load_models()
    )

    customer_df = pd.DataFrame(
        [customer_data]
    )

    customer_df = create_features(
        customer_df
    )

    eligibility_number = (
        classification_model.predict(
            customer_df
        )[0]
    )

    eligibility_mapping = {
        0: "Not_Eligible",
        1: "High_Risk",
        2: "Eligible"
    }

    eligibility = eligibility_mapping.get(
        int(eligibility_number),
        str(eligibility_number)
    )

    max_emi = regression_model.predict(
        customer_df
    )[0]

    return {
        "emi_eligibility": eligibility,
        "max_monthly_emi": round(
            max_emi,
            2
        )
    }