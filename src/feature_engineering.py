import pandas as pd
import numpy as np
import os


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = "data/cleaned_EMI_dataset.csv"
OUTPUT_PATH = "data/engineered_EMI_dataset.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(INPUT_PATH):

        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    print("Loading cleaned dataset...")

    df = pd.read_csv(INPUT_PATH)

    print(
        f"Loaded {len(df):,} records."
    )

    return df


# ============================================================
# FINANCIAL FEATURE ENGINEERING
# ============================================================

def create_financial_features(df):

    print("\nCreating financial features...")

    # --------------------------------------------------------
    # Total monthly expenses
    # --------------------------------------------------------

    df["total_monthly_expenses"] = (
        df["monthly_rent"]
        + df["school_fees"]
        + df["college_fees"]
        + df["travel_expenses"]
        + df["groceries_utilities"]
        + df["other_monthly_expenses"]
    )

    # --------------------------------------------------------
    # Total existing financial burden
    # --------------------------------------------------------

    df["total_monthly_debt"] = (
        df["current_emi_amount"]
        + df["total_monthly_expenses"]
    )

    # --------------------------------------------------------
    # Debt-to-income ratio
    # --------------------------------------------------------

    df["debt_to_income_ratio"] = (
        df["total_monthly_debt"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Expense-to-income ratio
    # --------------------------------------------------------

    df["expense_to_income_ratio"] = (
        df["total_monthly_expenses"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Existing EMI-to-income ratio
    # --------------------------------------------------------

    df["emi_to_income_ratio"] = (
        df["current_emi_amount"]
        / df["monthly_salary"].replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Disposable income
    # --------------------------------------------------------

    df["disposable_income"] = (
        df["monthly_salary"]
        - df["total_monthly_debt"]
    )

    # --------------------------------------------------------
    # Emergency fund coverage
    # --------------------------------------------------------

    df["emergency_fund_months"] = (
        df["emergency_fund"]
        / df["total_monthly_expenses"].replace(
            0,
            np.nan
        )
    )

    # --------------------------------------------------------
    # Requested loan to salary ratio
    # --------------------------------------------------------

    df["loan_to_annual_income_ratio"] = (
        df["requested_amount"]
        / (
            df["monthly_salary"] * 12
        ).replace(0, np.nan)
    )

    # --------------------------------------------------------
    # Loan tenure in years
    # --------------------------------------------------------

    df["requested_tenure_years"] = (
        df["requested_tenure"] / 12
    )

    # --------------------------------------------------------
    # Age groups
    # --------------------------------------------------------

    df["age_group"] = pd.cut(
        df["age"],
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

    # --------------------------------------------------------
    # Employment stability
    # --------------------------------------------------------

    df["employment_stability"] = pd.cut(
        df["years_of_employment"],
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

    # --------------------------------------------------------
    # Credit score category
    # --------------------------------------------------------

    df["credit_score_category"] = pd.cut(
        df["credit_score"],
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

    # --------------------------------------------------------
    # Replace infinite values
    # --------------------------------------------------------

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # --------------------------------------------------------
    # Fill newly-created numerical missing values
    # --------------------------------------------------------

    numerical_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns

    for column in numerical_columns:

        if df[column].isnull().sum() > 0:

            df[column] = df[column].fillna(
                df[column].median()
            )

    print(
        "Financial feature engineering completed."
    )

    return df


# ============================================================
# SAVE DATA
# ============================================================

def save_data(df):

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nEngineered dataset saved to:"
        f"\n{OUTPUT_PATH}"
    )

    print(
        f"Final shape: {df.shape}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    df = create_financial_features(df)

    save_data(df)


if __name__ == "__main__":
    main()