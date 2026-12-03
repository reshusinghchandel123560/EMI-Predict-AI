import pandas as pd
import os


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/emi_prediction_dataset.csv"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    print("Loading dataset...")

    # low_memory=False prevents the DtypeWarning
    df = pd.read_csv(DATA_PATH, low_memory=False)

    print("Dataset loaded successfully!")

    return df


# ============================================================
# 3. BASIC DATA INFORMATION
# ============================================================

def display_basic_information(df):

    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    print(f"\nNumber of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nColumn names:")
    for column in df.columns:
        print(f"- {column}")


# ============================================================
# 4. CONVERT NUMERICAL COLUMNS
# ============================================================

def convert_numeric_columns(df):

    print("\n" + "=" * 60)
    print("CONVERTING NUMERICAL COLUMNS")
    print("=" * 60)

    numeric_columns = [
        "age",
        "monthly_salary",
        "years_of_employment",
        "monthly_rent",
        "family_size",
        "dependents",
        "school_fees",
        "college_fees",
        "travel_expenses",
        "groceries_utilities",
        "other_monthly_expenses",
        "current_emi_amount",
        "credit_score",
        "bank_balance",
        "emergency_fund",
        "requested_amount",
        "requested_tenure",
        "max_monthly_emi"
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            print(f"Converted: {column}")

    return df


# ============================================================
# 5. CHECK MISSING VALUES
# ============================================================

def display_missing_values(df):

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if len(missing) == 0:

        print("\nNo missing values found.")

    else:

        print("\nColumns containing missing values:")

        for column, count in missing.items():

            percentage = (count / len(df)) * 100

            print(
                f"{column}: "
                f"{count} missing "
                f"({percentage:.2f}%)"
            )


# ============================================================
# 6. HANDLE MISSING VALUES
# ============================================================

def handle_missing_values(df):

    print("\n" + "=" * 60)
    print("HANDLING MISSING VALUES")
    print("=" * 60)

    # --------------------------------------------------------
    # Categorical columns
    # --------------------------------------------------------

    categorical_columns = [
        "gender",
        "marital_status",
        "education",
        "employment_type",
        "company_type",
        "house_type",
        "existing_loans",
        "emi_scenario",
        "emi_eligibility"
    ]

    for column in categorical_columns:

        if column in df.columns:

            if df[column].isnull().sum() > 0:

                df[column] = df[column].fillna(
                    df[column].mode()[0]
                )

                print(
                    f"Filled missing categorical values: "
                    f"{column}"
                )

    # --------------------------------------------------------
    # Numerical columns
    # --------------------------------------------------------

    numerical_columns = [
        "age",
        "monthly_salary",
        "years_of_employment",
        "monthly_rent",
        "family_size",
        "dependents",
        "school_fees",
        "college_fees",
        "travel_expenses",
        "groceries_utilities",
        "other_monthly_expenses",
        "current_emi_amount",
        "credit_score",
        "bank_balance",
        "emergency_fund",
        "requested_amount",
        "requested_tenure"
    ]

    for column in numerical_columns:

        if column in df.columns:

            if df[column].isnull().sum() > 0:

                median_value = df[column].median()

                df[column] = df[column].fillna(
                    median_value
                )

                print(
                    f"Filled missing numerical values: "
                    f"{column}"
                )

    return df


# ============================================================
# 7. REMOVE DUPLICATES
# ============================================================

def remove_duplicates(df):

    print("\n" + "=" * 60)
    print("DUPLICATE CHECK")
    print("=" * 60)

    duplicate_count = df.duplicated().sum()

    print(f"Duplicate rows found: {duplicate_count}")

    if duplicate_count > 0:

        df = df.drop_duplicates()

        print(
            f"Removed {duplicate_count} duplicate rows."
        )

    else:

        print("No duplicate rows to remove.")

    return df


# ============================================================
# 8. FINAL DATA QUALITY CHECK
# ============================================================

def final_quality_check(df):

    print("\n" + "=" * 60)
    print("FINAL DATA QUALITY CHECK")
    print("=" * 60)

    print(f"\nFinal number of rows: {len(df)}")

    print("\nRemaining missing values:")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if len(missing) == 0:

        print("No missing values!")

    else:

        print(missing)

    print("\nFinal data types:")

    print(df.dtypes)


# ============================================================
# 9. SAVE CLEAN DATASET
# ============================================================

def save_clean_dataset(df):

    output_path = "data/cleaned_EMI_dataset.csv"

    df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("DATASET SAVED")
    print("=" * 60)

    print(
        f"\nClean dataset saved to:\n"
        f"{output_path}"
    )


# ============================================================
# 10. MAIN PROGRAM
# ============================================================

def main():

    # Load
    df = load_data()

    # Basic information
    display_basic_information(df)

    # Convert numerical columns
    df = convert_numeric_columns(df)

    # Check missing values
    display_missing_values(df)

    # Handle missing values
    df = handle_missing_values(df)

    # Remove duplicates
    df = remove_duplicates(df)

    # Final check
    final_quality_check(df)

    # Save
    save_clean_dataset(df)


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()