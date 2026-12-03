import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "C:/Users/mansi/Desktop/ML/EMI Predict/data/cleaned_EMI_dataset.csv"
OUTPUT_DIR = "artifacts/eda"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    print("Loading cleaned dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")

    return df


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

def create_output_directory():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


# ============================================================
# DATASET SUMMARY
# ============================================================

def dataset_summary(df):

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"\nRows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nClassification target distribution:")

    print(
        df["emi_eligibility"]
        .value_counts()
    )

    print("\nRegression target statistics:")

    print(
        df["max_monthly_emi"]
        .describe()
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def plot_eligibility_distribution(df):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="emi_eligibility"
    )

    plt.title(
        "EMI Eligibility Distribution"
    )

    plt.xlabel("EMI Eligibility")

    plt.ylabel("Number of Customers")

    plt.tight_layout()

    path = f"{OUTPUT_DIR}/eligibility_distribution.png"

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# CREDIT SCORE VS ELIGIBILITY
# ============================================================

def plot_credit_score_vs_eligibility(df):

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="emi_eligibility",
        y="credit_score"
    )

    plt.title(
        "Credit Score vs EMI Eligibility"
    )

    plt.xlabel("EMI Eligibility")

    plt.ylabel("Credit Score")

    plt.tight_layout()

    path = (
        f"{OUTPUT_DIR}/"
        "credit_score_vs_eligibility.png"
    )

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# SALARY VS EMI
# ============================================================

def plot_salary_vs_emi(df):

    sample = df.sample(
        min(10000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=sample,
        x="monthly_salary",
        y="max_monthly_emi",
        hue="emi_eligibility",
        alpha=0.5
    )

    plt.title(
        "Monthly Salary vs Maximum Monthly EMI"
    )

    plt.xlabel("Monthly Salary")

    plt.ylabel("Maximum Monthly EMI")

    plt.tight_layout()

    path = (
        f"{OUTPUT_DIR}/"
        "salary_vs_max_emi.png"
    )

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# EXISTING EMI VS ELIGIBILITY
# ============================================================

def plot_existing_emi(df):

    sample = df.sample(
        min(10000, len(df)),
        random_state=42
    )

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=sample,
        x="emi_eligibility",
        y="current_emi_amount"
    )

    plt.title(
        "Existing EMI vs Eligibility"
    )

    plt.xlabel("EMI Eligibility")

    plt.ylabel("Current EMI Amount")

    plt.tight_layout()

    path = (
        f"{OUTPUT_DIR}/"
        "existing_emi_vs_eligibility.png"
    )

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# CREDIT SCORE DISTRIBUTION
# ============================================================

def plot_credit_score_distribution(df):

    plt.figure(figsize=(9, 6))

    sns.histplot(
        data=df,
        x="credit_score",
        bins=30,
        kde=True
    )

    plt.title(
        "Credit Score Distribution"
    )

    plt.xlabel("Credit Score")

    plt.ylabel("Number of Customers")

    plt.tight_layout()

    path = (
        f"{OUTPUT_DIR}/"
        "credit_score_distribution.png"
    )

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# SCENARIO DISTRIBUTION
# ============================================================

def plot_scenario_distribution(df):

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        y="emi_scenario",
        order=df["emi_scenario"].value_counts().index
    )

    plt.title(
        "EMI Scenario Distribution"
    )

    plt.xlabel("Number of Customers")

    plt.ylabel("EMI Scenario")

    plt.tight_layout()

    path = (
        f"{OUTPUT_DIR}/"
        "emi_scenario_distribution.png"
    )

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# CORRELATION HEATMAP
# ============================================================

def plot_correlation_heatmap(df):

    numerical_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    correlation = numerical_df.corr()

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0
    )

    plt.title(
        "Numerical Feature Correlation Heatmap"
    )

    plt.tight_layout()

    path = (
        f"{OUTPUT_DIR}/"
        "correlation_heatmap.png"
    )

    plt.savefig(path)

    plt.close()

    print(f"Saved: {path}")


# ============================================================
# MAIN
# ============================================================

def main():

    create_output_directory()

    df = load_data()

    dataset_summary(df)

    print("\nGenerating EDA visualizations...")

    plot_eligibility_distribution(df)

    plot_credit_score_vs_eligibility(df)

    plot_salary_vs_emi(df)

    plot_existing_emi(df)

    plot_credit_score_distribution(df)

    plot_scenario_distribution(df)

    plot_correlation_heatmap(df)

    print("\nEDA completed successfully!")


if __name__ == "__main__":
    main()