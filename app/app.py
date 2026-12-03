import streamlit as st
import pandas as pd
import numpy as np
import os
import sys



# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


from src.prediction import predict


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EMIPredict AI",
    page_icon="💰",
    layout="wide"
)


DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "cleaned_EMI_dataset.csv"
)

ENGINEERED_DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "engineered_EMI_dataset.csv"
)

CLASSIFICATION_RESULTS = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "classification_results.csv"
)

REGRESSION_RESULTS = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "regression_results.csv"
)



# ============================================================
# HEADER
# ============================================================

st.title("💰 EMIPredict AI")

st.caption(
    "Intelligent Financial Risk Assessment Platform"
)

st.divider()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def load_cleaned_data():

    if not os.path.exists(DATA_PATH):

        return pd.DataFrame()

    return pd.read_csv(
        DATA_PATH
    )


@st.cache_data
def load_engineered_data():

    if not os.path.exists(
        ENGINEERED_DATA_PATH
    ):

        return pd.DataFrame()

    return pd.read_csv(
        ENGINEERED_DATA_PATH
    )


@st.cache_data
def load_classification_results():

    if not os.path.exists(
        CLASSIFICATION_RESULTS
    ):

        return pd.DataFrame()

    return pd.read_csv(
        CLASSIFICATION_RESULTS
    )


@st.cache_data
def load_regression_results():

    if not os.path.exists(
        REGRESSION_RESULTS
    ):

        return pd.DataFrame()

    return pd.read_csv(
        REGRESSION_RESULTS
    )


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("EMIPredict AI")

st.sidebar.write(
    "Navigate through the platform"
)

page = st.sidebar.radio(

    "Select Page",

    [
        "🏠 EMI Prediction",
        "📊 EDA",
        "🤖 Model Performance",
        "🔬 MLflow",
        "🗃️ Data Management"
    ]
)


# ============================================================
# PAGE 1 - EMI PREDICTION
# ============================================================

if page == "🏠 EMI Prediction":

    st.header(
        "EMI Risk Assessment"
    )

    st.write(
        "Enter customer financial information "
        "to predict EMI eligibility and the "
        "maximum recommended monthly EMI."
    )

    # --------------------------------------------------------
    # CUSTOMER INFORMATION
    # --------------------------------------------------------

    st.subheader(
        "Customer Information"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=80,
            value=30
        )

        gender = st.selectbox(
            "Gender",
            [
                "Male",
                "Female"
            ]
        )

        marital_status = st.selectbox(
            "Marital Status",
            [
                "Single",
                "Married"
            ]
        )

        education = st.selectbox(
            "Education",
            [
                "High School",
                "Graduate",
                "Post Graduate",
                "Professional"
            ]
        )

    with col2:

        monthly_salary = st.number_input(
            "Monthly Salary (₹)",
            min_value=0.0,
            value=50000.0
        )

        employment_type = st.selectbox(
            "Employment Type",
            [
                "Private",
                "Government",
                "Self-employed"
            ]
        )

        years_of_employment = st.number_input(
            "Years of Employment",
            min_value=0.0,
            max_value=50.0,
            value=5.0
        )

        company_type = st.selectbox(
            "Company Type",
            [
                "Small",
                "Medium",
                "Large"
            ]
        )

    with col3:

        house_type = st.selectbox(
            "House Type",
            [
                "Rented",
                "Own",
                "Family"
            ]
        )

        monthly_rent = st.number_input(
            "Monthly Rent (₹)",
            min_value=0.0,
            value=10000.0
        )

        family_size = st.number_input(
            "Family Size",
            min_value=1,
            max_value=15,
            value=3
        )

        dependents = st.number_input(
            "Dependents",
            min_value=0,
            max_value=10,
            value=1
        )

    # --------------------------------------------------------
    # EXPENSE INFORMATION
    # --------------------------------------------------------

    st.subheader(
        "Monthly Expenses"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        school_fees = st.number_input(
            "School Fees (₹)",
            min_value=0.0,
            value=0.0
        )

        college_fees = st.number_input(
            "College Fees (₹)",
            min_value=0.0,
            value=0.0
        )

    with col2:

        travel_expenses = st.number_input(
            "Travel Expenses (₹)",
            min_value=0.0,
            value=5000.0
        )

        groceries_utilities = st.number_input(
            "Groceries & Utilities (₹)",
            min_value=0.0,
            value=10000.0
        )

    with col3:

        other_monthly_expenses = st.number_input(
            "Other Monthly Expenses (₹)",
            min_value=0.0,
            value=5000.0
        )

        current_emi_amount = st.number_input(
            "Current EMI Amount (₹)",
            min_value=0.0,
            value=0.0
        )

    # --------------------------------------------------------
    # FINANCIAL INFORMATION
    # --------------------------------------------------------

    st.subheader(
        "Financial & Credit Information"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            min_value=300.0,
            max_value=850.0,
            value=700.0
        )

    with col2:

        bank_balance = st.number_input(
            "Bank Balance (₹)",
            min_value=0.0,
            value=100000.0
        )

    with col3:

        emergency_fund = st.number_input(
            "Emergency Fund (₹)",
            min_value=0.0,
            value=50000.0
        )

    existing_loans = st.selectbox(
        "Existing Loans",
        [
            "Yes",
            "No"
        ]
    )

    # --------------------------------------------------------
    # LOAN INFORMATION
    # --------------------------------------------------------

    st.subheader(
        "Loan Application"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        emi_scenario = st.selectbox(
            "EMI Scenario",
            [
                "E-commerce Shopping EMI",
                "Home Appliances EMI",
                "Vehicle EMI",
                "Personal Loan EMI",
                "Education EMI"
            ]
        )

    with col2:

        requested_amount = st.number_input(
            "Requested Amount (₹)",
            min_value=0.0,
            value=300000.0
        )

    with col3:

        requested_tenure = st.number_input(
            "Requested Tenure (Months)",
            min_value=1,
            max_value=120,
            value=36
        )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    st.divider()

    if st.button(
        "🔍 Assess EMI Risk",
        use_container_width=True
    ):

        customer_data = {

            "age": age,

            "gender": gender,

            "marital_status":
                marital_status,

            "education":
                education,

            "monthly_salary":
                monthly_salary,

            "employment_type":
                employment_type,

            "years_of_employment":
                years_of_employment,

            "company_type":
                company_type,

            "house_type":
                house_type,

            "monthly_rent":
                monthly_rent,

            "family_size":
                family_size,

            "dependents":
                dependents,

            "school_fees":
                school_fees,

            "college_fees":
                college_fees,

            "travel_expenses":
                travel_expenses,

            "groceries_utilities":
                groceries_utilities,

            "other_monthly_expenses":
                other_monthly_expenses,

            "existing_loans":
                existing_loans,

            "current_emi_amount":
                current_emi_amount,

            "credit_score":
                credit_score,

            "bank_balance":
                bank_balance,

            "emergency_fund":
                emergency_fund,

            "emi_scenario":
                emi_scenario,

            "requested_amount":
                requested_amount,

            "requested_tenure":
                requested_tenure
        }

        try:

            with st.spinner(
                "Running ML prediction..."
            ):

                result = predict(
                    customer_data
                )

            st.success(
                "Risk assessment completed!"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "EMI Eligibility",
                    result[
                        "emi_eligibility"
                    ]
                )

            with col2:

                st.metric(
                    "Maximum Monthly EMI",
                    f"₹{result['max_monthly_emi']:,.2f}"
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# ============================================================
# PAGE 2 - EDA
# ============================================================

elif page == "📊 EDA":

    st.header(
        "📊 Exploratory Data Analysis"
    )

    df = load_engineered_data()

    if df.empty:

        st.error(
            "Engineered dataset not found."
        )

    else:

        # ----------------------------------------------------
        # Dataset Overview
        # ----------------------------------------------------

        st.subheader(
            "Dataset Overview"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Records",
            f"{len(df):,}"
        )

        col2.metric(
            "Features",
            len(df.columns)
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        col4.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        # ----------------------------------------------------
        # Target Distribution
        # ----------------------------------------------------

        st.subheader(
            "EMI Eligibility Distribution"
        )

        if "emi_eligibility" in df.columns:

            eligibility_counts = (
                df[
                    "emi_eligibility"
                ]
                .value_counts()
            )

            st.bar_chart(
                eligibility_counts
            )

            st.dataframe(
                eligibility_counts.to_frame(
                    "Count"
                ),
                use_container_width=True
            )

        # ----------------------------------------------------
        # EMI Scenario
        # ----------------------------------------------------

        st.subheader(
            "EMI Scenario Distribution"
        )

        if "emi_scenario" in df.columns:

            scenario_counts = (
                df[
                    "emi_scenario"
                ]
                .value_counts()
            )

            st.bar_chart(
                scenario_counts
            )

        # ----------------------------------------------------
        # Salary vs EMI
        # ----------------------------------------------------

        if (
            "monthly_salary" in df.columns
            and
            "max_monthly_emi" in df.columns
        ):

            st.subheader(
                "Monthly Salary vs Maximum EMI"
            )

            chart_df = df[
                [
                    "monthly_salary",
                    "max_monthly_emi"
                ]
            ].copy()

            chart_df = chart_df.apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            chart_df = chart_df.head(
                5000
            )

            st.scatter_chart(
                chart_df,
                x="monthly_salary",
                y="max_monthly_emi"
            )

        # ----------------------------------------------------
        # Credit Score
        # ----------------------------------------------------

        if "credit_score" in df.columns:

            st.subheader(
                "Credit Score Distribution"
            )

            credit_data = pd.to_numeric(
                df[
                    "credit_score"
                ],
                errors="coerce"
            ).dropna()

            st.line_chart(
                credit_data.value_counts()
                .sort_index()
            )

        # ----------------------------------------------------
        # Numerical Correlations
        # ----------------------------------------------------

        st.subheader(
            "Financial Feature Correlations"
        )

        numerical_df = (
            df.select_dtypes(
                include=[
                    "int64",
                    "float64"
                ]
            )
        )

        if not numerical_df.empty:

            correlation = (
                numerical_df.corr()
            )

            st.dataframe(
                correlation.round(2),
                use_container_width=True
            )


# ============================================================
# PAGE 3 - MODEL PERFORMANCE
# ============================================================

elif page == "🤖 Model Performance":

    st.header(
        "🤖 Model Performance"
    )

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    st.subheader(
        "Classification Models"
    )

    classification_results = (
        load_classification_results()
    )

    if classification_results.empty:

        st.warning(
            "Classification results not found."
        )

    else:

        st.dataframe(
            classification_results,
            use_container_width=True
        )

        # Best classification model

        if "f1_score" in classification_results.columns:

            best_classification = (
                classification_results
                .sort_values(
                    "f1_score",
                    ascending=False
                )
                .iloc[0]
            )

            st.success(
                f"Best Classification Model: "
                f"{best_classification['model']}"
                f" | F1 Score: "
                f"{best_classification['f1_score']:.4f}"
            )

        # Accuracy chart

        if (
            "model" in classification_results.columns
            and
            "accuracy" in classification_results.columns
        ):

            chart_df = (
                classification_results[
                    [
                        "model",
                        "accuracy"
                    ]
                ]
                .set_index("model")
            )

            st.bar_chart(
                chart_df
            )

    # --------------------------------------------------------
    # Regression
    # --------------------------------------------------------

    st.subheader(
        "Regression Models"
    )

    regression_results = (
        load_regression_results()
    )

    if regression_results.empty:

        st.warning(
            "Regression results not found."
        )

    else:

        st.dataframe(
            regression_results,
            use_container_width=True
        )

        if "rmse" in regression_results.columns:

            best_regression = (
                regression_results
                .sort_values(
                    "rmse",
                    ascending=True
                )
                .iloc[0]
            )

            st.success(
                f"Best Regression Model: "
                f"{best_regression['model']}"
                f" | RMSE: "
                f"₹{best_regression['rmse']:,.2f}"
            )

        if (
            "model" in regression_results.columns
            and
            "rmse" in regression_results.columns
        ):

            chart_df = (
                regression_results[
                    [
                        "model",
                        "rmse"
                    ]
                ]
                .set_index("model")
            )

            st.bar_chart(
                chart_df
            )


# ============================================================
# PAGE 4 - MLFLOW / EXPERIMENT TRACKING SUMMARY
# ============================================================

elif page == "🔬 MLflow":

    st.header(
        "🔬 MLflow Experiment Tracking"
    )

    st.write(
        "MLflow experiment results and model registry summary "
        "from the completed training runs."
    )

    st.info(
        "The deployed Streamlit app displays the saved MLflow "
        "experiment results. The local MLflow SQLite database "
        "is not required for cloud deployment."
    )

    # --------------------------------------------------------
    # Classification experiment summary
    # --------------------------------------------------------

    st.subheader(
        "Classification Experiment"
    )

    classification_results = load_classification_results()

    if classification_results.empty:

        st.warning(
            "Classification results not found."
        )

    else:

        st.dataframe(
            classification_results,
            use_container_width=True
        )

        if "f1_score" in classification_results.columns:

            best_classification = (
                classification_results
                .sort_values(
                    "f1_score",
                    ascending=False
                )
                .iloc[0]
            )

            st.success(
                f"Best Classification Model: "
                f"{best_classification['model']} | "
                f"F1 Score: "
                f"{best_classification['f1_score']:.4f}"
            )

    # --------------------------------------------------------
    # Regression experiment summary
    # --------------------------------------------------------

    st.subheader(
        "Regression Experiment"
    )

    regression_results = load_regression_results()

    if regression_results.empty:

        st.warning(
            "Regression results not found."
        )

    else:

        st.dataframe(
            regression_results,
            use_container_width=True
        )

        if "rmse" in regression_results.columns:

            best_regression = (
                regression_results
                .sort_values(
                    "rmse",
                    ascending=True
                )
                .iloc[0]
            )

            st.success(
                f"Best Regression Model: "
                f"{best_regression['model']} | "
                f"RMSE: "
                f"₹{best_regression['rmse']:,.2f}"
            )

    # --------------------------------------------------------
    # Registered model summary
    # --------------------------------------------------------

    st.subheader(
        "Registered Models"
    )

    registered_models = pd.DataFrame({
        "Model Type": [
            "Classification",
            "Regression"
        ],
        "Registered Model": [
            "EMIPredict_Classification",
            "EMIPredict_Regression"
        ]
    })

    st.dataframe(
        registered_models,
        use_container_width=True
    )

    st.caption(
        "Experiment tracking was performed with MLflow during "
        "model development. The cloud application uses the "
        "saved experiment artifacts for display."
    )


# ============================================================
# PAGE 5 - DATA MANAGEMENT / CRUD
# ============================================================

elif page == "🗃️ Data Management":

    st.header(
        "🗃️ Financial Data Management"
    )

    st.write(
        "Create, read, update and delete "
        "financial records."
    )

    df = load_cleaned_data()

    if df.empty:

        st.error(
            "Cleaned dataset not found."
        )

    else:

        # ----------------------------------------------------
        # READ
        # ----------------------------------------------------

        st.subheader(
            "Read - View Records"
        )

        search_term = st.text_input(
            "Search records"
        )

        display_df = df

        if search_term:

            mask = (
                df.astype(str)
                .apply(
                    lambda row:
                    row.str.contains(
                        search_term,
                        case=False,
                        na=False
                    ).any(),
                    axis=1
                )
            )

            display_df = df[
                mask
            ]

        st.write(
            f"Showing "
            f"{len(display_df):,} records"
        )

        st.dataframe(
            display_df.head(500),
            use_container_width=True
        )

        # ----------------------------------------------------
        # CREATE
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "Create - Add Record"
        )

        with st.form(
            "create_record_form"
        ):

            col1, col2, col3 = st.columns(3)

            with col1:

                new_age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=80,
                    value=30
                )

                new_gender = st.selectbox(
                    "Gender",
                    [
                        "Male",
                        "Female"
                    ],
                    key="create_gender"
                )

                new_marital_status = st.selectbox(
                    "Marital Status",
                    [
                        "Single",
                        "Married"
                    ],
                    key="create_marital"
                )

                new_education = st.selectbox(
                    "Education",
                    [
                        "High School",
                        "Graduate",
                        "Post Graduate",
                        "Professional"
                    ],
                    key="create_education"
                )

                new_monthly_salary = st.number_input(
                    "Monthly Salary",
                    min_value=0.0,
                    value=50000.0
                )

            with col2:

                new_employment_type = st.selectbox(
                    "Employment Type",
                    [
                        "Private",
                        "Government",
                        "Self-employed"
                    ],
                    key="create_employment"
                )

                new_years = st.number_input(
                    "Years of Employment",
                    min_value=0.0,
                    value=5.0
                )

                new_company_type = st.selectbox(
                    "Company Type",
                    [
                        "Small",
                        "Medium",
                        "Large"
                    ],
                    key="create_company"
                )

                new_house_type = st.selectbox(
                    "House Type",
                    [
                        "Rented",
                        "Own",
                        "Family"
                    ],
                    key="create_house"
                )

                new_rent = st.number_input(
                    "Monthly Rent",
                    min_value=0.0,
                    value=10000.0
                )

            with col3:

                new_family_size = st.number_input(
                    "Family Size",
                    min_value=1,
                    value=3
                )

                new_dependents = st.number_input(
                    "Dependents",
                    min_value=0,
                    value=1
                )

                new_credit_score = st.number_input(
                    "Credit Score",
                    min_value=300.0,
                    max_value=850.0,
                    value=700.0
                )

                new_bank_balance = st.number_input(
                    "Bank Balance",
                    min_value=0.0,
                    value=100000.0
                )

                new_emergency_fund = st.number_input(
                    "Emergency Fund",
                    min_value=0.0,
                    value=50000.0
                )

            new_school = st.number_input(
                "School Fees",
                min_value=0.0,
                value=0.0
            )

            new_college = st.number_input(
                "College Fees",
                min_value=0.0,
                value=0.0
            )

            new_travel = st.number_input(
                "Travel Expenses",
                min_value=0.0,
                value=5000.0
            )

            new_groceries = st.number_input(
                "Groceries & Utilities",
                min_value=0.0,
                value=10000.0
            )

            new_other = st.number_input(
                "Other Monthly Expenses",
                min_value=0.0,
                value=5000.0
            )

            new_existing_loans = st.selectbox(
                "Existing Loans",
                [
                    "Yes",
                    "No"
                ],
                key="create_loans"
            )

            new_current_emi = st.number_input(
                "Current EMI Amount",
                min_value=0.0,
                value=0.0
            )

            new_scenario = st.selectbox(
                "EMI Scenario",
                [
                    "E-commerce Shopping EMI",
                    "Home Appliances EMI",
                    "Vehicle EMI",
                    "Personal Loan EMI",
                    "Education EMI"
                ],
                key="create_scenario"
            )

            new_requested_amount = st.number_input(
                "Requested Amount",
                min_value=0.0,
                value=300000.0
            )

            new_tenure = st.number_input(
                "Requested Tenure",
                min_value=1,
                max_value=120,
                value=36
            )

            new_eligibility = st.selectbox(
                "EMI Eligibility",
                [
                    "Eligible",
                    "Not_Eligible",
                    "High_Risk"
                ],
                key="create_eligibility"
            )

            new_max_emi = st.number_input(
                "Maximum Monthly EMI",
                min_value=0.0,
                value=10000.0
            )

            create_button = st.form_submit_button(
                "➕ Add Record"
            )

            if create_button:

                new_record = {

                    "age":
                        new_age,

                    "gender":
                        new_gender,

                    "marital_status":
                        new_marital_status,

                    "education":
                        new_education,

                    "monthly_salary":
                        new_monthly_salary,

                    "employment_type":
                        new_employment_type,

                    "years_of_employment":
                        new_years,

                    "company_type":
                        new_company_type,

                    "house_type":
                        new_house_type,

                    "monthly_rent":
                        new_rent,

                    "family_size":
                        new_family_size,

                    "dependents":
                        new_dependents,

                    "school_fees":
                        new_school,

                    "college_fees":
                        new_college,

                    "travel_expenses":
                        new_travel,

                    "groceries_utilities":
                        new_groceries,

                    "other_monthly_expenses":
                        new_other,

                    "existing_loans":
                        new_existing_loans,

                    "current_emi_amount":
                        new_current_emi,

                    "credit_score":
                        new_credit_score,

                    "bank_balance":
                        new_bank_balance,

                    "emergency_fund":
                        new_emergency_fund,

                    "emi_scenario":
                        new_scenario,

                    "requested_amount":
                        new_requested_amount,

                    "requested_tenure":
                        new_tenure,

                    "emi_eligibility":
                        new_eligibility,

                    "max_monthly_emi":
                        new_max_emi
                }

                new_row = pd.DataFrame(
                    [new_record]
                )

                updated_df = pd.concat(
                    [
                        df,
                        new_row
                    ],
                    ignore_index=True
                )

                updated_df.to_csv(
                    DATA_PATH,
                    index=False
                )

                st.cache_data.clear()

                st.success(
                    "Record added successfully."
                )

                st.rerun()

        # ----------------------------------------------------
        # UPDATE
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "Update - Edit Record"
        )

        row_number = st.number_input(
            "Record number to update",
            min_value=0,
            max_value=max(
                0,
                len(df) - 1
            ),
            value=0
        )

        if len(df) > 0:

            selected_record = df.iloc[
                int(row_number)
            ]

            st.write(
                "Current record:"
            )

            st.dataframe(
                selected_record.to_frame().T,
                use_container_width=True
            )

            edited_record = st.data_editor(
                selected_record.to_frame().T,
                use_container_width=True,
                num_rows="fixed"
            )

            if st.button(
                "💾 Update Record"
            ):

                for column in df.columns:

                    df.loc[
                        int(row_number),
                        column
                    ] = edited_record.iloc[
                        0
                    ][column]

                df.to_csv(
                    DATA_PATH,
                    index=False
                )

                st.cache_data.clear()

                st.success(
                    "Record updated successfully."
                )

                st.rerun()

        # ----------------------------------------------------
        # DELETE
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "Delete - Remove Record"
        )

        delete_row = st.number_input(
            "Record number to delete",
            min_value=0,
            max_value=max(
                0,
                len(df) - 1
            ),
            value=0,
            key="delete_row"
        )

        if st.button(
            "🗑️ Delete Record"
        ):

            updated_df = df.drop(
                index=int(delete_row)
            )

            updated_df.to_csv(
                DATA_PATH,
                index=False
            )

            st.cache_data.clear()

            st.success(
                "Record deleted successfully."
            )

            st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "EMIPredict AI"
)

st.sidebar.caption(
    "Machine Learning • MLflow • Streamlit"
)