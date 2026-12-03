import pandas as pd
import numpy as np
import os
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/engineered_EMI_dataset.csv"

MODEL_DIR = "models/regression"

ARTIFACT_DIR = "artifacts/regression"

TARGET = "max_monthly_emi"

EXPERIMENT_NAME = "EMIPredict - Regression"

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("Loading engineered dataset...")

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}\n\n"
            "Please run:\n"
            "python src/feature_engineering.py"
        )

    df = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Dataset loaded: {df.shape}"
    )

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    print(
        "\nPreparing features..."
    )

    X = df.drop(
        columns=[
            "emi_eligibility",
            "max_monthly_emi"
        ]
    )

    y = df[
        "max_monthly_emi"
    ]

    return X, y


# ============================================================
# CREATE PREPROCESSOR
# ============================================================

def create_preprocessor(X):

    numerical_features = X.select_dtypes(
        include=[
            "int64",
            "float64"
        ]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=[
            "object",
            "category"
        ]
    ).columns.tolist()

    print(
        f"\nNumerical features: "
        f"{len(numerical_features)}"
    )

    print(
        f"Categorical features: "
        f"{len(categorical_features)}"
    )

    # --------------------------------------------------------
    # Numerical preprocessing
    # --------------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "scaler",

                StandardScaler()
            )
        ]
    )

    # --------------------------------------------------------
    # Categorical preprocessing
    # --------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[

            (
                "imputer",

                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "encoder",

                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # --------------------------------------------------------
    # Combine pipelines
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numerical",

                numerical_pipeline,

                numerical_features
            ),

            (
                "categorical",

                categorical_pipeline,

                categorical_features
            )
        ]
    )

    return preprocessor


# ============================================================
# CALCULATE MAPE
# ============================================================

def calculate_mape(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true
    )

    y_pred = np.asarray(
        y_pred
    )

    # Avoid division by zero
    non_zero = y_true != 0

    if not np.any(non_zero):

        return 0.0

    mape = np.mean(

        np.abs(

            (
                y_true[non_zero]
                -
                y_pred[non_zero]
            )
            /
            y_true[non_zero]

        )

    ) * 100

    return float(mape)


# ============================================================
# TRAIN MODEL + MLFLOW
# ============================================================

def train_model(

    model_name,

    model,

    preprocessor,

    X_train,

    X_test,

    y_train,

    y_test

):

    print(
        "\n" + "=" * 70
    )

    print(
        f"Training {model_name}..."
    )

    # --------------------------------------------------------
    # Complete ML pipeline
    # --------------------------------------------------------

    pipeline = Pipeline(

        steps=[

            (
                "preprocessor",

                preprocessor
            ),

            (
                "model",

                model
            )
        ]
    )

    # --------------------------------------------------------
    # Start MLflow run
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=model_name
    ):

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        pipeline.fit(
            X_train,
            y_train
        )

        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        predictions = pipeline.predict(
            X_test
        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        mape = calculate_mape(
            y_test,
            predictions
        )

        # ----------------------------------------------------
        # Print metrics
        # ----------------------------------------------------

        print(
            f"\n{model_name} Results"
        )

        print(
            f"MAE : ₹{mae:,.2f}"
        )

        print(
            f"RMSE: ₹{rmse:,.2f}"
        )

        print(
            f"R²  : {r2:.4f}"
        )

        print(
            f"MAPE: {mape:.2f}%"
        )

        # ----------------------------------------------------
        # Log parameters
        # ----------------------------------------------------

        mlflow.log_param(
            "model_name",
            model_name
        )

        mlflow.log_param(
            "test_size",
            0.20
        )

        mlflow.log_param(
            "random_state",
            42
        )

        mlflow.log_param(
            "training_rows",
            len(X_train)
        )

        mlflow.log_param(
            "testing_rows",
            len(X_test)
        )

        # ----------------------------------------------------
        # Log model hyperparameters
        # ----------------------------------------------------

        model_params = model.get_params()

        for parameter, value in model_params.items():

            try:

                mlflow.log_param(
                    parameter,
                    value
                )

            except Exception:

                pass

        # ----------------------------------------------------
        # Log regression metrics
        # ----------------------------------------------------

        mlflow.log_metric(
            "mae",
            float(mae)
        )

        mlflow.log_metric(
            "rmse",
            float(rmse)
        )

        mlflow.log_metric(
            "r2",
            float(r2)
        )

        mlflow.log_metric(
            "mape",
            float(mape)
        )

        # ----------------------------------------------------
        # Save prediction comparison
        # ----------------------------------------------------

        comparison_df = pd.DataFrame({

            "actual": y_test.values,

            "predicted": predictions

        })

        comparison_path = (

            f"{ARTIFACT_DIR}/"

            f"{model_name}_predictions.csv"
        )

        comparison_df.head(
            1000
        ).to_csv(

            comparison_path,

            index=False
        )

        mlflow.log_artifact(
            comparison_path
        )

        # ----------------------------------------------------
        # Save metrics summary
        # ----------------------------------------------------

        metrics_path = (

            f"{ARTIFACT_DIR}/"

            f"{model_name}_metrics.txt"
        )

        with open(
            metrics_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                f"Model: {model_name}\n"
            )

            file.write(
                f"MAE: {mae:.4f}\n"
            )

            file.write(
                f"RMSE: {rmse:.4f}\n"
            )

            file.write(
                f"R2: {r2:.4f}\n"
            )

            file.write(
                f"MAPE: {mape:.4f}%\n"
            )

        mlflow.log_artifact(
            metrics_path
        )

        # ----------------------------------------------------
        # Log model to MLflow
        #
        # New MLflow/skops versions require trusted types.
        # ----------------------------------------------------

        try:

            mlflow.sklearn.log_model(

                sk_model=pipeline,

                name="model",

                skops_trusted_types=[
                    "numpy.dtype"
                ]
            )

            print(
                "\nModel successfully logged "
                "to MLflow."
            )

        except Exception as e:

            print(
                "\nWARNING: MLflow model logging failed:"
            )

            print(
                str(e)
            )

            print(
                "\nThe trained model will still "
                "be saved locally."
            )

        # ----------------------------------------------------
        # Save local .joblib model
        # ----------------------------------------------------

        model_path = (

            f"{MODEL_DIR}/"

            f"{model_name}.joblib"
        )

        joblib.dump(

            pipeline,

            model_path
        )

        print(
            "\nLocal model saved:"
        )

        print(
            model_path
        )

        # ----------------------------------------------------
        # MLflow Run ID
        # ----------------------------------------------------

        run_id = (
            mlflow.active_run()
            .info.run_id
        )

        print(
            "\nMLflow Run ID:"
        )

        print(
            run_id
        )

    return {

        "model":
            model_name,

        "mae":
            mae,

        "rmse":
            rmse,

        "r2":
            r2,

        "mape":
            mape
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n" + "=" * 70
    )

    print(
        "EMIPredict AI - REGRESSION"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    os.makedirs(
        ARTIFACT_DIR,
        exist_ok=True
    )

    os.makedirs(
        "artifacts",
        exist_ok=True
    )

    # --------------------------------------------------------
    # Configure MLflow
    # --------------------------------------------------------

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    print(
        "\nMLflow tracking URI:"
    )

    print(
        MLFLOW_TRACKING_URI
    )

    # --------------------------------------------------------
    # Set experiment
    # --------------------------------------------------------

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print(
        "\nMLflow experiment:"
    )

    print(
        EXPERIMENT_NAME
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

    X, y = prepare_features(
        df
    )

    # --------------------------------------------------------
    # Check target
    # --------------------------------------------------------

    if y.isnull().sum() > 0:

        print(
            "\nWARNING:"
        )

        print(
            f"Found {y.isnull().sum()} "
            "missing target values."
        )

        valid_rows = y.notna()

        X = X.loc[
            valid_rows
        ]

        y = y.loc[
            valid_rows
        ]

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (

        train_test_split(

            X,

            y,

            test_size=0.20,

            random_state=42
        )
    )

    print(
        f"\nTraining records:"
        f" {len(X_train):,}"
    )

    print(
        f"Testing records:"
        f" {len(X_test):,}"
    )

    # --------------------------------------------------------
    # Create preprocessor
    # --------------------------------------------------------

    preprocessor = create_preprocessor(
        X
    )

    # --------------------------------------------------------
    # Define regression models
    # --------------------------------------------------------

    models = {

        "linear_regression":

            LinearRegression(),

        "random_forest":

            RandomForestRegressor(

                n_estimators=100,

                random_state=42,

                n_jobs=-1
            ),

        "xgboost":

            XGBRegressor(

                n_estimators=100,

                max_depth=6,

                learning_rate=0.1,

                random_state=42,

                n_jobs=-1,

                objective="reg:squarederror"
            )
    }

    # --------------------------------------------------------
    # Train all models
    # --------------------------------------------------------

    results = []

    for model_name, model in models.items():

        result = train_model(

            model_name,

            model,

            preprocessor,

            X_train,

            X_test,

            y_train,

            y_test
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # Create comparison dataframe
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # Best model = lowest RMSE
    # --------------------------------------------------------

    results_df = results_df.sort_values(

        by="rmse",

        ascending=True
    )

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    results_path = (
        "artifacts/"
        "regression_results.csv"
    )

    results_df.to_csv(

        results_path,

        index=False
    )

    # --------------------------------------------------------
    # Display comparison
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "REGRESSION MODEL COMPARISON"
    )

    print(
        "=" * 70
    )

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    best_model = (
        results_df.iloc[0]["model"]
    )

    best_rmse = (
        results_df.iloc[0]["rmse"]
    )

    print(
        "\nBest regression model:"
    )

    print(
        best_model
    )

    print(
        f"Best RMSE: "
        f"₹{best_rmse:,.2f}"
    )

    print(
        "\nRegression training "
        "completed successfully!"
    )


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()