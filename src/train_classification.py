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

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/engineered_EMI_dataset.csv"

MODEL_DIR = "models/classification"

ARTIFACT_DIR = "artifacts/classification"

TARGET = "emi_eligibility"

EXPERIMENT_NAME = "EMIPredict - Classification"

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

    # Remove both target variables from X
    X = df.drop(
        columns=[
            "emi_eligibility",
            "max_monthly_emi"
        ]
    )

    # Classification target
    y = df[
        "emi_eligibility"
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
    # Combine preprocessing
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
    # Create complete ML pipeline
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
        # Calculate metrics
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        # ----------------------------------------------------
        # Display metrics
        # ----------------------------------------------------

        print(
            f"\n{model_name} Results"
        )

        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"F1 Score : {f1:.4f}"
        )

        # ----------------------------------------------------
        # Classification report
        # ----------------------------------------------------

        report = classification_report(

            y_test,

            predictions,

            zero_division=0
        )

        print(
            "\nClassification Report:"
        )

        print(
            report
        )

        # ----------------------------------------------------
        # MLflow parameters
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

                # Some parameter values may not be
                # directly supported by MLflow.
                pass

        # ----------------------------------------------------
        # MLflow metrics
        # ----------------------------------------------------

        mlflow.log_metric(
            "accuracy",
            float(accuracy)
        )

        mlflow.log_metric(
            "precision",
            float(precision)
        )

        mlflow.log_metric(
            "recall",
            float(recall)
        )

        mlflow.log_metric(
            "f1_score",
            float(f1)
        )

        # ----------------------------------------------------
        # Save classification report
        # ----------------------------------------------------

        report_path = (

            f"{ARTIFACT_DIR}/"

            f"{model_name}_classification_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                report
            )

        mlflow.log_artifact(
            report_path
        )

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        cm = confusion_matrix(

            y_test,

            predictions,

            labels=[
                0,
                1,
                2
            ]
        )

        cm_df = pd.DataFrame(

            cm,

            index=[
                "Not_Eligible",
                "High_Risk",
                "Eligible"
            ],

            columns=[
                "Not_Eligible",
                "High_Risk",
                "Eligible"
            ]
        )

        cm_path = (

            f"{ARTIFACT_DIR}/"

            f"{model_name}_confusion_matrix.csv"
        )

        cm_df.to_csv(
            cm_path
        )

        mlflow.log_artifact(
            cm_path
        )

        # ----------------------------------------------------
        # SAVE MODEL TO MLFLOW
        # ----------------------------------------------------
        #
        # IMPORTANT:
        #
        # Newer MLflow versions use skops for sklearn
        # model serialization.
        #
        # numpy.dtype must be explicitly trusted.
        #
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
                "\nWARNING: MLflow model logging "
                "failed:"
            )

            print(
                str(e)
            )

            print(
                "\nThe trained model will still "
                "be saved locally."
            )

        # ----------------------------------------------------
        # Save local model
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
            f"\nLocal model saved:"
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
            f"\nMLflow Run ID:"
        )

        print(
            run_id
        )

    return {

        "model":
            model_name,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1_score":
            f1
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n" + "=" * 70
    )

    print(
        "EMIPredict AI - CLASSIFICATION"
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
        f"\nMLflow experiment:"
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
    # Display target distribution
    # --------------------------------------------------------

    print(
        "\nOriginal target distribution:"
    )

    print(
        y.value_counts()
    )

    # --------------------------------------------------------
    # Encode target
    # --------------------------------------------------------

    label_mapping = {

        "Not_Eligible": 0,

        "High_Risk": 1,

        "Eligible": 2
    }

    y = y.map(
        label_mapping
    )

    # Check for unexpected target values
    if y.isnull().sum() > 0:

        raise ValueError(
            "\nUnexpected values found in "
            "emi_eligibility."
        )

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (

        train_test_split(

            X,

            y,

            test_size=0.20,

            random_state=42,

            stratify=y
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
    # Define models
    # --------------------------------------------------------

    models = {

        "logistic_regression":

            LogisticRegression(

                max_iter=1000
            ),

        "random_forest":

            RandomForestClassifier(

                n_estimators=100,

                random_state=42,

                n_jobs=-1
            ),

        "xgboost":

            XGBClassifier(

                n_estimators=100,

                max_depth=6,

                learning_rate=0.1,

                random_state=42,

                eval_metric="mlogloss"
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

    # Best model = highest F1 score
    results_df = results_df.sort_values(

        by="f1_score",

        ascending=False
    )

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    results_path = (
        "artifacts/"
        "classification_results.csv"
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
        "CLASSIFICATION MODEL COMPARISON"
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

    best_f1 = (
        results_df.iloc[0]["f1_score"]
    )

    print(
        "\nBest classification model:"
    )

    print(
        best_model
    )

    print(
        f"Best F1 Score: "
        f"{best_f1:.4f}"
    )

    print(
        "\nClassification training "
        "completed successfully!"
    )


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()