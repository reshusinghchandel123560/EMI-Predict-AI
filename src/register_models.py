import os
import pandas as pd
import mlflow
from mlflow import MlflowClient


# ============================================================
# CONFIGURATION
# ============================================================

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"

CLASSIFICATION_EXPERIMENT = "EMIPredict - Classification"
REGRESSION_EXPERIMENT = "EMIPredict - Regression"

CLASSIFICATION_RESULTS = "artifacts/classification_results.csv"
REGRESSION_RESULTS = "artifacts/regression_results.csv"

CLASSIFICATION_MODEL_NAME = "EMIPredict_Classification"
REGRESSION_MODEL_NAME = "EMIPredict_Regression"


# ============================================================
# CONFIGURE MLFLOW
# ============================================================

def configure_mlflow():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    print("\nMLflow tracking URI:")
    print(MLFLOW_TRACKING_URI)


# ============================================================
# GET BEST RUN
# ============================================================

def get_best_run(
    experiment_name,
    results_file,
    metric_column,
    ascending
):

    # --------------------------------------------------------
    # Check results file
    # --------------------------------------------------------

    if not os.path.exists(results_file):

        print(
            f"\nERROR: Results file not found:"
            f"\n{results_file}"
        )

        return None

    # --------------------------------------------------------
    # Read model results
    # --------------------------------------------------------

    results = pd.read_csv(
        results_file
    )

    if results.empty:

        print(
            f"\nERROR: Results file is empty:"
            f"\n{results_file}"
        )

        return None

    # --------------------------------------------------------
    # Sort models
    # --------------------------------------------------------

    results = results.sort_values(
        by=metric_column,
        ascending=ascending
    )

    best_model = results.iloc[0]["model"]

    best_metric = results.iloc[0][
        metric_column
    ]

    print(
        f"\nBest model for "
        f"{experiment_name}:"
    )

    print(
        f"Model : {best_model}"
    )

    print(
        f"{metric_column}: {best_metric}"
    )

    # --------------------------------------------------------
    # Find MLflow experiment
    # --------------------------------------------------------

    experiment = (
        mlflow.get_experiment_by_name(
            experiment_name
        )
    )

    if experiment is None:

        print(
            f"\nERROR: MLflow experiment "
            f"not found:"
        )

        print(
            experiment_name
        )

        print(
            "\nMake sure you have run the "
            "training script first."
        )

        return None

    print(
        f"\nExperiment ID:"
        f" {experiment.experiment_id}"
    )

    # --------------------------------------------------------
    # Get all runs
    # --------------------------------------------------------

    runs = mlflow.search_runs(

        experiment_ids=[
            experiment.experiment_id
        ],

        order_by=[
            "start_time DESC"
        ]
    )

    if runs.empty:

        print(
            "\nERROR: No MLflow runs found."
        )

        return None

    # --------------------------------------------------------
    # Find model run
    # --------------------------------------------------------

    run_name_column = (
        "tags.mlflow.runName"
    )

    if run_name_column not in runs.columns:

        print(
            "\nERROR: MLflow run-name "
            "column was not found."
        )

        return None

    matching_runs = runs[
        runs[run_name_column]
        == best_model
    ]

    if matching_runs.empty:

        print(
            f"\nERROR: Could not find "
            f"MLflow run for:"
        )

        print(
            best_model
        )

        print(
            "\nAvailable MLflow runs:"
        )

        print(
            runs[
                [
                    "run_id",
                    run_name_column
                ]
            ].to_string(
                index=False
            )
        )

        return None

    # --------------------------------------------------------
    # Select latest run
    # --------------------------------------------------------

    matching_runs = (
        matching_runs.sort_values(
            by="start_time",
            ascending=False
        )
    )

    selected_run = (
        matching_runs.iloc[0]
    )

    run_id = selected_run[
        "run_id"
    ]

    print(
        f"\nSelected MLflow Run ID:"
    )

    print(
        run_id
    )

    return run_id


# ============================================================
# REGISTER MODEL
# ============================================================

def register_model(
    run_id,
    model_name
):

    if run_id is None:

        return None

    model_uri = (
        f"runs:/{run_id}/model"
    )

    print(
        f"\nModel URI:"
    )

    print(
        model_uri
    )

    print(
        f"\nRegistering model:"
    )

    print(
        model_name
    )

    try:

        registered_model = (
            mlflow.register_model(

                model_uri=model_uri,

                name=model_name
            )
        )

        print(
            "\nSUCCESS!"
        )

        print(
            "Model registered successfully."
        )

        print(
            f"Model Name:"
            f" {model_name}"
        )

        print(
            f"Model Version:"
            f" {registered_model.version}"
        )

        return registered_model

    except Exception as e:

        print(
            "\nERROR while registering model:"
        )

        print(
            str(e)
        )

        return None


# ============================================================
# REGISTER CLASSIFICATION MODEL
# ============================================================

def register_classification_model():

    print(
        "\n" + "=" * 70
    )

    print(
        "CLASSIFICATION MODEL REGISTRATION"
    )

    print(
        "=" * 70
    )

    run_id = get_best_run(

        experiment_name=
            CLASSIFICATION_EXPERIMENT,

        results_file=
            CLASSIFICATION_RESULTS,

        metric_column=
            "f1_score",

        ascending=
            False
    )

    return register_model(

        run_id,

        CLASSIFICATION_MODEL_NAME
    )


# ============================================================
# REGISTER REGRESSION MODEL
# ============================================================

def register_regression_model():

    print(
        "\n" + "=" * 70
    )

    print(
        "REGRESSION MODEL REGISTRATION"
    )

    print(
        "=" * 70
    )

    run_id = get_best_run(

        experiment_name=
            REGRESSION_EXPERIMENT,

        results_file=
            REGRESSION_RESULTS,

        metric_column=
            "rmse",

        ascending=
            True
    )

    return register_model(

        run_id,

        REGRESSION_MODEL_NAME
    )


# ============================================================
# SHOW REGISTERED MODELS
# ============================================================

def show_registered_models():

    print(
        "\n" + "=" * 70
    )

    print(
        "REGISTERED MODELS"
    )

    print(
        "=" * 70
    )

    client = MlflowClient()

    model_names = [

        CLASSIFICATION_MODEL_NAME,

        REGRESSION_MODEL_NAME

    ]

    for model_name in model_names:

        print(
            f"\nModel: {model_name}"
        )

        try:

            versions = (
                client.search_model_versions(
                    f"name='{model_name}'"
                )
            )

            if not versions:

                print(
                    "No versions found."
                )

                continue

            for version in versions:

                print(
                    f"  Version: "
                    f"{version.version}"
                )

                print(
                    f"  Run ID: "
                    f"{version.run_id}"
                )

                print(
                    f"  Status: "
                    f"{version.status}"
                )

        except Exception as e:

            print(
                f"Could not retrieve "
                f"model information: {e}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\nStarting EMIPredict AI "
        "Model Registry..."
    )

    # --------------------------------------------------------
    # Configure MLflow
    # --------------------------------------------------------

    configure_mlflow()

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    register_classification_model()

    # --------------------------------------------------------
    # Regression
    # --------------------------------------------------------

    register_regression_model()

    # --------------------------------------------------------
    # Display registered models
    # --------------------------------------------------------

    show_registered_models()

    print(
        "\n" + "=" * 70
    )

    print(
        "MODEL REGISTRATION COMPLETED"
    )

    print(
        "=" * 70
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()