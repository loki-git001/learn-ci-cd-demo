import os
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv

from mlflow import MlflowClient

from ml_project.data import load_data, split_data
from ml_project.model import train_model, evaluate_model


load_dotenv()

# Configuration
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "iris_classification"
MODEL_NAME = "iris-classifier"
ACCURACY_THRESHOLD = float(
    os.getenv("ACCURACY_THRESHOLD", "0.90")
)


# Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


# Load and split dataset
X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)

model = train_model(X_train, y_train)
accuracy = evaluate_model(model, X_test, y_test)
params = model.get_params()


with mlflow.start_run() as run:
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", accuracy)

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model"
    )

    print(f"Run ID: {run.info.run_id}")
    print(f"Model accuracy: {accuracy:.4f}")
    print(f"Required accuracy: {ACCURACY_THRESHOLD:.4f}")

    # Evaluation gate
    if accuracy >= ACCURACY_THRESHOLD:
        print("Evaluation PASSED.")
        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME
        )

        print(
            f"Model registered successfully: "
            f"{MODEL_NAME}, version {registered_model.version}"
        )
    else:
        print("Evaluation FAILED.")
        print("Model was logged to MLflow but NOT registered.")

        raise RuntimeError(
            f"Model accuracy {accuracy:.4f} "
            f"is below the required threshold "
            f"of {ACCURACY_THRESHOLD:.4f}"
        )