import mlflow
import mlflow.sklearn

from ml_project.data import load_data, split_data
from ml_project.model import train_model, evaluate_model

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris_classification")

X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)
model = train_model(X_train, y_train)
accuracy = evaluate_model(model, X_test, y_test)
params = model.get_params()

with mlflow.start_run():
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name="iris-classifier"
    )
