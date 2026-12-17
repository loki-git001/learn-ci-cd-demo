from ml_project.data import load_data, split_data
from ml_project.model import evaluate_model

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import mlflow
from mlflow import MlflowClient

X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)

model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=0.5, max_iter=200))
    ])
model.fit(X_train, y_train)

accuracy = evaluate_model(model, X_test, y_test)
params = model.get_params()

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("iris_classification")

with mlflow.start_run():
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", accuracy)
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name="iris-classifier"
    )

client = MlflowClient()

current_champion = client.get_model_version_by_alias(name="iris-classifier", alias="champion")
run = client.get_run(current_champion.run_id)
current_champion_accuracy = run.data.metrics.get("accuracy")

print(f"Model accuracy: {accuracy}")
print(f"Current champion accuracy: {current_champion_accuracy}")

if accuracy >= current_champion_accuracy:
    client.set_registered_model_alias(
        name="iris-classifier", 
        alias="champion", 
        version=model_info.registered_model_version
    )
    print(f"{model_info.name} v{model_info.registered_model_version} model promoted as champion")
else:
    print("Not promoted to champion - Model accuracy less than current champion")