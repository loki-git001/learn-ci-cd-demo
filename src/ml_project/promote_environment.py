import mlflow
from mlflow import MlflowClient

from sklearn.datasets import load_iris

import numpy as np

np.random.seed(42)
mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

champion = client.get_model_version_by_alias(name="iris-classifier", alias="champion")
print(f"Champion version: {champion.version} | Run ID: {champion.run_id}")

model_uri = champion.source
prod_model_info = mlflow.register_model(model_uri=model_uri, name="iris-classifier-prod")

client.set_registered_model_alias(
    name=prod_model_info.name, 
    alias="champion", 
    version=prod_model_info.version
)

print(f"Assigned @champion to {prod_model_info.name} v{prod_model_info.version}")


iris = load_iris()
X, y = iris.data, iris.target
indices = np.random.choice(len(X), size=5, replace=False)
sample_X = X[indices]
sample_y = y[indices]

prod_model = mlflow.sklearn.load_model("models:/iris-classifier-prod@champion")

preds = prod_model.predict(sample_X)

print("="*30)
print("Production Champion Model predictions")
print("="*30)

print("Actual classes:   ", iris.target_names[sample_y].tolist())
print("Predicted classes:", iris.target_names[preds].tolist())
