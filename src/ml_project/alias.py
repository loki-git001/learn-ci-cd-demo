import mlflow
from mlflow import MlflowClient

import numpy as np

from sklearn.datasets import load_iris

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

client.set_registered_model_alias(
    name="iris-classifier",
    alias="champion",
    version=1
)


iris = load_iris()
X, y = iris.data, iris.target
indices = np.random.choice(len(X), size=5, replace=False)
sample_X = X[indices]
sample_y = y[indices]

model_uri = "models:/iris-classifier@champion"
model = mlflow.sklearn.load_model(model_uri)

preds = model.predict(sample_X)

print("="*30)
print("Champion Model predictions")
print("="*30)

print("Actual classes:   ", iris.target_names[sample_y].tolist())
print("Predicted classes:", iris.target_names[preds].tolist())