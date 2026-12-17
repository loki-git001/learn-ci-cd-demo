import mlflow
import mlflow.sklearn

import numpy as np

from sklearn.datasets import load_iris

mlflow.set_tracking_uri("http://127.0.0.1:5000")

np.random.seed(42)

iris = load_iris()
X, y = iris.data, iris.target
indices = np.random.choice(len(X), size=5, replace=False)
sample_X = X[indices]
sample_y = y[indices]

model_uri = "models:/iris-classifier/1"
model = mlflow.sklearn.load_model(model_uri)

preds = model.predict(sample_X)

print("Actual classes:   ", iris.target_names[sample_y].tolist())
print("Predicted classes:", iris.target_names[preds].tolist())