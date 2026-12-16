from ml_project.data import load_data, split_data
from ml_project.model import train_model, evaluate_model


def test_model_training():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    assert model is not None


def test_model_predictions():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    predictions = model.predict(X_test)
    assert len(predictions) == len(y_test)


def test_model_accuracy():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    accuracy = evaluate_model(model, X_test, y_test)
    assert accuracy >= 0.90
