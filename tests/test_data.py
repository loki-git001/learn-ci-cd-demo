import numpy as np

from ml_project.data import load_data, split_data


def test_dataset_loading():

    X, y = load_data()

    assert X.shape == (150, 4)
    assert y.shape == (150,)


def test_dataset_contains_no_missing_values():

    X, y = load_data()

    assert not np.isnan(X).any()
    assert not np.isnan(y).any()


def test_train_test_split():

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 120
    assert len(X_test) == 30
