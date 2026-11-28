import pytest
# TODO: add necessary import
import numpy as np
import pandas as pd
from ml.model import train_model, inference, compute_model_metrics
from sklearn.ensemble import RandomForestClassifier
from ml.data import process_data

@pytest.fixture
def sample_data():
    data = pd.DataFrame({
        "age":  [25, 35, 45, 55],
        "workclass": ["Private", "Private", "Self-emp-not-inc", "State-gov"],
        "education": ["Bachelors", "HS-grad", "Masters", "Doctorate"],
        "marital-status": ["Never-married", "Married-civ-spouse", "Married-civ-spouse", "Divorced"],
        "occupation": ["Tech-support", "Craft-repair", "Exec-managerial", "Prof-specialty"],
        "relationship": ["Not-in-family", "Husband", "Husband", "Unmarried"],
        "race": ["White", "White", "Black", "Asian-Pac-Islander"],
        "sex": ["Male", "Male", "Female", "Female"],
        "hours-per-week": [40, 35, 50, 45],
        "native-country": ["United-States", "United-States", "United-States", "Canada"],
        "salary": ["<=50K", "<=50K", ">50K", ">50K"]
    })
    return data

def test_inference(sample_data):
    """
    Test that inference returns a NumPy array.
    """
    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country"
    ]
    X, y, encoder, lb = process_data(
        sample_data,
        categorical_features=cat_features,
        label="salary",
        training=True
    )

    model = train_model(X, y)
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)


# TODO: implement the second test. Change the function name and input as needed
def test_train_model(sample_data):
    """
    Test that train_model returns a RandomForestClassifier.
    """
    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country"
    ]
    X, y, encoder, lb = process_data(
        sample_data,
        categorical_features=cat_features,
        label="salary",
        training=True
    )

    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)


# TODO: implement the third test. Change the function name and input as needed
def test_compute_model_metrics():
    """
    Test that the model metrics return expected values.
    """
    y = np.array([0, 0, 1, 1])
    preds = np.array([0, 0, 1, 1])

    precision, recall, fbeta = compute_model_metrics(y, preds)

    assert precision == 1.0
    assert recall == 1.0
    assert fbeta == 1.0