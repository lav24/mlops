import mlflow
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split


def test_model_catches_enough_cancers():
    df = pd.read_csv("data/tumours.csv")
    X = df.drop(columns="malignant")
    y = df["malignant"]
    # same split as train.py, so these patients are new to the model
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = mlflow.sklearn.load_model("model")
    assert recall_score(y_test, model.predict(X_test)) >= 0.90
