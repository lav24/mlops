import sys
import mlflow
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

max_depth = int(sys.argv[1]) if len(sys.argv) > 1 else 3

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
y = 1 - y  # make 1 = malignant, the class we care about catching
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("breast-cancer")

with mlflow.start_run():
    model = RandomForestClassifier(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "recall": recall_score(y_test, preds),
    }
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(
        model,
        name="model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )
    print(max_depth, metrics)
