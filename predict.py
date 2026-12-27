import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/breast-cancer@champion")

patient = pd.read_csv("data/tumours.csv").drop(columns="malignant").iloc[[99]]
chance = model.predict_proba(patient)[0, 1]
print("malignant" if model.predict(patient)[0] == 1 else "benign", f"({chance:.0%} chance of cancer)")
