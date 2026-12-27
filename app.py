import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# load the champion once, when the server starts
version = mlflow.MlflowClient().get_model_version_by_alias("breast-cancer", "champion").version
model = mlflow.sklearn.load_model(f"models:/breast-cancer/{version}")
columns = list(model.feature_names_in_)

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "model_version": version}


@app.post("/predict")
def predict(measurements: dict[str, float]):
    missing = [c for c in columns if c not in measurements]
    if missing:
        raise HTTPException(422, f"Missing measurements: {missing}")

    patient = pd.DataFrame([measurements])[columns]
    chance = float(model.predict_proba(patient)[0, 1])
    return {
        "diagnosis": "malignant" if chance > 0.5 else "benign",
        "chance_of_cancer": round(chance, 2),
        "model_version": version,
    }
