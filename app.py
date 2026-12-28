import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException

# load the exported model once, when the server starts
version = int(Path("model/version.txt").read_text())
model = mlflow.sklearn.load_model("model")
columns = list(model.feature_names_in_)

log_file = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
log_file.parent.mkdir(parents=True, exist_ok=True)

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
    result = {
        "diagnosis": "malignant" if chance > 0.5 else "benign",
        "chance_of_cancer": round(chance, 2),
        "model_version": version,
    }

    # remember what we were asked and what we answered
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        **result,
        "measurements": {c: measurements[c] for c in columns},
    }
    with log_file.open("a") as f:
        f.write(json.dumps(record) + "\n")

    return result
