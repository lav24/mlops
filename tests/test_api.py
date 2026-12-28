import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)
patient = json.loads(Path("patient.json").read_text())


def test_health():
    assert client.get("/health").status_code == 200


def test_valid_patient_gets_a_prediction():
    response = client.post("/predict", json=patient)
    assert response.status_code == 200
    assert response.json()["diagnosis"] in ["benign", "malignant"]


def test_missing_measurements_are_rejected():
    response = client.post("/predict", json={"mean radius": 12})
    assert response.status_code == 422
