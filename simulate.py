import sys

import httpx2
import pandas as pd

new_scanner = "new-scanner" in sys.argv

patients = pd.read_csv("data/tumours.csv").sample(100, random_state=1)
truth = patients.pop("malignant")

if new_scanner:  # this scanner reads every size 20% too big
    sizes = [c for c in patients if "radius" in c or "perimeter" in c or "area" in c]
    patients[sizes] = patients[sizes] * 1.2

false_alarms = missed = 0
with httpx2.Client(base_url="http://localhost:8000") as api:
    for (_, patient), has_cancer in zip(patients.iterrows(), truth):
        response = api.post("/predict", json=patient.to_dict())
        response.raise_for_status()
        flagged = response.json()["diagnosis"] == "malignant"
        false_alarms += flagged and not has_cancer
        missed += has_cancer and not flagged

print(f"Sent 100 patients: {false_alarms} false alarms, {missed} missed cancers")
