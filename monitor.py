import json
import sys
from pathlib import Path

import pandas as pd

training = pd.read_csv("data/tumours.csv").drop(columns="malignant")

lines = Path("logs/predictions.jsonl").read_text().splitlines()[-100:]
records = [json.loads(line) for line in lines]
recent = pd.DataFrame([r["measurements"] for r in records])
flagged = sum(r["diagnosis"] == "malignant" for r in records) / len(records)

# how far has each average moved, compared with its normal spread?
shift = (recent.mean() - training.mean()).abs() / training.std()
drifted = shift[shift > 0.5].sort_values(ascending=False)

print(f"Last {len(records)} predictions: {flagged:.0%} malignant")
if drifted.empty:
    print("OK: patients look like the training data")
else:
    print(f"DRIFT in {len(drifted)} of {len(shift)} measurements:")
    print(drifted.round(2).to_string())
    sys.exit(1)
