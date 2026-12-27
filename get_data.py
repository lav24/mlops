from pathlib import Path
from sklearn.datasets import load_breast_cancer

df = load_breast_cancer(as_frame=True).frame
df["malignant"] = 1 - df.pop("target")  # 1 = malignant

Path("data").mkdir(exist_ok=True)
df.to_csv("data/tumours.csv", index=False)
print("Saved", len(df), "patients")
