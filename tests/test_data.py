import pandas as pd

df = pd.read_csv("data/tumours.csv")


def test_enough_patients():
    assert len(df) >= 500


def test_no_missing_values():
    assert df.isna().sum().sum() == 0


def test_realistic_share_of_cancers():
    assert 0.30 <= df["malignant"].mean() <= 0.45
