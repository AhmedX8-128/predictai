from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"


def load_data():
    return pd.read_csv(DATA_PATH)


def split_data(df):
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=15, stratify=df[TARGET]
    )
