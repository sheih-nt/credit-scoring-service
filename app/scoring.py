import json
from pathlib import Path
import re

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
TARGET = "SeriousDlqin2yrs"


def version_dir(version: str) -> Path:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected a model version such as 1.1.0")
    return ARTIFACTS / version


def predict(model, meta: dict, features: dict) -> dict:
    columns = meta["features"]
    row = pd.DataFrame([features], columns=columns, dtype="float64")
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "probability": probability,
        "class": int(probability >= meta["threshold"]),
        "model_version": meta["model_version"],
    }


def load_release(version: str):
    directory = version_dir(version)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta["model_version"] != version:
        raise ValueError(f"Unexpected model version in {directory}")
    model = joblib.load(directory / "model.joblib")
    if list(model.feature_names_in_) != meta["features"] or list(model.classes_) != [0, 1]:
        raise ValueError(f"Incompatible model in {directory}")
    return model, meta
