import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.schema import CreditFeatures, FEATURES
from app.scoring import ROOT, TARGET, predict, version_dir

RELEASES = {"1.0.0": 0.50, "1.1.0": 0.60}
SEED = 42

# Fictional profiles cover missing values, delinquency and the threshold change.
PROFILES = [
    [0.10, 54, 0, 0.25, 6500, 8, 0, 1, 0, 1],
    [1.10, 26, 2, 0.70, 2300, 5, 2, 0, 1, 0],
    [0.35, 63, 0, 0.40, None, 6, 0, 1, 0, None],
    [0.80, 49, 1, 0.45, 3900, 8, 0, 1, 0, 2],
    [0.95, 44, 3, 0.50, 4200, 9, 1, 1, 2, 3],
]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(data_path: Path, versions: list[str]) -> None:
    for version in versions:
        if version_dir(version).exists():
            raise FileExistsError(f"Release already exists: {version_dir(version)}")

    source = data_path.read_bytes()
    frame = pd.read_csv(BytesIO(source))
    required = [*FEATURES, TARGET]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    raw_rows = len(frame)
    frame = frame[required].apply(pd.to_numeric, errors="raise").drop_duplicates()
    if frame[TARGET].isna().any() or set(frame[TARGET]) != {0, 1}:
        raise ValueError(f"{TARGET} must contain both binary classes and no missing labels")

    x_train, x_val, y_train, y_val = train_test_split(
        frame[FEATURES], frame[TARGET], test_size=0.2, stratify=frame[TARGET],
        random_state=SEED,
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
    ])
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_val)[:, 1]
    trained_at = datetime.now(timezone.utc).isoformat()

    for version in versions:
        threshold = RELEASES[version]
        labels = probabilities >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, labels, average="binary", zero_division=0,
        )
        meta = {
            "model_version": version,
            "algorithm": "LogisticRegression",
            "pipeline": list(model.named_steps),
            "threshold": threshold,
            "target": TARGET,
            "features": FEATURES,
            "trained_at": trained_at,
            "scikit_learn_version": sklearn.__version__,
            "data": {
                "file": data_path.name,
                "sha256": sha256(source).hexdigest(),
                "raw_rows": raw_rows,
                "duplicate_rows_removed": raw_rows - len(frame),
                "train_rows": len(x_train),
                "validation_rows": len(x_val),
                "validation_fraction": 0.2,
                "stratified": True,
                "random_state": SEED,
            },
            "metrics": {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "accuracy": float(accuracy_score(y_val, labels)),
                "roc_auc": float(roc_auc_score(y_val, probabilities)),
                "confusion_matrix": confusion_matrix(y_val, labels, labels=[0, 1]).tolist(),
            },
        }

        directory = version_dir(version)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as staging:
            bundle = Path(staging) / version
            bundle.mkdir()
            joblib.dump(model, bundle / "model.joblib")
            write_json(bundle / "meta.json", meta)
            etalons = []
            for profile in PROFILES:
                validated = CreditFeatures.model_validate(dict(zip(FEATURES, profile, strict=True)))
                request = validated.model_dump(by_alias=True)
                etalons.append({"request": request, "expected": predict(model, meta, request)})
            write_json(bundle / "etalon.json", etalons)
            bundle.rename(directory)
        print(f"{version}: {meta['metrics']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and save the credit scoring pipeline")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "training.csv")
    parser.add_argument("--version", choices=RELEASES, action="append",
                        help="Repeat to generate multiple versions. Default: both versions.")
    args = parser.parse_args()
    train(args.data, list(dict.fromkeys(args.version or RELEASES)))
