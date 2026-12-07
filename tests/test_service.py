import json

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from app.main import create_app
from app.scoring import load_release, version_dir

VERSIONS = [("1.0.0", 0.5), ("1.1.0", 0.6)]


def etalons(version):
    return json.loads((version_dir(version) / "etalon.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("version", "threshold"), VERSIONS)
def test_release_and_reference_predictions(version, threshold):
    model, meta = load_release(version)
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["imputer", "scale", "clf"]
    assert meta["threshold"] == threshold
    assert len(meta["data"]["sha256"]) == 64
    assert set(meta["metrics"]) >= {"precision", "recall", "f1"}
    cases = etalons(version)
    assert len(cases) == 5
    assert {case["expected"]["class"] for case in cases} == {0, 1}
    with TestClient(create_app(version)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_version": version}
        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json() == meta
        for case in cases:
            response = client.post("/predict", json=case["request"])
            assert response.status_code == 200
            actual = response.json()
            expected = case["expected"]
            assert actual["model_version"] == version
            assert actual["class"] == expected["class"]
            assert actual["probability"] == pytest.approx(expected["probability"], abs=1e-10)


@pytest.mark.parametrize("overrides", [
    {"age": -1},
    {"age": "45"},
    {"age": True},
    {"NumberOfTimes90DaysLate": 1.5},
    {"DebtRatio": None},
    {"unknown": 1},
])
def test_invalid_fields(overrides):
    with TestClient(create_app()) as client:
        payload = etalons("1.1.0")[0]["request"] | overrides
        assert client.post("/predict", json=payload).status_code == 422


def test_missing_field_and_malformed_json():
    with TestClient(create_app()) as client:
        payload = etalons("1.1.0")[0]["request"]
        del payload["MonthlyIncome"]
        assert client.post("/predict", json=payload).status_code == 422
        assert client.post("/predict", content="{", headers={"Content-Type": "application/json"}).status_code == 422


def test_rollback_changes_class(monkeypatch):
    old, current = (etalons(version) for version, _ in VERSIONS)
    rollback_case = next(
        before["request"] for before, after in zip(old, current, strict=True)
        if before["expected"]["class"] != after["expected"]["class"]
    )
    predictions = []
    for version in ("1.1.0", "1.0.0"):
        monkeypatch.setenv("MODEL_VERSION", version)
        with TestClient(create_app()) as client:
            assert client.get("/health").json()["model_version"] == version
            response = client.post("/predict", json=rollback_case)
            assert response.status_code == 200
            predictions.append(response.json())

    current_score, rolled_back_score = predictions
    assert current_score["probability"] == rolled_back_score["probability"]
    assert [current_score["class"], rolled_back_score["class"]] == [0, 1]
