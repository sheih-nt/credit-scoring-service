"""Check a running service using the same reference inputs as the local tests."""
import argparse
import json
import math

import httpx

from app.scoring import version_dir


def smoke(url: str, version: str) -> None:
    directory = version_dir(version)
    cases = json.loads((directory / "etalon.json").read_text(encoding="utf-8"))
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    with httpx.Client(base_url=url, timeout=10) as client:
        assert client.get("/health").raise_for_status().json() == {
            "status": "ok", "model_version": version,
        }
        assert client.get("/model-info").raise_for_status().json() == meta
        for case in cases:
            body = client.post("/predict", json=case["request"]).raise_for_status().json()
            expected = case["expected"]
            assert body["class"] == expected["class"]
            assert body["model_version"] == version
            assert math.isclose(body["probability"], expected["probability"], abs_tol=1e-10)
        assert client.post("/predict", json={}).status_code == 422
    print(f"{url} | {version} | health, model-info, {len(cases)} predictions, and 422: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8077")
    parser.add_argument("--version", default="1.1.0")
    args = parser.parse_args()
    smoke(args.url, args.version)
