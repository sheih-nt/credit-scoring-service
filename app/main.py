from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schema import FEATURES, CreditFeatures, Prediction
from app.scoring import load_release, predict


def create_app(version: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        selected = version or os.getenv("MODEL_VERSION", "1.1.0")
        model, meta = load_release(selected)
        if meta["features"] != FEATURES:
            raise ValueError("Model feature list differs from the API input schema")
        app.state.release = model, meta
        yield

    app = FastAPI(title="Credit Scoring Service", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        detail = [
            {key: item[key] for key in ("loc", "msg", "type")}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health(request: Request):
        _, meta = request.app.state.release
        return {"status": "ok", "model_version": meta["model_version"]}

    @app.get("/model-info")
    def model_info(request: Request):
        _, meta = request.app.state.release
        return meta

    @app.post("/predict", response_model=Prediction)
    def score(features: CreditFeatures, request: Request):
        model, meta = request.app.state.release
        return predict(model, meta, features.model_dump(by_alias=True))

    return app


app = create_app()
