from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.config import feature_columns, load_params
from src.logging_setup import setup_logging
from src.service.model_loader import holder
from src.service.schemas import (
    BatchPrediction,
    BatchRequest,
    Customer,
    Explanation,
    FeatureContribution,
    HealthResponse,
    Prediction,
    ReloadResponse,
    VersionResponse,
)

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def _configure_service_logging() -> logging.Logger:
    logger = setup_logging()
    root = logging.getLogger()
    req_filter = RequestIdFilter()
    for handler in root.handlers:
        handler.addFilter(req_filter)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(name)s [req=%(request_id)s] | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    return logger


log = _configure_service_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Модель грузится один раз при старте процесса
    if not holder.loaded:
        try:
            holder.load()
            log.info("Модель загружена: %s", holder.version)
        except Exception as exc:
            log.error("Не удалось загрузить модель: %s", exc)
    yield


app = FastAPI(
    title="Churn Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    token = request_id_var.set(req_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = req_id
        log.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response
    finally:
        request_id_var.reset(token)


def _ensure_model_loaded() -> None:
    if not holder.loaded:
        raise HTTPException(status_code=503, detail="Модель не загружена")


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if holder.loaded else "degraded",
        model_loaded=holder.loaded,
        model_version=holder.version,
    )


@app.get("/version", response_model=VersionResponse, tags=["service"])
def version() -> VersionResponse:
    return VersionResponse(
        service_version=app.version,
        model_version=holder.version,
        details=holder.get_version_details(),
    )


@app.post("/reload", response_model=ReloadResponse, tags=["service"])
def reload_model() -> ReloadResponse:
    """Перезагружает модель из реестра (или локального фолбэка) без рестарта процесса."""
    try:
        holder.load()
    except Exception as exc:
        log.error("Ошибка перезагрузки модели: %s", exc)
        raise HTTPException(status_code=503, detail=f"Не удалось перезагрузить модель: {exc}") from exc
    log.info("Модель перезагружена: %s", holder.version)
    return ReloadResponse(status="ok", model_version=holder.version)


@app.post("/predict", response_model=Prediction, tags=["inference"])
def predict(customer: Customer) -> Prediction:
    _ensure_model_loaded()
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    df = pd.DataFrame([customer.model_dump()])[feature_columns(params)]
    proba = float(holder.model.predict_proba(df)[0, 1])
    return Prediction(
        churn_probability=round(proba, 6),
        churn=int(proba >= threshold),
        threshold=threshold,
        model_version=holder.version,
    )


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
def predict_batch(batch: BatchRequest) -> BatchPrediction:
    _ensure_model_loaded()
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    df = pd.DataFrame([item.model_dump() for item in batch.items])[feature_columns(params)]
    probas = holder.model.predict_proba(df)[:, 1]
    predictions = [
        Prediction(
            churn_probability=round(float(p), 6),
            churn=int(float(p) >= threshold),
            threshold=threshold,
            model_version=holder.version,
        )
        for p in probas
    ]
    return BatchPrediction(predictions=predictions, count=len(predictions))


@app.post("/explain", response_model=Explanation, tags=["inference"])
def explain(customer: Customer) -> Explanation:
    """Возвращает топ-5 признаков с наибольшим вкладом в предсказание."""
    _ensure_model_loaded()
    params = load_params()
    threshold = float(params["evaluate"]["threshold"])
    df = pd.DataFrame([customer.model_dump()])[feature_columns(params)]
    proba = float(holder.model.predict_proba(df)[0, 1])

    preprocessor = holder.model.named_steps["preprocess"]
    estimator = holder.model.named_steps["model"]
    names = list(preprocessor.get_feature_names_out())

    transformed = preprocessor.transform(df)
    values = (
        transformed.toarray().ravel() if hasattr(transformed, "toarray") else np.asarray(transformed).ravel()
    )

    if hasattr(estimator, "coef_"):
        raw_scores = estimator.coef_.ravel() * values
        method = "linear_contribution"
    elif hasattr(estimator, "feature_importances_"):
        raw_scores = estimator.feature_importances_.ravel()
        method = "global_importance"
    else:
        raise HTTPException(status_code=501, detail="Модель не поддерживает объяснение признаков")

    ranked = sorted(zip(names, raw_scores), key=lambda pair: abs(float(pair[1])), reverse=True)[:5]
    top_features = [
        FeatureContribution(feature=name, contribution=round(float(val), 6)) for name, val in ranked
    ]
    return Explanation(
        churn_probability=round(proba, 6),
        churn=int(proba >= threshold),
        threshold=threshold,
        model_version=holder.version,
        method=method,
        top_features=top_features,
    )
