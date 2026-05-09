import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram
from prometheus_client import make_asgi_app

from app.models import load_model, resolve_model_paths
from app.preprocessing import PreprocessArtifacts, load_dataset, preprocess_text, build_artifacts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nlp-frontend")

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "modelos")))
DATASET_PATH = os.getenv("DATASET_PATH", str(BASE_DIR / "news_dataset.csv"))

app = FastAPI(title="Clasificador de noticias")

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.mount("/metrics", make_asgi_app())

REQUESTS_TOTAL = Counter("requests_total", "Total de peticiones recibidas")
REQUESTS_BY_MODEL = Counter("requests_by_model_total", "Peticiones por modelo", ["model"])
PREDICTIONS_BY_CLASS = Counter("predictions_by_class_total", "Predicciones por clase", ["label"])
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Latencia de predicción", ["model"])

artifacts: PreprocessArtifacts | None = None
model_paths: Dict[str, Path] = {}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=3)
    model: str = Field(..., description="LSTM, GRU o Transformer")


class ProbabilityItem(BaseModel):
    label: int
    label_name: str
    probability: float


class PredictResponse(BaseModel):
    model: str
    predicted_label: int
    predicted_label_name: str
    probabilities: List[ProbabilityItem]


@app.on_event("startup")
def startup_event() -> None:
    global artifacts, model_paths
    df = load_dataset(DATASET_PATH)
    artifacts = build_artifacts(df)
    model_paths = resolve_model_paths(MODEL_DIR)
    logger.info("Dataset cargado con %s clases", artifacts.num_classes)


@app.get("/")
def root() -> FileResponse:
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


@app.get("/models")
def get_models() -> Dict[str, List[str]]:
    return {"models": sorted(model_paths.keys())}


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    if artifacts is None:
        raise HTTPException(status_code=500, detail="Preprocesamiento no inicializado")

    model_name = payload.model.strip()
    if model_name not in model_paths:
        raise HTTPException(status_code=400, detail=f"Modelo no soportado: {model_name}")

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío")

    model_path = model_paths[model_name]
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Modelo no encontrado en {model_path}")

    REQUESTS_TOTAL.inc()
    REQUESTS_BY_MODEL.labels(model=model_name).inc()

    start = time.perf_counter()
    model = load_model(str(model_path))
    expected_len = model.input_shape[1] if len(model.input_shape) > 1 else artifacts.max_sequence_length
    embedding_layer = model.get_layer("embedding_layer")
    max_vocab = getattr(embedding_layer, "input_dim", None)
    inputs = preprocess_text(text, artifacts, max_len=int(expected_len), max_vocab=max_vocab)
    probs = model.predict(inputs, verbose=0)[0]
    elapsed = time.perf_counter() - start
    PREDICTION_LATENCY.labels(model=model_name).observe(elapsed)

    predicted_idx = int(np.argmax(probs))
    predicted_label = predicted_idx + 1
    label_map = {}
    raw_labels = os.getenv("CLASS_LABELS")
    if raw_labels:
        try:
            label_map = json.loads(raw_labels)
        except json.JSONDecodeError:
            label_map = {}
    label_name = label_map.get(str(predicted_label), f"Clase {predicted_label}")
    PREDICTIONS_BY_CLASS.labels(label=str(predicted_label)).inc()

    probabilities = [
        {
            "label": int(i + 1),
            "label_name": label_map.get(str(i + 1), f"Clase {i + 1}"),
            "probability": float(prob),
        }
        for i, prob in enumerate(probs)
    ]

    return PredictResponse(
        model=model_name,
        predicted_label=predicted_label,
    predicted_label_name=label_name,
        probabilities=probabilities,
    )
