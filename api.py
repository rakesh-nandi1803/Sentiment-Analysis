from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from train import (
    COMPLETED_TASKS,
    IN_PROGRESS_TASKS,
    MODEL_ARTIFACT_PATH,
    ROADMAP_STEPS,
    clean_dataset,
    ensure_model_bundle,
    predict_sentiment,
    preprocess_text,
)

app = FastAPI(
    title="Sentiment Analysis API",
    description="Train, inspect, and run predictions for the sentiment analysis roadmap project.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to analyze")


@lru_cache(maxsize=1)
def get_model_bundle() -> dict:
    return ensure_model_bundle()


@app.on_event("startup")
def warm_model() -> None:
    get_model_bundle()


@app.get("/")
def read_project_status():
    bundle = get_model_bundle()
    return {
        "project": "Sentiment Analysis",
        "status": "ready",
        "completed_roadmap_steps": COMPLETED_TASKS,
        "next_improvements": IN_PROGRESS_TASKS,
        "algorithm": bundle["algorithm"],
        "dataset_rows": bundle["dataset_rows"],
        "trained_at": bundle["trained_at"],
        "confidence_thresholds": bundle["confidence_thresholds"],
        "model_artifact": str(MODEL_ARTIFACT_PATH),
        "endpoints": ["/health", "/roadmap", "/model-info", "/predict", "/preprocess-preview"],
    }


@app.get("/health")
def health_check():
    bundle = get_model_bundle()
    return {
        "status": "ok",
        "model_loaded": True,
        "labels": bundle["labels"],
        "dataset_rows": bundle["dataset_rows"],
        "model_version": bundle["model_version"],
    }


@app.get("/roadmap")
def read_roadmap():
    return {"steps": ROADMAP_STEPS}


@app.get("/model-info")
def read_model_info():
    bundle = get_model_bundle()
    dataset_rows = len(clean_dataset())
    return {
        "algorithm": bundle["algorithm"],
        "labels": bundle["labels"],
        "dataset_rows": dataset_rows,
        "trained_at": bundle["trained_at"],
        "confidence_thresholds": bundle["confidence_thresholds"],
        "metrics": bundle["metrics"],
    }


@app.post("/predict")
def predict_text_sentiment(request: TextRequest):
    try:
        return predict_sentiment(request.text, get_model_bundle())
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/preprocess-preview")
def preview_preprocessing(request: TextRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")

    preview = preprocess_text(request.text)
    return {
        "clean_text": preview["clean_text"],
        "tokens": preview["tokens"],
        "filtered_tokens": preview["filtered_tokens"],
        "stemmed_tokens": preview["stemmed_tokens"],
        "lemmatized_tokens": preview["lemmatized_tokens"],
    }
