import logging
from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from model_pipeline import load_model, predict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mlops-api")

MODEL_PATH = "diabetes_model.joblib"
ml_state: dict[str, Any] = {"model_loaded": False}


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="Dictionnaire des caractéristiques d'entrée pour la prédiction",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model(MODEL_PATH)
        ml_state["model_loaded"] = True
        logger.info("Modèle chargé depuis %s", MODEL_PATH)
    except Exception as exc:
        ml_state["model_loaded"] = False
        logger.error("Erreur lors du chargement de %s : %s", MODEL_PATH, exc)
    yield


app = FastAPI(title="Diabetes MLOps API", version="0.1.0", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "model_path": MODEL_PATH}


@app.post("/predict")
def predict_endpoint(payload: PredictionRequest) -> dict[str, Any]:
    try:
        return predict(features=payload.features, filepath=MODEL_PATH)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Erreur de prédiction : {exc}"
        ) from exc
