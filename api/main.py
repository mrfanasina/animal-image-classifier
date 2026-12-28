"""API REST de prédiction (FastAPI).

Démarrage (depuis la racine du projet) :
    uvicorn api.main:app --reload --port 8000

Points d'entrée :
    GET  /          informations sur l'API
    GET  /health    état du service et du modèle
    POST /predict   envoie une image (multipart/form-data, champ "file")
"""

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import AnimalClassifier  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.pth"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 Mo

classifier = None


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    classifier = AnimalClassifier(MODEL_PATH)
    yield
    classifier = None


app = FastAPI(
    title="Animal Image Classifier",
    description=(
        "API de classification d'images d'animaux : chat, chien ou oiseau. "
        "Modèle : MobileNetV2 (transfer learning, PyTorch)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "name": "Animal Image Classifier",
        "classes": ["cat", "dog", "bird"],
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict (champ multipart 'file')",
            "docs": "GET /docs",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if classifier is not None else "model_not_loaded",
        "model_loaded": classifier is not None,
        "device": str(classifier.device) if classifier is not None else None,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(..., description="Image de l'animal")):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Fichier vide.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Fichier trop volumineux (max 10 Mo).")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Fichier image invalide ou illisible.")

    if classifier is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé.")

    return classifier.predict(image)
