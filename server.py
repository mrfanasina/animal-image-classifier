"""Point d'entrée pour Render : interface Gradio + API FastAPI.

Un seul service web expose tout :
    GET  /                     interface Gradio (import d'image)
    GET  /api/                 infos sur l'API
    GET  /api/health           état du service et du modèle
    POST /api/predict          prédiction (champ multipart "file")
    GET  /docs                 documentation interactive (routes /api/...)

Pour lancer en local :
    uvicorn server:app --host 0.0.0.0 --port 8000

Sur Render le port vient de la variable d'environnement PORT :
    uvicorn server:app --host 0.0.0.0 --port $PORT
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import gradio as gr

from api.main import router as api_router
from app import demo

app = FastAPI(
    title="Animal Image Classifier",
    description=(
        "API pour classer des images d'animaux : chat, chien ou oiseau. "
        "Le modèle est MobileNetV2 (transfer learning, PyTorch)."
    ),
    version="1.0.0",
)
# on autorise les appels depuis le site statique, qui est sur une autre origine
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")
app = gr.mount_gradio_app(app, demo, path="/")
