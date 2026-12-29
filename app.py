"""Interface Gradio : Animal Classifier AI.

Pour la lancer toute seule (depuis la racine du projet) :
    python app.py

Elle écoute sur 0.0.0.0 et sur le port de la variable d'environnement
PORT (7860 par défaut). Sur Render c'est server.py qui sert le service complet
(interface + API), et il vient récupérer l'objet `demo` ici.
"""

import os
from pathlib import Path

import gradio as gr

from src.predict import get_classifier
from src.preprocessing import DISPLAY_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.pth"))


def classify(image):
    """Renvoie {nom affiché: probabilité} pour l'interface."""
    if image is None:
        return {}
    result = get_classifier(MODEL_PATH).predict(image)
    return {
        DISPLAY_NAMES.get(class_name, class_name): probability
        for class_name, probability in result["probabilities"].items()
    }


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Image d'animal"),
    outputs=gr.Label(num_top_classes=3, label="Résultat de classification"),
    title="Animal Classifier AI",
    description=(
        "Reconnaissance d'animaux : Chat, Chien ou Oiseau. Importez une photo, "
        "le modèle MobileNetV2 calcule la probabilité de chaque catégorie. "
        "Si l'image ne montre aucun de ces animaux, le résultat peut etre faux."
    ),
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
