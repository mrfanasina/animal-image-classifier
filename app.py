"""Interface Gradio : Animal Classifier AI.

Lancement seul (depuis la racine du projet) :
    python app.py

L'interface écoute sur 0.0.0.0 et sur le port de la variable d'environnement
PORT (7860 par défaut). Sur Render, le service complet (interface + API) est
servi par server.py ; ce fichier fournit l'objet `demo` utilisé par server.py.
"""

import os
from pathlib import Path

import gradio as gr

from src.predict import get_classifier
from src.preprocessing import DISPLAY_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.pth"))


def classify(image):
    """Retourne {label lisible: probabilité} pour l'interface."""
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
        "Système intelligent de reconnaissance d'animaux — Chat, Chien, Oiseau. "
        "Importez une photographie : le modèle MobileNetV2 calcule la probabilité "
        "de chaque catégorie. Les images qui ne représentent aucun de ces animaux "
        "peuvent être mal classées."
    ),
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
