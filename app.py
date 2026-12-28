"""Interface Gradio : Animal Classifier AI.

Lancement (depuis la racine du projet) :
    python app.py

Le fichier est aussi le point d'entrée pour Hugging Face Spaces (app_file: app.py).
"""

import os
from pathlib import Path

import gradio as gr

from src.predict import AnimalClassifier
from src.preprocessing import DISPLAY_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.pth"))

classifier = AnimalClassifier(MODEL_PATH)


def classify(image):
    """Retourne {label lisible: probabilité} pour l'interface."""
    if image is None:
        return {}
    result = classifier.predict(image)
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
    demo.launch()
