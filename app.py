"""Interface Gradio : Animal Classifier AI.

Lancement (depuis la racine du projet) :
    python app.py

Le fichier est aussi le point d'entrée pour Hugging Face Spaces (app_file: app.py).
Sur un Space avec le matériel ZeroGPU (gratuit), la prédiction est décorée par
@spaces.GPU : le GPU n'est attribué que pendant la fonction. En local, le
décorateur est absent et la prédiction tourne sur le CPU (ou le GPU local).
"""

import os
from pathlib import Path

import gradio as gr
import torch

from src.predict import AnimalClassifier
from src.preprocessing import DISPLAY_NAMES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.pth"))

try:  # package présent uniquement dans l'environnement Hugging Face Spaces
    import spaces
except ImportError:
    spaces = None

classifier = None


def get_classifier() -> AnimalClassifier:
    """Charge le modèle une seule fois, sur le premier appareil disponible."""
    global classifier
    if classifier is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        classifier = AnimalClassifier(MODEL_PATH, device=device)
    return classifier


def _classify(image):
    """Retourne {label lisible: probabilité} pour l'interface."""
    if image is None:
        return {}
    result = get_classifier().predict(image)
    return {
        DISPLAY_NAMES.get(class_name, class_name): probability
        for class_name, probability in result["probabilities"].items()
    }


# Avec ZeroGPU, le GPU est disponible seulement dans la fonction décorée.
classify = spaces.GPU(_classify) if spaces is not None else _classify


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
