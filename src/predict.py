"""Prédiction sur une image à partir du modèle entraîné (models/model.pth).

Exemple en ligne de commande :
    python -m src.predict --image photo.jpg
"""

import argparse
import json
import os
import threading
from pathlib import Path

import torch

from src.preprocessing import build_transforms, load_image
from src.train import build_model

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pth"

_shared_classifier = None
_shared_lock = threading.Lock()


class AnimalClassifier:
    """Charge le modèle une fois et prédit la classe d'une image."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, device=None):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Modèle introuvable : {model_path}. "
                "Lancez d'abord l'entraînement : python -m src.train"
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        checkpoint = torch.load(model_path, map_location=self.device)
        self.classes = list(checkpoint["classes"])
        self.transform = build_transforms(train=False)

        self.model = build_model(
            num_classes=len(self.classes),
            pretrained=False,
            freeze_backbone=False,
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image) -> dict:
        """Retourne la classe prédite et les probabilités des 3 classes.

        image : chemin de fichier, objet PIL.Image, bytes ou tenseur non normalisé.
        """
        tensor = self.transform(load_image(image)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()

        best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {
            "prediction": self.classes[best_index],
            "confidence": round(probabilities[best_index], 4),
            "probabilities": {
                class_name: round(prob, 4)
                for class_name, prob in zip(self.classes, probabilities)
            },
        }


def get_classifier(model_path=None, device=None) -> "AnimalClassifier":
    """Retourne l'unique instance du modèle, chargée au premier appel.

    Le modèle est partagé par l'interface Gradio et l'API FastAPI : il n'est
    chargé qu'une fois en mémoire. Le chemin par défaut vient de la variable
    d'environnement MODEL_PATH, sinon models/model.pth.
    """
    global _shared_classifier
    if _shared_classifier is None:
        with _shared_lock:
            if _shared_classifier is None:
                path = model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)
                _shared_classifier = AnimalClassifier(path, device=device)
    return _shared_classifier


def parse_args():
    parser = argparse.ArgumentParser(description="Prédit la classe d'une image.")
    parser.add_argument("--image", type=Path, required=True, help="Chemin de l'image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Chemin du fichier modèle (défaut : models/model.pth).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    classifier = AnimalClassifier(args.model)
    result = classifier.predict(args.image)

    print(f"Prédiction : {result['prediction']} ({result['confidence'] * 100:.1f} %)")
    for class_name, prob in sorted(
        result["probabilities"].items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {class_name:<5} : {prob * 100:.1f} %")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
