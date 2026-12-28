"""Évaluation du modèle sur l'ensemble de test.

Calcule et enregistre :
- l'accuracy ;
- precision, recall, F1-score par classe (et moyennes macro / pondérée) ;
- la matrice de confusion (JSON et image PNG).

Exemple :
    python -m src.evaluate --model models/model.pth --data-dir dataset --split test
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.preprocessing import AnimalDataset
from src.train import build_model


def compute_metrics(y_true, y_pred, classes):
    """Calcule accuracy, métriques par classe, moyennes et matrice de confusion."""
    n_classes = len(classes)
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label][pred_label] += 1

    total = sum(sum(row) for row in matrix)
    per_class = {}
    for index, class_name in enumerate(classes):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(matrix[row][index] for row in range(n_classes))

        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    accuracy = (
        sum(matrix[i][i] for i in range(n_classes)) / total if total else 0.0
    )

    def average(metric, weighted: bool):
        if not total:
            return 0.0
        if weighted:
            return sum(per_class[c][metric] * per_class[c]["support"] for c in classes) / total
        return sum(per_class[c][metric] for c in classes) / n_classes

    return {
        "accuracy": accuracy,
        "n_samples": total,
        "per_class": per_class,
        "macro_avg": {
            "precision": average("precision", False),
            "recall": average("recall", False),
            "f1": average("f1", False),
        },
        "weighted_avg": {
            "precision": average("precision", True),
            "recall": average("recall", True),
            "f1": average("f1", True),
        },
        "confusion_matrix": {"labels": list(classes), "matrix": matrix},
    }


def plot_confusion_matrix(matrix, classes, output_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Classe réelle",
        xlabel="Classe prédite",
        title="Matrice de confusion",
    )

    threshold = max(max(row) for row in matrix) / 2 if matrix else 0
    for row in range(len(classes)):
        for column in range(len(classes)):
            value = matrix[row][column]
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def print_report(metrics):
    print(f"\nAccuracy : {metrics['accuracy']:.4f} ({metrics['n_samples']} images)")
    print(f"{'Classe':<10}{'Precision':>10}{'Recall':>10}{'F1-score':>10}{'Support':>9}")
    for class_name, values in metrics["per_class"].items():
        print(
            f"{class_name:<10}{values['precision']:>10.3f}{values['recall']:>10.3f}"
            f"{values['f1']:>10.3f}{values['support']:>9}"
        )
    for name in ("macro_avg", "weighted_avg"):
        values = metrics[name]
        print(
            f"{name:<10}{values['precision']:>10.3f}{values['recall']:>10.3f}"
            f"{values['f1']:>10.3f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Évalue le modèle sur un split.")
    parser.add_argument("--model", type=Path, default=Path("models/model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "validation", "test"],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    checkpoint = torch.load(args.model, map_location=device)
    classes = list(checkpoint["classes"])

    model = build_model(
        num_classes=len(classes),
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    dataset = AnimalDataset(args.data_dir / args.split, train=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(f"Évaluation de {args.model} sur {args.data_dir / args.split} ({len(dataset)} images)")

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            predictions = model(images).argmax(dim=1).cpu().tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(predictions)

    metrics = compute_metrics(y_true, y_pred, classes)
    metrics["split"] = args.split
    metrics["model"] = str(args.model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    confusion_path = args.output_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"]["matrix"], classes, confusion_path
    )

    print_report(metrics)
    print(f"\nMétriques enregistrées : {metrics_path}")
    print(f"Matrice de confusion : {confusion_path}")


if __name__ == "__main__":
    main()
