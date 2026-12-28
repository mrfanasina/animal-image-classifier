"""Entraînement du modèle MobileNetV2 (transfer learning) : Chat / Chien / Oiseau.

Deux phases :
1. Tête de classification seule entraînée (couches convolutives gelées).
2. Fine-tuning de tout le réseau avec un taux d'apprentissage plus faible.

Le meilleur modèle (selon l'accuracy de validation) est enregistré dans
models/model.pth.

Exemple :
    python -m src.train --data-dir dataset --epochs 10 --output models/model.pth
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from src.preprocessing import CLASSES, IMG_SIZE, AnimalDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_backbone_trainable(model: nn.Module, trainable: bool):
    """Gèle ou dégèle les couches convolutives (features)."""
    for param in model.features.parameters():
        param.requires_grad = trainable


def build_model(
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """MobileNetV2 pré-entraîné sur ImageNet, avec une nouvelle tête linéaire."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    set_backbone_trainable(model, not freeze_backbone)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
    frozen_backbone: bool = False,
):
    """Une passe sur le loader. Retourne (loss moyenne, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)
    if is_train and frozen_backbone:
        # BatchNorm du backbone gelé : ne pas modifier ses statistiques.
        model.features.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def save_checkpoint(path: Path, model: nn.Module, epoch: int, val_acc: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "mobilenet_v2",
            "num_classes": len(CLASSES),
            "classes": list(CLASSES),
            "img_size": IMG_SIZE,
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "val_acc": val_acc,
        },
        path,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Entraîne MobileNetV2 sur 3 classes.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("models/model.pth"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--unfreeze-epoch",
        type=int,
        default=3,
        help="Époque à partir de laquelle tout le réseau est dégelé (défaut : 3).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate, tête seule.")
    parser.add_argument(
        "--unfreeze-lr",
        type=float,
        default=1e-4,
        help="Learning rate après dégel du backbone.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Ne pas charger les poids ImageNet (débogage uniquement).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda ou cuda:0 (défaut : auto).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Périphérique : {device}")

    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "validation"
    pin_memory = device.type == "cuda"

    train_dataset = AnimalDataset(train_dir, train=True)
    val_dataset = AnimalDataset(val_dir, train=False)
    print(f"Images d'entraînement : {len(train_dataset)} | validation : {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    model = build_model(
        pretrained=not args.no_pretrained,
        freeze_backbone=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    history = []
    best_val_acc = 0.0
    best_epoch = 0
    unfrozen = False
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        if not unfrozen and epoch > args.unfreeze_epoch:
            set_backbone_trainable(model, True)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.unfreeze_lr)
            unfrozen = True
            print(f"--- Époque {epoch} : fine-tuning de tout le réseau (lr={args.unfreeze_lr}) ---")

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            frozen_backbone=not unfrozen,
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "backbone_frozen": not unfrozen,
                "lr": args.lr if not unfrozen else args.unfreeze_lr,
            }
        )

        print(
            f"Époque {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(args.output, model, epoch, val_acc)

    elapsed = time.time() - start_time
    history_path = args.output.parent / f"{args.output.stem}_history.json"
    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2, ensure_ascii=False)

    print(f"\nMeilleur modèle : époque {best_epoch}, val acc {best_val_acc:.4f}")
    print(f"Modèle enregistré : {args.output}")
    print(f"Historique enregistré : {history_path}")
    print(f"Durée : {elapsed:.0f} s")


if __name__ == "__main__":
    main()
