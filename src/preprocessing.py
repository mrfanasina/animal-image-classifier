"""Prétraitement des images et construction des datasets."""

from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Ordre des classes = ordre des indices de sortie du modèle.
CLASSES = ["cat", "dog", "bird"]

# Noms affichés dans l'interface.
DISPLAY_NAMES = {"cat": "Chat", "dog": "Chien", "bird": "Oiseau"}

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_transforms(train: bool = False) -> transforms.Compose:
    """Transformations appliquées aux images avant le réseau.

    - train : augmentations légères pour limiter le surapprentissage.
    - évaluation : redimensionnement et recadrage centré uniquement.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_image(image) -> Image.Image:
    """Accepte un chemin ou une image PIL, retourne une image PIL RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


class AnimalDataset(Dataset):
    """Dataset d'images organisé en dossiers : <split>/<classe>/*.jpg.

    L'ordre des classes est fixé par CLASSES (cat, dog, bird), il ne dépend
    pas de l'ordre alphabétique des dossiers.
    """

    def __init__(self, split_dir, train: bool = False):
        self.split_dir = Path(split_dir)
        self.classes = list(CLASSES)
        self.transform = build_transforms(train=train)
        self.samples: list[tuple[Path, int]] = []

        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Dossier introuvable : {self.split_dir}")

        for label, class_name in enumerate(self.classes):
            class_dir = self.split_dir / class_name
            if not class_dir.is_dir():
                continue
            for path in sorted(class_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS:
                    self.samples.append((path, label))

        if not self.samples:
            raise FileNotFoundError(
                f"Aucune image trouvée dans {self.split_dir}. "
                "Vérifiez le dossier ou lancez src/prepare_dataset.py."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = load_image(path)
        return self.transform(image), label


def build_dataloader(
    split_dir,
    train: bool = False,
    batch_size: int = 32,
    num_workers: int = 4,
    device=None,
) -> DataLoader:
    """Crée un DataLoader pour un dossier de split (train/validation/test)."""
    dataset = AnimalDataset(split_dir, train=train)
    pin_memory = device is not None and getattr(device, "type", "") == "cuda"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
