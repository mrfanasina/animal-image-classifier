"""Construction du dataset train / validation / test (70 % / 15 % / 15 %).

Sources acceptées :
1. Un dossier local de type Animals-10 (Kaggle) : <source>/<classe>/images...
   Les noms de dossiers italiens (gatto, cane, uccello/gallina) sont reconnus.
2. Un fichier parquet Hugging Face (Rapidata/Animals-10) avec les colonnes image et label.
3. Si on donne aucune source, le script télécharge le parquet Hugging Face (option --download).

Exemples :
    python -m src.prepare_dataset --source-dir /chemin/raw-img --per-class 600
    python -m src.prepare_dataset --parquet /chemin/train.parquet --per-class 600
    python -m src.prepare_dataset --download --per-class 600
"""

import argparse
import io
import json
import random
import urllib.request
from pathlib import Path

from PIL import Image

CLASSES = ["cat", "dog", "bird"]
SPLITS = ["train", "validation", "test"]

# les noms de classes peuvent être en anglais, italien ou français
CLASS_ALIASES = {
    "cat": "cat",
    "cats": "cat",
    "gatto": "cat",
    "gatti": "cat",
    "chat": "cat",
    "dog": "dog",
    "dogs": "dog",
    "cane": "dog",
    "cani": "dog",
    "chien": "dog",
    "bird": "bird",
    "birds": "bird",
    "uccello": "bird",
    "uccelli": "bird",
    "gallina": "bird",
    "galline": "bird",
    "chicken": "bird",
    "chickens": "bird",
    "oiseau": "bird",
}

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HF_PARQUET_URL = (
    "https://huggingface.co/datasets/Rapidata/Animals-10/resolve/main/"
    "data/train-00000-of-00001.parquet"
)


def normalize_label(value):
    """Renvoie 'cat', 'dog' ou 'bird', sinon None."""
    if value is None:
        return None
    key = str(value).strip().lower()
    return CLASS_ALIASES.get(key)


def collect_from_dir(source_dir, per_class: int, seed: int):
    """Liste les images d'un dossier Animals-10 local, classe par classe."""
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Dossier source introuvable : {source_dir}")

    rng = random.Random(seed)
    items = {cls: [] for cls in CLASSES}

    for class_dir in sorted(source_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = normalize_label(class_dir.name)
        if label is None:
            print(f"[info] classe ignorée : {class_dir.name}")
            continue
        files = [
            p
            for p in sorted(class_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
        ]
        if per_class > 0 and len(files) > per_class:
            files = rng.sample(files, per_class)
        items[label].extend(files)

    return items


def parquet_class_names(schema):
    """Lit les noms de classes dans les métadonnées Hugging Face du parquet."""
    try:
        metadata = schema.metadata or {}
        info = json.loads(metadata[b"huggingface"].decode("utf-8"))
        features = info["info"]["features"]
        if isinstance(features, dict):
            label_feature = features.get("label")
            if isinstance(label_feature, dict) and "names" in label_feature:
                return list(label_feature["names"])
        elif isinstance(features, list):
            for feature in features:
                if isinstance(feature, dict) and "names" in feature:
                    return list(feature["names"])
    except Exception:
        pass
    return None


def collect_from_parquet(parquet_path, per_class: int, seed: int, label_names=None):
    """Lit un parquet (image, label) et prend jusqu'à per_class images par
    classe avec un réservoir, comme ça la mémoire reste limitée.

    label_names : noms des classes dans l'ordre des labels entiers (pas obligatoire,
    mais si on le donne ça passe avant les métadonnées du parquet).
    """
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(parquet_path)
    names = list(label_names) if label_names else parquet_class_names(parquet_file.schema_arrow)

    rng = random.Random(seed)
    reservoirs = {cls: [] for cls in CLASSES}
    seen = {cls: 0 for cls in CLASSES}

    for batch in parquet_file.iter_batches(batch_size=256):
        columns = batch.to_pydict()
        labels = columns["label"]
        images = columns["image"]
        for raw_label, image in zip(labels, images):
            if isinstance(raw_label, int) or (
                isinstance(raw_label, str) and raw_label.isdigit()
            ):
                if not names:
                    raise ValueError(
                        "Labels entiers sans noms de classes dans le parquet. "
                        "Relancez avec --label-names \"Nom0,Nom1,...\" dans l'ordre des labels."
                    )
                raw_label = names[int(raw_label)]
            label = normalize_label(raw_label)
            if label is None:
                continue

            seen[label] += 1
            raw = image.get("bytes") if isinstance(image, dict) else image
            if not raw:
                continue

            bucket = reservoirs[label]
            if per_class <= 0 or len(bucket) < per_class:
                bucket.append(raw)
            else:
                j = rng.randrange(seen[label])
                if j < per_class:
                    bucket[j] = raw

    return reservoirs


def build_plan(items_by_class, ratios, seed: int):
    """Découpe chaque classe en train / validation / test selon les proportions."""
    rng = random.Random(seed)
    plan = {split: {cls: [] for cls in CLASSES} for split in SPLITS}

    for cls in CLASSES:
        items = list(items_by_class.get(cls, []))
        rng.shuffle(items)
        n = len(items)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        plan["train"][cls] = items[:n_train]
        plan["validation"][cls] = items[n_train : n_train + n_val]
        plan["test"][cls] = items[n_train + n_val :]

    return plan


def save_image(source, destination: Path, max_side: int):
    """Décode l'image, la passe en RGB, la redimensionne et l'enregistre en JPEG."""
    if isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    image = image.convert("RGB")
    if max_side > 0:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, "JPEG", quality=90)


def download_parquet(download_dir: Path) -> Path:
    """Télécharge le parquet Animals-10 depuis Hugging Face (si il est pas déjà là)."""
    download_dir.mkdir(parents=True, exist_ok=True)
    destination = download_dir / "animals10_train.parquet"
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"[info] fichier déjà présent : {destination}")
        return destination
    print(f"[info] téléchargement de {HF_PARQUET_URL}")
    urllib.request.urlretrieve(HF_PARQUET_URL, destination)
    print(f"[info] téléchargé vers {destination}")
    return destination


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prépare le dataset Chat / Chien / Oiseau."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Dossier Animals-10 local contenant les sous-dossiers de classes.",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        help="Fichier parquet local (colonnes image, label).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Télécharge le parquet Animals-10 depuis Hugging Face.",
    )
    parser.add_argument(
        "--label-names",
        default=None,
        help="Noms des classes séparés par des virgules, pour un parquet à labels entiers.",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path("data_cache"),
        help="Dossier de téléchargement du parquet (défaut : data_cache).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset"),
        help="Dossier de sortie (défaut : dataset).",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=0,
        help="Nombre maximum d'images par classe (0 = toutes).",
    )
    parser.add_argument(
        "--split",
        type=float,
        nargs=3,
        default=[0.70, 0.15, 0.15],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Proportions train validation test (défaut : 0.70 0.15 0.15).",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=512,
        help="Taille maximale du plus grand côté en pixels (défaut : 512).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    if abs(sum(args.split) - 1.0) > 1e-6:
        raise SystemExit("Erreur : la somme des proportions --split doit valoir 1.0")

    label_names = None
    if args.label_names:
        label_names = [name.strip() for name in args.label_names.split(",") if name.strip()]

    if args.source_dir:
        items = collect_from_dir(args.source_dir, args.per_class, args.seed)
    elif args.parquet:
        items = collect_from_parquet(args.parquet, args.per_class, args.seed, label_names)
    else:
        parquet_path = download_parquet(args.download_dir)
        items = collect_from_parquet(parquet_path, args.per_class, args.seed, label_names)

    total = sum(len(v) for v in items.values())
    if total == 0:
        raise SystemExit(
            "Erreur : aucune image trouvée pour cat / dog / bird. "
            "Vérifiez la source et les noms de classes."
        )

    plan = build_plan(items, args.split, args.seed)

    counts = {split: {} for split in SPLITS}
    skipped = 0
    for split in SPLITS:
        for cls in CLASSES:
            out_dir = args.output / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            saved = 0
            for index, source in enumerate(plan[split][cls]):
                destination = out_dir / f"{cls}_{index:05d}.jpg"
                try:
                    save_image(source, destination, args.max_side)
                    saved += 1
                except Exception as exc:  # image corrompue ou illisible
                    skipped += 1
                    print(f"[warn] image ignorée ({exc})")
            counts[split][cls] = saved

    print("\nDataset créé dans", args.output)
    header = "split        " + "".join(f"{cls:>8}" for cls in CLASSES) + f"{'total':>8}"
    print(header)
    for split in SPLITS:
        row = f"{split:<13}" + "".join(f"{counts[split][cls]:>8}" for cls in CLASSES)
        row += f"{sum(counts[split].values()):>8}"
        print(row)
    if skipped:
        print(f"{skipped} image(s) ignorée(s) car illisible(s).")


if __name__ == "__main__":
    main()
