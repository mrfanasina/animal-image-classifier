---
title: Animal Image Classifier
emoji: 🐾
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Animal Image Classifier

Système intelligent de classification d'images d'animaux fondé sur le Deep Learning.
L'utilisateur importe une photographie et le modèle prédit la catégorie :

- **Chat** (cat)
- **Chien** (dog)
- **Oiseau** (bird)

## 1. Principe

![Architecture complète du pipeline](docs/architecture.png)

*Capture du pipeline complet — source modifiable : [`docs/architecture.html`](docs/architecture.html).*

Le projet utilise un réseau de neurones convolutif (CNN) : **MobileNetV2**, pré-entraîné
sur ImageNet. Les couches convolutives extraient les caractéristiques visuelles (contours,
textures, motifs, forme des oreilles, du bec, etc.). Une nouvelle couche de classification
est entraînée pour produire les probabilités des trois classes.

Pipeline :

```
Image en entrée
      ↓
Prétraitement (redimensionnement 224×224, tenseur, normalisation ImageNet)
      ↓
MobileNetV2 (extraction des caractéristiques)
      ↓
Couche de classification (3 sorties) → softmax
      ↓
Résultat : classe prédite + probabilités (ex. chat 96 %, chien 3 %, oiseau 1 %)
```

L'entraînement se fait par **transfer learning** en deux phases :

1. Les couches convolutives sont gelées ; seule la tête de classification est entraînée.
2. À partir de l'époque `--unfreeze-epoch`, tout le réseau est dégelé avec un
   taux d'apprentissage plus faible (fine-tuning).

## 2. Structure du dépôt

```
animal-image-classifier/
│
├── dataset/                  # généré par src/prepare_dataset.py (ignoré par git)
│   ├── train/{cat,dog,bird}/
│   ├── validation/{cat,dog,bird}/
│   └── test/{cat,dog,bird}/
│
├── models/
│   ├── model.pth             # modèle entraîné (créé par src/train.py)
│   └── model_history.json    # historique d'entraînement
│
├── src/
│   ├── prepare_dataset.py    # téléchargement / découpage 70-15-15 du dataset
│   ├── preprocessing.py      # transformations, dataset PyTorch, DataLoader
│   ├── train.py              # entraînement MobileNetV2 (transfer learning)
│   ├── evaluate.py           # accuracy, precision, recall, F1, matrice de confusion
│   └── predict.py            # prédiction sur une image
│
├── api/
│   └── main.py               # API FastAPI (POST /predict)
│
├── docs/
│   ├── architecture.png      # capture du pipeline complet (livrable)
│   └── architecture.html     # source de la capture
│
├── results/
│   ├── metrics.json          # métriques obtenues sur le jeu de test
│   └── confusion_matrix.png  # matrice de confusion
│
├── app.py                    # interface Gradio (point d'entrée Hugging Face Spaces)
├── Animal_Image_Classifier_Colab.ipynb   # notebook d'entraînement sur Google Colab
├── animal-image-classifier.zip           # archive du projet à téléverser dans Colab
├── requirements.txt
├── README.md
└── .gitignore
```

## 3. Installation

Python 3.10 ou plus récent. Depuis la racine du projet :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

# Version CPU de PyTorch (plus légère) :
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Avec un GPU NVIDIA, installez plutôt PyTorch avec CUDA (voir https://pytorch.org/get-started/locally/).

## 3 bis. Entraînement sur Google Colab

Pour entraîner sans GPU local, utilisez `Animal_Image_Classifier_Colab.ipynb` :

1. Ouvrez https://colab.research.google.com puis `Fichier` → `Importer un notebook` → choisissez le notebook.
2. Menu `Exécution` → `Modifier le type d'exécution` → `T4 GPU` → `Enregistrer`.
3. Téléversez `animal-image-classifier.zip` dans Colab (icône dossier à gauche) ou déposez-le dans `Mon Drive`. Vous pouvez aussi mettre l'URL du dépôt GitHub dans la cellule 2 du notebook.
4. Exécutez les cellules dans l'ordre : dépendances, dataset, entraînement, évaluation, test, sauvegarde.

Le notebook installe seulement `pyarrow` : PyTorch avec CUDA est déjà présent dans Colab.
À la fin, téléchargez `models/model.pth` et `results/` : rien n'est conservé quand la session Colab se ferme.

## 4. Dataset

### Option A — Animals-10 (recommandée dans le sujet)

Dataset Kaggle : https://www.kaggle.com/datasets/alessiocorrado99/animals10
(téléchargement manuel ou via l'outil `kaggle`).

Deux façons de préparer les données :

```bash
# A1. Dossier Kaggle décompressé (raw-img/ avec gatto, cane, uccello...)
python -m src.prepare_dataset --source-dir /chemin/raw-img --per-class 600

# A2. Parquet Hugging Face (Rapidata/Animals-10, nettoyé) — téléchargé automatiquement
python -m src.prepare_dataset --download --per-class 600
```

Le script :

- garde les classes chat, chien, oiseau (les noms italiens `gatto`, `cane`,
  `uccello`/`gallina` et anglais `cat`, `dog`, `bird`/`chicken` sont reconnus) ;
- limite à `--per-class` images par classe (`0` = toutes) ;
- découpe chaque classe en **train 70 % / validation 15 % / test 15 %** ;
- redimensionne les images (plus grand côté 512 px) et les enregistre en JPEG
  dans `dataset/<split>/<classe>/`.

> Remarque sur Animals-10 : la classe « bird » (italien *gallina*) contient surtout
> des poules. Le parquet Rapidata la nomme d'ailleurs `Chicken` et le script la
> rattache à `bird`. Pour un « oiseau » plus général (oiseaux sauvages), complétez
> avec des images d'oiseaux variés ou utilisez l'option B.

### Option B — Oxford-IIIT Pet + images d'oiseaux

- Oxford-IIIT Pet : https://www.robots.ox.ac.uk/~vgg/data/pets/ (chats et chiens).
- Oiseaux : CUB-200-2011 ou une classe « bird » d'un dataset public.

Classez les images dans des dossiers `cat/`, `dog/`, `bird/` puis lancez :

```bash
python -m src.prepare_dataset --source-dir /chemin/dossier_classes --per-class 600
```

## 5. Entraînement

```bash
python -m src.train --data-dir dataset --epochs 10 --batch-size 32 --output models/model.pth
```

Options utiles :

| Option | Défaut | Rôle |
|---|---|---|
| `--epochs` | 10 | nombre d'époques |
| `--unfreeze-epoch` | 3 | époque de dégel du backbone |
| `--lr` | 1e-3 | taux d'apprentissage (tête seule) |
| `--unfreeze-lr` | 1e-4 | taux d'apprentissage après dégel |
| `--batch-size` | 32 | taille des lots |
| `--device` | auto | `auto`, `cpu`, `cuda` |
| `--no-pretrained` | — | poids aléatoires (débogage) |

Le meilleur modèle (selon l'accuracy de validation) est sauvegardé dans
`models/model.pth`, l'historique dans `models/model_history.json`.

## 6. Évaluation

```bash
python -m src.evaluate --model models/model.pth --data-dir dataset --split test
```

Sorties :

- `results/metrics.json` : accuracy, precision, recall, F1 par classe, moyennes
  macro et pondérée, matrice de confusion ;
- `results/confusion_matrix.png` : matrice de confusion en image ;
- rapport affiché dans le terminal.

Les résultats obtenus après entraînement sont à reporter ici (tableau des métriques
et matrice de confusion) pour le rapport.

### Résultats obtenus

Entraînement : 10 époques sur Google Colab (GPU T4), 600 images par classe
(1 800 au total), puis évaluation sur le jeu de test (270 images, 90 par classe).

| Classe | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Chat (cat) | 1,000 | 0,989 | 0,994 | 90 |
| Chien (dog) | 0,978 | 0,989 | 0,983 | 90 |
| Oiseau (bird) | 0,989 | 0,989 | 0,989 | 90 |
| **Moyenne macro** | **0,989** | **0,989** | **0,989** | 270 |

- **Accuracy : 98,9 %** (267 images bien classées sur 270).
- Erreurs : 1 chat prédit chien, 1 chien prédit oiseau, 1 oiseau prédit chien.
- Fichiers : [`results/metrics.json`](results/metrics.json) et
  [`results/confusion_matrix.png`](results/confusion_matrix.png).

![Matrice de confusion](results/confusion_matrix.png)

## 7. Prédiction en ligne de commande

```bash
python -m src.predict --image chemin/vers/photo.jpg
```

## 8. API FastAPI

```bash
uvicorn api.main:app --reload --port 8000
```

- Documentation interactive : http://localhost:8000/docs
- Santé du service : `GET /health`
- Prédiction : `POST /predict` avec le champ `file`

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@chemin/vers/photo.jpg"
```

Réponse :

```json
{
  "prediction": "cat",
  "confidence": 0.96,
  "probabilities": {"cat": 0.96, "dog": 0.03, "bird": 0.01}
}
```

La variable d'environnement `MODEL_PATH` permet d'indiquer un autre chemin de modèle.

## 9. Interface Gradio

```bash
python app.py
```

L'interface s'ouvre sur http://localhost:7860 : importez une image, le résultat
affiche les trois catégories (Chat, Chien, Oiseau) et leurs probabilités.

## 10. Déploiement sur Hugging Face Spaces

**Lien du Space :** à compléter après création (`https://huggingface.co/spaces/<compte>/animal-image-classifier`).

> **Tarifs (décembre 2026).** Créer un Space Gradio ou Docker sur le matériel CPU Basic
> demande un abonnement payant (PRO, 9 $/mois). Un compte gratuit en règle peut en
> revanche héberger jusqu'à **2 Spaces Gradio sur ZeroGPU** (GPU partagé gratuit,
> quota de 5 minutes de GPU par jour pour un compte gratuit). Les Spaces statiques
> (page HTML sans calcul) restent gratuits.

### Voie gratuite : ZeroGPU

1. Créez un Space de type **Gradio** (nom : `animal-image-classifier`) avec le
   matériel **ZeroGPU** (gratuit pour un compte personnel vérifié).
2. Envoyez `app.py`, `src/`, `requirements.txt`, `README.md` et `models/model.pth`
   (le dataset n'est pas nécessaire pour l'inférence).
3. Le fichier `README.md` contient déjà l'en-tête YAML attendu
   (`sdk: gradio`, `app_file: app.py`).
4. `app.py` utilise `@spaces.GPU` si le paquet `spaces` est présent (c'est le cas sur
   Spaces) : la prédiction s'exécute sur le GPU seulement pendant l'appel. En local,
   le code fonctionne sans modification sur CPU.

En ligne de commande (une fois le Space créé) :

```bash
# Ajoutez le Space comme dépôt distant
git remote add space https://huggingface.co/spaces/<compte>/animal-image-classifier
git push space main
```

Si ZeroGPU n'est pas accessible à ton compte, les solutions alternatives sont un
compte PRO, ou un Space **statique** gratuit avec le modèle exporté en ONNX exécuté
dans le navigateur (non fourni ici). Un lien local `demo.launch(share=True)` dure au
plus une semaine et seulement tant que le processus tourne : ce n'est pas un déploiement.

Au premier démarrage, l'installation de PyTorch prend quelques minutes ; les visites
suivantes sont immédiates. Un Space sans visiteur pendant 48 h se met en veille et se
réveille à la première visite.

## 11. Limites connues

- Le modèle ne prédit que parmi **trois classes**. Une image qui ne représente ni un
  chat, ni un chien, ni un oiseau sera tout de même classée dans l'une d'elles, avec
  une probabilité souvent élevée. Ce point doit être signalé dans le rapport.
- La classe « oiseau » d'Animals-10 contient surtout des poules : elle généralise mal
  aux oiseaux sauvages.
- Un dataset déséquilibré ou de faible qualité limite les performances ; vérifiez les
  comptes par classe affichés par `prepare_dataset.py`.

## 12. Points à présenter

- Deep Learning et réseaux de neurones convolutifs (CNN).
- Transfer learning avec MobileNetV2.
- Prétraitement des données (augmentations, normalisation ImageNet).
- Fonction de perte (entropie croisée) et rétropropagation.
- Évaluation : accuracy, precision, recall, F1-score, matrice de confusion.
- Intégration du modèle dans une API REST (FastAPI) et une interface (Gradio).
- Déploiement sur Hugging Face Spaces.
