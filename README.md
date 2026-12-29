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
├── results/                  # metrics.json + confusion_matrix.png (créé par evaluate.py)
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

1. Créez un Space de type **Gradio**.
2. Envoyez `app.py`, `src/`, `requirements.txt`, `README.md` et `models/model.pth`
   (le dataset n'est pas nécessaire pour l'inférence).
3. Le fichier `README.md` contient déjà l'en-tête YAML attendu
   (`sdk: gradio`, `app_file: app.py`).

Sur Spaces (CPU), l'installation de PyTorch peut être lente : comptez quelques minutes
au premier démarrage.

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
├── site/                     # site statique (HTML/CSS/JS) qui appelle l'API
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── app.py                    # interface Gradio (objet `demo`)
├── server.py                 # point d'entrée Render : interface Gradio + API FastAPI
├── render.yaml               # configuration de déploiement Render (Blueprint)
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
pip install -r requirements.txt
```

`requirements.txt` installe la version **CPU** de PyTorch (plus légère, suffisante pour
l'inférence et pour Render). Pour entraîner avec un GPU NVIDIA, installez plutôt
PyTorch avec CUDA avant le reste (voir https://pytorch.org/get-started/locally/).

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

Sur Render, c'est `server.py` qui sert l'application : l'API est alors disponible
sous `/api` (`/api/health`, `/api/predict`, documentation sur `/docs`), et
l'interface Gradio est à la racine `/`.

## 9. Interface Gradio

```bash
python app.py
```

L'interface s'ouvre sur http://localhost:7860 : importez une image, le résultat
affiche les trois catégories (Chat, Chien, Oiseau) et leurs probabilités.
Le port peut être changé avec la variable d'environnement `PORT`.

Pour lancer localement le service complet (interface + API), comme sur Render :

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

- Interface : http://localhost:8000/
- API : http://localhost:8000/api/health, `POST http://localhost:8000/api/predict`
- Documentation : http://localhost:8000/docs

## 10. Déploiement sur Render

**Lien du service :** à compléter après création (`https://animal-image-classifier.onrender.com`).

Le dépôt contient tout ce qu'il faut : `render.yaml` (Blueprint), `server.py`
(point d'entrée) et `requirements.txt` (PyTorch version CPU, pour un build léger).

Un seul service web expose :

| Chemin | Rôle |
|---|---|
| `/` | interface Gradio (import d'une image) |
| `/api/health` | état du service et du modèle |
| `/api/predict` | prédiction (`POST`, champ multipart `file`) |
| `/docs` | documentation interactive de l'API |

### Mise en ligne (Blueprint, recommandée)

1. Poussez le code sur GitHub (dépôt `animal-image-classifier`).
2. Sur https://dashboard.render.com : **New** → **Blueprint**.
3. Connectez le dépôt GitHub et sélectionnez-le : Render lit `render.yaml`.
4. Cliquez sur **Apply**. Render crée le service `animal-image-classifier`
   et le déploie (build d'environ 2 à 5 minutes : téléchargement de PyTorch CPU).
5. Ouvrez l'URL affichée : `https://animal-image-classifier.onrender.com`.

### Mise en ligne manuelle (sans Blueprint)

**New** → **Web Service**, puis :

| Réglage | Valeur |
|---|---|
| Repository | votre dépôt GitHub |
| Runtime | `Python 3` |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn server:app --host 0.0.0.0 --port $PORT` |
| Instance Type | `Free` |
| Health Check Path | `/api/health` |

Variables d'environnement à ajouter (onglet *Environment*) :

| Variable | Valeur | Rôle |
|---|---|---|
| `PYTHON_VERSION` | `3.12.8` | version de Python (versions complètes obligatoires avec cette variable) |
| `OMP_NUM_THREADS` | `1` | limite les threads PyTorch (512 Mo de RAM sur l'offre gratuite) |
| `GRADIO_ANALYTICS_ENABLED` | `False` | désactive la télémétrie Gradio |
| `MODEL_PATH` | *(optionnel)* | chemin d'un autre fichier modèle |

Vérification de l'API déployée :

```bash
curl https://animal-image-classifier.onrender.com/api/health
curl -X POST https://animal-image-classifier.onrender.com/api/predict \
  -F "file=@chemin/vers/photo.jpg"
```

> **Offre gratuite (décembre 2026).** 512 Mo de RAM, 0,1 CPU, 750 heures par mois
> (un seul service peut rester actif tout le mois), 5 Go de bande passante.
> Un service sans trafic pendant 15 minutes se met en veille ; la première visite
> suivante le réveille en une minute environ (le modèle se recharge à ce moment).
> Le disque est éphémère : le modèle `models/model.pth` est dans le dépôt, rien
> n'est perdu. Aucun abonnement payant n'est nécessaire.

Si le service manque de mémoire (erreur « Out of memory » dans les journaux),
passez à une offre payante (2 Go de RAM) ou allégez l'interface : l'API seule
(`uvicorn api.main:app --host 0.0.0.0 --port $PORT`) consomme moins que Gradio.

## 10 bis. Site statique

Le dossier `site/` contient un site statique (aucun build, aucune dépendance) qui
utilise l'API déployée sur Render.

- Ouvrez `site/index.html` dans un navigateur, ou servez le dossier :
  `python -m http.server 5500 --directory site` puis http://localhost:5500
- L'adresse de l'API est dans `site/app.js` (constante `API_BASE`) :
  `https://animal-image-classifier-0v5i.onrender.com`
- Le site détecte seul le bon chemin : `/predict` (API seule) ou `/api/predict`
  (service complet avec Gradio).
- Fonctions : glisser-déposer, choix de fichier, collage Ctrl+V, aperçu,
  probabilités des trois classes, état du service.

L'API autorise les appels depuis une autre origine (CORS, `CORSMiddleware`) :
le site peut donc être hébergé séparément (GitHub Pages, Netlify, etc.).
Après une modification de `api/main.py` ou `server.py`, poussez le code et
laissez Render redéployer le service pour que le CORS soit actif.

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
- Déploiement sur Render (service web unique, interface + API).
