# Animal Image Classifier

Projet de classification d'images d'animaux avec du deep learning.
Le principe est simple : on donne une photo au modèle et il prédit si c'est un chat, un chien ou un oiseau.

Les 3 classes :

- **Chat** (cat)
- **Chien** (dog)
- **Oiseau** (bird)

## Comment ça marche

![Architecture du pipeline](docs/architecture.png)

*Capture du pipeline complet. La source est dans [`docs/architecture.html`](docs/architecture.html).*

On utilise MobileNetV2, un réseau de neurones convolutif (CNN) déja pré-entrainé sur ImageNet.
Les couches convolutives servent a extraire les caractéristiques de l'image (contours, textures, oreilles, bec...).
Après on a remplacé la derniere couche pour avoir 3 sorties au lieu de 1000.

Le pipeline :

```
Image en entrée
      ↓
Prétraitement (redimensionnement 224x224, tenseur, normalisation ImageNet)
      ↓
MobileNetV2 (extraction des caractéristiques)
      ↓
Couche de classification (3 sorties) → softmax
      ↓
Classe prédite + probabilités (ex : chat 96 %, chien 3 %, oiseau 1 %)
```

L'entrainement se fait en 2 phases (transfer learning) :

1. Le backbone est gelé, on entraine seulement la tete de classification.
2. A partir de l'époque `--unfreeze-epoch`, on dégèle tout le réseau et on continue
   avec un learning rate plus petit (fine-tuning).

## Structure du dépôt

```
animal-image-classifier/
│
├── dataset/                  # généré par src/prepare_dataset.py (pas dans git)
│   ├── train/{cat,dog,bird}/
│   ├── validation/{cat,dog,bird}/
│   └── test/{cat,dog,bird}/
│
├── models/
│   ├── model.pth             # le modèle entrainé
│   └── model_history.json    # historique d'entrainement
│
├── src/
│   ├── prepare_dataset.py    # préparation et découpage 70-15-15 du dataset
│   ├── preprocessing.py      # transformations, dataset PyTorch, DataLoader
│   ├── train.py              # entrainement MobileNetV2 (transfer learning)
│   ├── evaluate.py           # accuracy, precision, recall, F1, matrice de confusion
│   └── predict.py            # prédiction sur une image
│
├── api/
│   └── main.py               # API FastAPI (POST /predict)
│
├── docs/
│   ├── architecture.png      # capture du pipeline (livrable)
│   └── architecture.html     # source de la capture
│
├── results/
│   ├── metrics.json          # métriques sur le jeu de test
│   └── confusion_matrix.png  # matrice de confusion
│
├── site/                     # site statique (HTML/CSS/JS) qui appelle l'API
│   ├── index.html
│   ├── info.html             # page d'infos : liens + membres du groupe
│   ├── architecture.png      # copie de l'architecture pour la page infos
│   ├── style.css
│   └── app.js
│
├── app.py                    # interface Gradio (objet demo)
├── server.py                 # lance l'interface Gradio et l'API ensemble
├── render.yaml
├── Animal_Image_Classifier_Colab.ipynb   # notebook pour entrainer sur Colab
├── animal-image-classifier.zip           # archive du projet
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset utilisé

On a utilisé Animals-10 (Kaggle, aussi disponible en parquet sur Hugging Face :
`Rapidata/Animals-10`). Le script `src/prepare_dataset.py` garde juste le chat,
le chien et l'oiseau (les noms italiens `gatto`, `cane`, `uccello`/`gallina` et
anglais `cat`, `dog`, `bird`/`chicken` sont reconnus). On limite a 600 images par
classe et chaque classe est découpée en **train 70 % / validation 15 % / test 15 %**.
Les images sont redimensionnées (plus grand coté 512 px) et enregistrées en JPEG
dans `dataset/<split>/<classe>/`. Sa fait 1800 images en tout.

> Remarque sur Animals-10 : la classe « oiseau » (italien *gallina*) contient surtout
> des poules. Le parquet Rapidata l'appelle meme `Chicken` et le script la rattache à
> `bird`. Du coup le modèle généralise mal aux oiseaux sauvages.

## Entrainement

L'entrainement a été fait sur Google Colab (GPU T4) avec le notebook
`Animal_Image_Classifier_Colab.ipynb` : 10 époques, batch de 32 et 600 images par
classe. Le meilleur modèle (selon l'accuracy de validation) est enregistré dans
`models/model.pth`, et l'historique dans `models/model_history.json`.
Sur un GPU T4, il faut 1 a 2 minutes par époque avec 1800 images.

## Évaluation

Le script `src/evaluate.py` calcule l'accuracy, precision, recall, F1 par classe
et la matrice de confusion sur le jeu de test. Les résultats sont dans
`results/metrics.json` et `results/confusion_matrix.png`.

### Résultats obtenus

Entrainement : 10 époques sur Google Colab (GPU T4), 600 images par classe
(1800 au total). Évaluation sur le jeu de test (270 images, 90 par classe).

| Classe | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Chat (cat) | 1,000 | 0,989 | 0,994 | 90 |
| Chien (dog) | 0,978 | 0,989 | 0,983 | 90 |
| Oiseau (bird) | 0,989 | 0,989 | 0,989 | 90 |
| **Moyenne macro** | **0,989** | **0,989** | **0,989** | 270 |

- **Accuracy : 98,9 %** (267 images bien classées sur 270).
- Les erreurs : 1 chat prédit chien, 1 chien prédit oiseau, 1 oiseau prédit chien.
- Fichiers : [`results/metrics.json`](results/metrics.json) et
  [`results/confusion_matrix.png`](results/confusion_matrix.png).

![Matrice de confusion](results/confusion_matrix.png)

## API

L'API FastAPI est déployée en ligne sur Render, sous `/api` :

- Documentation interactive : https://animal-image-classifier-0v5i.onrender.com/docs
- Santé du service : `GET /api/health` (https://animal-image-classifier-0v5i.onrender.com/api/health)
- Prédiction : `POST /api/predict` avec le champ `file`

La réponse ressemble a ça :

```json
{
  "prediction": "cat",
  "confidence": 0.96,
  "probabilities": {"cat": 0.96, "dog": 0.03, "bird": 0.01}
}
```

L'interface Gradio est aussi accessible a la racine du service :
https://animal-image-classifier-0v5i.onrender.com/

## Test en ligne

Le site statique est hébergé sur Hugging Face Spaces et il appelle l'API sur Render.
On peut donc le tester directement dans le navigateur : on dépose une photo et le
résultat s'affiche avec la classe prédite et les probabilités des trois classes.

- Site en ligne : https://fanasina77-animal-image-classifier.hf.space/
- Page d'infos du site (liens + groupe) : `site/info.html`
- Ce que le site sait faire : glisser-déposer, choix de fichier, collage Ctrl+V,
  aperçu de l'image, probabilités des trois classes et état du service.

## Liens et groupe

- Site (Hugging Face Spaces) : https://fanasina77-animal-image-classifier.hf.space/
- API (Render) : https://animal-image-classifier-0v5i.onrender.com/api
  (documentation : https://animal-image-classifier-0v5i.onrender.com/docs,
  état : https://animal-image-classifier-0v5i.onrender.com/api/health)
- Code source GitHub : https://github.com/mrfanasina/animal-image-classifier
- Architecture du pipeline : [`docs/architecture.png`](docs/architecture.png)
  (source dans [`docs/architecture.html`](docs/architecture.html))
- Page infos en ligne : `site/info.html`

### Groupe 42 (4 membres)

- 2871 : RAFALIMANANA Jean Zildo
- 2913 : ANDRIAMANANTSOA Fanasina
- 2937 : RAKOTOZAFY Rivohasina Mendrika
- 2990 : RANDRIANARIJAONA Herimampianina Romuald

## Limites connues

- Le modèle ne prédit que parmi **trois classes**. Une image qui ne représente ni un
  chat, ni un chien, ni un oiseau sera quand meme classée dans l'une d'elles, avec
  une probabilité souvent élevée.
- La classe « oiseau » d'Animals-10 contient surtout des poules : il généralise mal
  aux oiseaux sauvages.
- Un dataset déséquilibré ou de faible qualité limite les performances.

## Points a présenter

- Deep Learning et réseaux de neurones convolutifs (CNN).
- Transfer learning avec MobileNetV2.
- Prétraitement des données (augmentations, normalisation ImageNet).
- Fonction de perte (entropie croisée) et rétropropagation.
- Évaluation : accuracy, precision, recall, F1-score, matrice de confusion.
- Intégration du modèle dans une API REST (FastAPI) et une interface (Gradio).
- Déploiement sur Render (API + interface Gradio) et Hugging Face Spaces (site statique).
