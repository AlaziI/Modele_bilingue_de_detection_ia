# Modèle bilingue de détection des textes générés par une IA

Code source du projet de mémoire de Master 2 Informatique Fondamentale et Appliquée de l'Université Abdou Moumouni
de Niamey : conception d'un modèle bilingue (français et anglais) qui détecte les textes générés par une IA dans des
documents, appliqué aux mémoires des étudiants de l'université.

Le système classe un texte comme **humain** ou **généré par IA**. Il reprend une solution de la compétition Kaggle
*LLM – Detect AI Generated Text* (README d'origine : [docs/README_original_en.md](docs/README_original_en.md)) et
l'adapte pour fonctionner sur un PC ordinaire (4 cœurs, 7 Go de RAM), avec un second détecteur entraîné sur des
textes français.

Le logo de l'Université Abdou Moumouni (`frontend/public/logo-uam.png`) appartient à l'université ; il provient de
son site (cvtheque.uam.edu.ne) et n'est utilisé ici que dans le cadre de ce mémoire.

> **Installer le projet sur une autre machine ou l'héberger en ligne** : suivre le guide détaillé
> [MISE_EN_PLACE.md](MISE_EN_PLACE.md) (prérequis, installation pas à pas, serveur avec Nginx et HTTPS,
> variables de configuration, dépannage).

## Ce que contient le dépôt

```
api/                   API FastAPI : prédiction, lecture des documents, surlignage
frontend/              interface web React + Vite
src/detector/          code du détecteur : configuration, données, caractéristiques, modèles, évaluation
src/detector/textes/   lecture des documents (PDF, Word, OpenDocument, RTF, texte), nettoyage, découpage, langue
models/                tous les détecteurs entraînés (voir « Modèles fournis »)
scripts/               entraînement, expériences et export du détecteur final
notebooks/             notebook Kaggle d'origine et pipeline adapté, étape par étape
tests/                 tests unitaires et d'intégration
reports/               métriques, figures et rapports de chaque phase
data/raw/              corpus anglais (Kaggle DAIGT v2, compressé) et fichiers de la compétition
data/processed/        prédictions intermédiaires des expériences (phases 6 et 7)
data/fr/               dataset francophone de l'UAM (humain contre IA), voir data/fr/LISEZMOI.txt
lancer.sh              démarrage de l'API et de l'interface en une commande
```

Les modèles et les données sont fournis : **il n'est pas nécessaire de réentraîner quoi que ce soit pour utiliser
le détecteur.**

### Modèles fournis

| Fichier | Rôle | Taille |
|---|---|---|
| `models/detecteur_final.joblib` | détecteur anglais déployé (stacking), utilisé par l'API | 29 Mo |
| `models/detecteur_fr.joblib` | détecteur français déployé, utilisé par l'API | 7 Mo |
| `models/detecteur_complet.joblib` | ensemble entraîné sur tout le corpus anglais (`train.py --profil complet`) | 165 Mo, Git LFS |
| `models/detecteur_rapide.joblib` | ensemble entraîné sur 30 % du corpus (`train.py --profil rapide`) | 171 Mo, Git LFS |
| `models/detecteur_fr_brut.joblib` | détecteur français sur textes bruts (mise en page conservée) | 7 Mo |
| `models/detecteur_fr_essai.joblib` | premier essai du détecteur français | 5 Mo |

Les deux modèles de plus de 100 Mo (limite de GitHub par fichier) sont stockés avec **Git LFS**. Pour les
récupérer, installer Git LFS avant de cloner : `sudo apt install git-lfs && git lfs install`. Sans Git LFS, ces deux
fichiers ne sont que de petits pointeurs texte ; l'API et les tests n'en ont pas besoin et fonctionnent quand même.

## Prérequis

Testé sous Ubuntu.

- **Python 3.12 ou plus récent** (le projet a été développé et testé avec Python 3.14).
- **Node.js et npm** pour l'interface web : `sudo apt install nodejs npm`
- **Outils de lecture des documents** (facultatifs mais recommandés) :
  - `sudo apt install poppler-utils` pour les PDF (`pdftotext` ; sans lui, `pypdf` sert de secours, moins précis) ;
  - `sudo apt install libreoffice-writer-nogui` pour les fichiers .doc, .odt et .rtf, et pour le surlignage de ces
    formats ;
  - pour les PDF scannés (OCR, facultatif) : `sudo apt install tesseract-ocr tesseract-ocr-fra`, puis
    `.venv/bin/pip install pytesseract pdf2image pillow`.

## Installation

```bash
sudo apt install git-lfs && git lfs install      # facultatif : modèles de plus de 100 Mo
git clone https://github.com/AlaziI/Modele_bilingue_de_detection_ia.git
cd Modele_bilingue_de_detection_ia
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Les versions des bibliothèques sont figées dans `requirements.txt` : les modèles de `models/` ont été sérialisés avec
exactement ces versions de scikit-learn, LightGBM, CatBoost et tokenizers. Une autre version peut empêcher leur
chargement.

Vérifier l'installation :

```bash
.venv/bin/python -m pytest -q tests
```

## Lancement en une commande

```bash
./lancer.sh          # interface + API sur http://localhost:8000
./lancer.sh dev      # interface en développement sur http://localhost:5173 (rechargement à chaud)
```

Au premier lancement, le script installe les dépendances de l'interface (`npm install`) puis la compile.
Ctrl+C arrête tout. Le script vérifie que les ports sont libres (modifiables : `API_PORT=8001 ./lancer.sh`).

L'interface propose trois onglets : « Analyser un texte » (jauge, avis des 4 modèles, expressions surlignées),
« Comparer deux textes » et « Analyse par lot » (textes séparés par `---` ou documents, export CSV). On peut y
importer ou déposer un document (PDF, Word, OpenDocument, RTF, texte) ; un document long est analysé section par
section. Le bouton « Rapport PDF », avec la case « Inclure les détails », télécharge aussi le document soumis où les
sections jugées IA sont surlignées en rose clair. Détails : [reports/phase10_interface.md](reports/phase10_interface.md).

## API (FastAPI)

Lancement manuel de l'API seule :

```bash
.venv/bin/python -m uvicorn api.main:app --port 8000
```

Documentation interactive : http://localhost:8000/docs. Points d'accès :

| Point d'accès | Rôle |
|---|---|
| `GET /health` | état de l'API et performances des modèles chargés |
| `POST /predict` | analyse d'un texte (option `expliquer`, option `details` : mesures de chaque étape) |
| `POST /predict/batch` | analyse de plusieurs textes |
| `POST /extraire` | texte d'un document envoyé (le fichier n'est pas conservé) |
| `POST /surligner` | document soumis rendu avec les sections jugées IA surlignées |

```bash
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"texte": "Your essay here ...", "expliquer": true}'
```

L'API charge les deux détecteurs et choisit selon la langue reconnue (`"langue": "auto"`, ou `"fr"` / `"en"` pour
forcer). Chaque réponse indique `langue`, `langue_detectee` et le `seuil` du détecteur utilisé. Les paramètres
(chemins des modèles, origines autorisées, tailles maximales) se règlent par variables d'environnement : voir
`api/config.py`. Détails : [reports/phase9_api.md](reports/phase9_api.md).

Utilisation du détecteur directement en Python :

```python
import sys, joblib
sys.path.insert(0, "src")
det = joblib.load("models/detecteur_final.joblib")
det.predire(["Texte à analyser ..."])   # probabilité IA, label, fiabilité, détail des 4 modèles
det.expliquer("Texte à analyser ...")   # n-grammes qui poussent vers IA / humain
```

## Méthode

1. **Tokenizer BPE** (HuggingFace `tokenizers`, niveau octet) appris sur le corpus d'entraînement.
2. **N-grammes de tokens** (3 à 5) hachés dans 2²¹ colonnes, pondérés par **TF-IDF** sous-linéaire.
3. **Quatre modèles** :

   | Modèle | Entrée |
   |---|---|
   | Multinomial Naive Bayes (α = 0,02) | toutes les colonnes |
   | SGDClassifier (`modified_huber`) | toutes les colonnes |
   | LightGBM | 50 000 n-grammes choisis par χ² |
   | CatBoost | 50 000 n-grammes choisis par χ² |

4. **Stacking** : une régression logistique combine les sorties des quatre modèles (détecteur final).

## Résultats principaux

Détecteur anglais, jeu de test de 8 974 textes :

| Configuration | ROC-AUC | Erreurs (FP + FN) |
|---|---|---|
| Vote, poids d'origine Kaggle | 0,99907 | 110 |
| SGD seul | 0,99949 | 52 |
| **Stacking (détecteur final)** | **0,99959** | **30 (7 + 23)** |

Détecteur français, entraîné sur 498 paires de textes (extraits de mémoires et thèses de l'UAM et leurs versions
générées par Claude Opus 5.5 et Llama 3.2), découpées par thèse :

| Mesure | Résultat |
|---|---|
| ROC-AUC, validation croisée groupée par thèse | 0,937 [0,921 – 0,950] |
| Test final (150 textes, thèses jamais vues) | AUC 0,940, exactitude 87,3 % (seuil 0,54 : ≤ 5 % de faux positifs sur la validation) |
| Détecteur anglais appliqué aux mêmes textes | 0,542 |

Le détecteur français neutralise la mise en page (sauts de paragraphe, numérotation), à l'entraînement comme à la
prédiction : environ 3 points d'AUC venaient sinon de cet indice, qu'un simple copier-coller suffit à effacer.

Généralisation, longueur des textes et limites : [reports/phase7_evaluation.md](reports/phase7_evaluation.md).
Rapports de chaque phase : dossier [reports/](reports/).

## Réentraîner le détecteur anglais (facultatif)

Les données sont dans `data/raw/` :

- `train_v2_drcat_02.csv.gz` : le jeu Kaggle *DAIGT V2 Train Dataset* (44 868 essais en anglais : 27 371 humains
  du corpus Persuade et 17 497 générés par 15 modèles). Il est compressé (29 Mo au lieu de 102 Mo) pour rester sous
  la limite de GitHub ; le code le lit directement, sans décompression préalable. Le notebook d'origine attend
  la version non compressée : `gunzip -k data/raw/train_v2_drcat_02.csv.gz` ;
- `train_essays.csv`, `train_prompts.csv`, `test_essays.csv` et `sample_submission.csv` : fichiers de la
  compétition *LLM – Detect AI Generated Text*, utilisés par le notebook d'origine.

```bash
.venv/bin/python scripts/train.py --profil rapide     # 30 % du corpus, itérations réduites
.venv/bin/python scripts/train.py --profil complet    # tout le corpus, hyperparamètres d'origine
.venv/bin/python scripts/phase8_export.py            # détecteur final allégé : models/detecteur_final.joblib
```

Le pipeline est aussi détaillé étape par étape dans `notebooks/01_pipeline_local.ipynb` (noyau Jupyter :
`.venv/bin/python -m ipykernel install --user --name detectia --display-name "Python (detectia)"`).

| Script | Rôle | Durée sur le PC |
|---|---|---|
| `scripts/phase6_poids.py` | poids du vote, moyenne des logits, stacking | ~30 min |
| `scripts/phase7_generalisation.py` | 11 expériences : générateurs et sujets non vus | ~50 min |
| `scripts/phase7_seuil_longueur.py` | textes tronqués, longueur, seuil | ~3 min |
| `scripts/phase8_export.py` | détecteur final allégé (29 Mo) | ~2 min |
| `scripts/phase11_robustesse.py` | fautes de frappe, connecteurs supprimés, textes mélangés | ~1 min |

## Détecteur français et dataset francophone

Le dataset francophone est dans `data/fr/` : 996 textes (498 paires : un extrait de mémoire ou de thèse de l'UAM et
sa version générée par Claude Opus 5.5 ou Llama 3.2), découpés en train / validation / test par thèse, aux formats
CSV, Parquet et Hugging Face (`data/fr/hf/`). Contenu et confidentialité : [data/fr/LISEZMOI.txt](data/fr/LISEZMOI.txt).

```python
import pandas as pd
df = pd.read_parquet("data/fr/dataset_francophone_ia_humain.parquet")
train = df[df.split == "train"]          # label : 0 = humain, 1 = IA
```

Ce dataset a été construit par un outil séparé (extraction, nettoyage, génération des versions IA) qui ne fait pas
partie de ce dépôt. Les scripts qui travaillent sur ce corpus
(`scripts/phase12_reference_fr.py`, `phase13_detecteur_fr.py`, `phase13b_ablation_mise_en_page.py`,
`phase14_bilingue.py`, `phase15_courbe_apprentissage.py`, `figures_visualisation.py`) sont fournis pour référence :
ils lisent les fichiers intermédiaires de cet outil et ne s'exécutent pas sans lui, sauf `figures_visualisation.py`,
qui lit `data/fr/`. Sans `models/detecteur_fr.joblib`, l'API reste
anglaise.
