# Phase 2 Environnement et adaptation du pipeline au PC

## Objectif
Rendre le pipeline Kaggle exécutable et évaluable sur un PC Ubuntu (4 cœurs, 7 Go de RAM),
sans changer sa logique d'ensemble (BPE → TF-IDF n-grammes 3–5 → VotingClassifier souple à 4 modèles).

## Environnement
- La création d'un environnement conda dédié a échoué : l'installation d'Anaconda présente un conflit
  de plugins (`CondaError: Prefix record 'ca-certificates' already exists`). Pour ne pas modifier la
  configuration conda, on utilise un environnement virtuel Python :
  `~/anaconda3/bin/python -m venv --system-site-packages .venv`.
- Il réutilise pandas 3.0.3, scikit-learn 1.9.0, matplotlib et Jupyter d'Anaconda (Python 3.14.6) ;
  on y ajoute lightgbm 4.7.0, catboost 1.2.10 et tokenizers 0.23.3 (`requirements.txt`).
- Noyau Jupyter enregistré : **Python (detectia)**.

## Réorganisation
Les CSV sont déplacés dans `data/raw/` (non versionnés), le notebook d'origine dans
`notebooks/00_original_kaggle.ipynb` (inchangé), le code dans `src/detector/`.
Travail sur la branche Git `memoire/pipeline-local`.

## Modifications du pipeline et justification

| Élément | Original | Adapté | Raison |
|---|---|---|---|
| Apprentissage BPE | sur le test | sur l'entraînement | pas de fuite d'information ; test inconnu en production |
| Normaliseur | séquence vide (bug de priorité) | NFC (+ minuscules si activé) | intention de l'auteur |
| Vocabulaire n-grammes | n-grammes présents dans le test | `HashingVectorizer` (2²¹ colonnes) + `TfidfTransformer(sublinear_tf=True)` | mémoire bornée, tout texte vectorisable |
| Tokenisation | listes de tokens stockées pour tout le corpus | à la volée dans l'analyseur | économie de RAM |
| LightGBM / CatBoost | toutes les colonnes | 50 000 (complet) / 20 000 (rapide) n-grammes choisis par χ² | arbres boostés trop lents sur 2 M colonnes |
| `VotingClassifier.n_jobs` | -1 | 1 | évite de recopier la matrice dans chaque processus |
| Évaluation | soumission Kaggle | découpage stratifié 80/20, ROC-AUC, P/R/F1, matrice de confusion, par source | protocole reproductible (graine 42) |

Les hyperparamètres des modèles et les poids du vote (0,07 / 0,31 / 0,31 / 0,31) sont ceux de l'original
(profil `complet`). Le profil `rapide` utilise 30 % du corpus, 300 itérations et un taux d'apprentissage de 0,05
pour LightGBM et CatBoost.

## Résultats de référence profil rapide (30 % du corpus)
10 768 textes d'entraînement, 2 692 de test. Durée 6 min 16 s, RAM maximale 2,5 Go.

| Modèle | ROC-AUC |
|---|---|
| Multinomial NB | 0,9994 |
| SGD (modified_huber) | 0,9992 |
| LightGBM | 0,9960 |
| CatBoost | 0,9949 |
| **Ensemble** | **0,9983** |

Au seuil 0,5 : exactitude 0,981, précision 0,996, rappel 0,955, F1 0,975 (VN 1 638, FP 4, FN 47, VP 1 003).

## Observations à approfondir
1. **L'ensemble est moins bon que MNB ou SGD seuls** (en ROC-AUC) : les poids actuels favorisent les arbres,
   qui sont ici les modèles les plus faibles → réglage des poids en phase 6.
2. **Rappel inférieur à la précision** : le modèle rate surtout des textes IA (47 FN contre 4 FP).
   Le seuil 0,5 n'est pas forcément optimal → analyse du seuil en phase 7.
3. **Générateurs les plus difficiles** : `chat_gpt_moth` (85 %), `cohere-command` (86 %), `llama_70b_v1` (92 %).
4. **Textes courts** : une phrase manifestement « style IA » obtient P(IA) = 0,33 ; le corpus contient des essais
   d'environ 300–400 mots. Limite à documenter (et à tester en phase 7).
5. **Artefact** : `models/detecteur_rapide.joblib` fait 171 Mo et met environ 36 s à charger → à alléger en phase 8.

## Incident : saturation mémoire au premier entraînement complet
Le premier lancement du profil `complet` (corpus entier, 50 000 n-grammes pour LightGBM et CatBoost) a été
interrompu après environ 23 min par `systemd-oomd` (mémoire saturée), qui a aussi fermé le terminal.

Mesure du pic de RAM par modèle sur le corpus complet (processus isolé plafonné, 30 itérations) :

| Étape | Pic de RAM |
|---|---|
| Tokenizer BPE | 0,9 Go |
| TF-IDF (float64) | 2,4 Go |
| MNB / SGD | 1,5 Go |
| LightGBM (50 000 n-grammes) | 2,3 Go |
| CatBoost (50 000 n-grammes, `border_count` 254) | > 4 Go (tué) |
| CatBoost (20 000, `border_count` 254) | 3,5 Go |
| CatBoost (50 000, `border_count` 32) | 2,3 Go |
| **CatBoost (20 000, `border_count` 32)** | **1,2 Go** |

Corrections retenues :
- CatBoost reçoit 20 000 n-grammes (`k_best_cat`) et discrétise chaque variable en 32 seuils (`border_count=32`)
  au lieu de 254. Les valeurs TF-IDF d'un n-gramme donné prennent peu de valeurs distinctes non nulles,
  32 seuils restent donc suffisants.
- La matrice TF-IDF est stockée en `float32` au lieu de `float64`.
- L'entraînement long est lancé comme service indépendant et plafonné :
  `systemd-run --user --unit=detectia-complet -p MemoryMax=4500M -p MemorySwapMax=0 …`

## Résultats de référence profil complet (corpus entier)
35 894 textes d'entraînement, 8 974 de test. Durée 34 min, RAM maximale 2,5 Go (après corrections).

| Modèle | ROC-AUC |
|---|---|
| Multinomial NB | 0,9993 |
| SGD (modified_huber) | **0,9995** |
| LightGBM | 0,9979 |
| CatBoost | 0,9953 |
| **Ensemble** | 0,9991 |

Au seuil 0,5 : exactitude 0,983, précision 0,996, rappel 0,960, F1 0,977 (VN 5 460, FP 14, FN 141, VP 3 359).
Générateurs les moins bien détectés : `radekgpt4` (85 %), `chat_gpt_moth` (88 %), `llama_70b_v1` (90,5 %),
`cohere-command` (91 %). Les constats du profil rapide se confirment : SGD seul dépasse l'ensemble, et les erreurs
sont surtout des textes IA non détectés (141 FN contre 14 FP).
