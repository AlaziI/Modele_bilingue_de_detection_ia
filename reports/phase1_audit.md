# Phase 1 Audit de l'existant

## Objectif
Inventorier le code et les données hérités de la solution Kaggle, vérifier ce que le pipeline fait réellement
et identifier les obstacles à une utilisation hors de Kaggle.

## Fichiers analysés

| Fichier | Contenu |
|---|---|
| `README.md` (anglais) | description générale, sans métriques ni instructions d'installation |
| `ai-generated-content-detection.ipynb` | 14 cellules : imports → chargement → déduplication → BPE → TF-IDF → VotingClassifier |
| `train_v2_drcat_02.csv` (97 Mo) | 44 868 textes ; colonnes `text`, `label`, `prompt_name`, `source`, `RDizzl3_seven` |
| `train_essays.csv` | 1 378 textes (1 375 humains, 3 IA), tous déjà présents dans `train_v2_drcat_02` |
| `train_prompts.csv` | 2 consignes d'écriture |
| `test_essays.csv`, `sample_submission.csv` | 3 lignes factices (le vrai test est caché sur Kaggle) |

## Corpus DAIGT v2
- 27 371 textes humains (61 %) / 17 497 textes IA (39 %) ; aucune valeur manquante, aucun doublon.
- Humains : `persuade_corpus` (25 996) et `train_essays` (1 375). IA : 15 générateurs (Mistral-7B, Llama-2,
  Claude, PaLM, GPT-4, Falcon-180B, Cohere…).
- 15 sujets d'essai (`prompt_name`), de 1 583 à 5 554 textes chacun.
- Longueur moyenne : 418 mots (humains, max 1 656) contre 329 (IA, max 818) → **biais de longueur possible**.

## Pipeline d'origine
- Tokenizer BPE de 30 522 tokens (niveau octet), TF-IDF sur n-grammes de tokens (3–5), `sublinear_tf=True`.
- `VotingClassifier` souple : MNB (α = 0,02 ; poids 0,07), SGD `modified_huber` (0,31),
  LightGBM (2 500 itérations ; 0,31), CatBoost (2 000 itérations ; 0,31).

## Limites constatées
1. **Apprentissage transductif** : le tokenizer BPE et le vocabulaire TF-IDF sont appris sur le jeu de test.
   Pratique en compétition, inutilisable pour une API où le texte à classer est inconnu à l'avance.
2. **Pas d'entraînement en local** : la condition `if len(test) <= 5` copie la soumission d'exemple ;
   le test local n'ayant que 3 lignes, le `VotingClassifier` n'est jamais entraîné.
3. **Aucun protocole d'évaluation** : `StratifiedKFold` et `roc_auc_score` sont importés mais jamais utilisés.
4. **Code mort** : `train_essays.csv` (`org_train`) et `train_prompts.csv` sont chargés mais non utilisés.
5. **Normaliseur BPE** : à cause de la priorité des opérateurs,
   `Sequence([NFC()] + [Lowercase()] if LOWERCASE else [])` donne une séquence **vide** quand
   `LOWERCASE = False` : la normalisation NFC prévue n'est pas appliquée.
6. **Environnement** : le notebook a échoué à la cellule d'import (noyau Python 3.14 système sans `ipykernel`) ;
   `lightgbm`, `catboost` et `tokenizers` n'étaient installés dans aucun environnement.
7. **Ressources** : TF-IDF n-grammes (3–5) sur 45 000 textes avec vocabulaire appris + `n_jobs=-1`
   (copie des données par processus) dépassent les 7 Go de RAM disponibles.

## Décisions
- Dossier de travail : `~/projet_de_recherche_sur_la_detection_des_textes_generes_par_une_ia`, branche Git
  `memoire/pipeline-local` (branche `master` d'origine conservée).
- Réorganisation en `data/`, `notebooks/`, `src/`, `scripts/`, `models/`, `reports/`, `docs/`.
- Protocole d'évaluation : découpage stratifié 80/20, puis tests de généralisation (générateurs et sujets non vus).
