# Phase 8 Sérialisation du détecteur final

## Objectif
Produire un artefact unique, léger et vérifié, que l'API (phase 9) chargera au démarrage. Il intègre les
décisions des phases 6 et 7 : combinaison par **stacking**, seuil choisi sur la validation, et règles sur la
longueur des textes.

## Diagnostic du modèle complet (`detecteur_complet.joblib`, 165 Mo)

| Composant | Taille | Origine |
|---|---|---|
| Vectoriseur (BPE + hachage + IDF) | 9,5 Mo | vecteur IDF de 2²¹ valeurs |
| Multinomial NB | 67 Mo | `feature_count_` (comptages d'entraînement, inutiles pour prédire) + `feature_log_prob_` en float64 |
| SGD | 8,4 Mo | coefficients (2²¹) |
| LightGBM | 44 Mo | dont 32 Mo de scores χ² / p-valeurs des 2²¹ colonnes stockés par `SelectKBest` |
| CatBoost | 37 Mo | idem |

Le temps de chargement réel est de 4 s (les 36 s mesurées en phase 2 venaient d'un cache disque froid
et d'un calcul concurrent).

## Allègement (`src/detector/predictor.py`, classe `Detecteur`)
- `SelectKBest` remplacé par la **liste des colonnes retenues** (50 000 et 20 000 entiers) ;
- MNB : suppression de `feature_count_`, `feature_log_prob_` en float32 ; SGD : coefficients en float32 ;
- compression joblib (niveau 3) ;
- ajout du méta-modèle de stacking (4 coefficients + constante), du seuil (0,54) et des seuils de longueur.

## Vérification (`scripts/phase8_export.py`, jeu de test de 8 974 textes)

| Mesure | Valeur |
|---|---|
| Taille | **29 Mo** (165 Mo avant) |
| Temps de chargement | **0,75 s** |
| Écart maximal de probabilité, par modèle | MNB 2,6·10⁻⁴ (float32) ; SGD, LightGBM, CatBoost 0 |
| Écart maximal du stacking | 1,4·10⁻⁴ |
| Décisions différentes | **0** |
| ROC-AUC / F1 / FP / FN | 0,99959 / 0,9957 / 7 / 23 (identiques à la phase 6) |
| Latence : 1 texte / 100 textes / explication | 54 ms / 0,42 s / 12 ms |

## Interface du détecteur
- `predire(textes)` → pour chaque texte : `probabilite_ia`, `label` (« IA », « Humain » ou « Trop court »),
  `fiable`, `n_mots`, et la probabilité de chacun des 4 modèles ;
- règles de longueur (phase 7b) : moins de **50 mots** → pas de prédiction ; de 50 à **200 mots** → prédiction
  marquée non fiable (à 100 mots, le stacking classe 10 % des humains comme IA ; à 200 mots, 2 %) ;
- `expliquer(texte, k)` → les n-grammes du texte qui poussent le plus vers « IA » ou « humain », selon le modèle
  SGD : contribution = poids TF-IDF × coefficient. Exemple : « . It's » et « and it's » poussent vers IA,
  « more than one » et « is a very » vers humain.

Fiche du modèle : `models/detecteur_final.json` (versionnée). Tests : `tests/test_predictor.py`.

## Limites
- L'explication ne porte que sur SGD (modèle linéaire, explication exacte) ; MNB, LightGBM et CatBoost ne sont pas expliqués.
- Le hachage rend l'explication approximative en cas de collision (deux n-grammes dans la même colonne parmi 2²¹).
- Le fichier dépend des versions de scikit-learn, LightGBM et CatBoost (pickle) : les versions sont figées dans
  `requirements.txt`.
